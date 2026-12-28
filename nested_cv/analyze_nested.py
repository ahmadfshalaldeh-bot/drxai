"""Analysis of the nested group-aware study (run after all training runs are finished).

Usage:
  python analyze_nested.py --runs <unzipped results_for_analysis>/runs --out results_nested \
      [--folds fold_assignments.csv] [--legacy_oof results/raw/oof_predictions.csv] [--B 1000] [--seed 2026]

Inputs per run folder <backbone>__<loss>__sampler-<on|off>__outer<k>/ : pred_inner_val.csv,
pred_outer_test.csv, pred_external_aptos.csv, history.csv, run_meta.json (SMOKE runs are ignored).

Everything that is fitted (ordinal calibration maps, referral thresholds) is fitted on the inner
validation fold of the same outer fold and applied to that outer fold's test images (and to the
external images). Outer-test labels are used only for evaluation. Intervals are percentile
intervals from B group-bootstrap replicates (filename-derived groups for EyePACS; images for APTOS).
"""
import argparse
import glob
import json
import os
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score, roc_auc_score)

warnings.filterwarnings("ignore")
PC = [f"prob_class_{k}" for k in range(5)]
MAIN = ("efficientnet_b4", "focal", "on")
NAMES = {("efficientnet_b4", "focal", "on"): "EfficientNet-B4 (focal + sampler)",
         ("resnet50", "focal", "on"): "ResNet-50 (focal + sampler)",
         ("densenet121", "focal", "on"): "DenseNet-121 (focal + sampler)",
         ("efficientnet_b4", "ce", "off"): "EfficientNet-B4: CE, no sampler",
         ("efficientnet_b4", "focal", "off"): "EfficientNet-B4: focal, no sampler",
         ("efficientnet_b4", "ce", "on"): "EfficientNet-B4: CE + sampler"}
RUN_RE = re.compile(r"^(?P<bb>[a-z0-9_]+)__(?P<loss>focal|ce)__sampler-(?P<smp>on|off)__outer(?P<k>\d)$")


# ============================================================================ metrics
def ece15(y, P):
    conf = P.max(1); corr = (P.argmax(1) == y).astype(float)
    bins = np.minimum((conf * 15).astype(int), 14); e = 0.0
    for b in range(15):
        m = bins == b
        if m.any():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return e


def brier(y, P):
    Y = np.eye(5)[y]
    return float(((P - Y) ** 2).sum(1).mean())


def auc_fast(t, s):
    """Mann-Whitney AUC with tie handling (equals sklearn roc_auc_score)."""
    t = np.asarray(t, bool); n1 = t.sum(); n0 = len(t) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort"); ss = np.asarray(s)[order]
    ranks = np.empty(len(ss)); i = 0
    starts = np.r_[0, np.flatnonzero(ss[1:] != ss[:-1]) + 1]; ends = np.r_[starts[1:], len(ss)]
    avg = (starts + ends + 1) / 2.0
    ranks[order] = np.repeat(avg, ends - starts)
    return (ranks[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def multiclass_metrics(y, P, pred=None):
    pred = P.argmax(1) if pred is None else pred
    n = len(y); C = np.bincount(y * 5 + pred, minlength=25).reshape(5, 5).astype(float)
    tp = np.diag(C); sup = C.sum(1); pp = C.sum(0)
    rec = np.divide(tp, sup, out=np.zeros(5), where=sup > 0)
    prec = np.divide(tp, pp, out=np.zeros(5), where=pp > 0)
    f1 = np.divide(2 * tp, sup + pp, out=np.zeros(5), where=(sup + pp) > 0)
    present = sup > 0
    Wq = (np.subtract.outer(np.arange(5), np.arange(5)) ** 2) / 16.0
    E = np.outer(sup, pp) / n
    out = {"accuracy": tp.sum() / n, "balanced_accuracy": rec[present].mean(), "macro_f1": f1.mean(),
           "weighted_f1": (f1 * sup).sum() / n, "macro_precision": prec.mean(),
           "qwk": 1 - (Wq * C).sum() / (Wq * E).sum() if (Wq * E).sum() > 0 else np.nan}
    aucs = [auc_fast(y == c, P[:, c]) for c in range(5)]
    out["macro_auc_ovr"] = np.nanmean(aucs) if all(np.isfinite(aucs)) else np.nan
    out["log_loss"] = float(-np.log(np.clip(P[np.arange(n), y], 1e-15, 1)).mean())
    out["ece15"] = ece15(y, P); out["brier"] = brier(y, P)
    d = pred - y
    out.update({"mae": np.abs(d).mean(), "rmse": np.sqrt((d ** 2).mean()), "within_one": (np.abs(d) <= 1).mean(),
                "large_error_ge2": (np.abs(d) >= 2).mean(), "undergrading": (d < 0).mean(), "overgrading": (d > 0).mean()})
    return out


def binary_metrics(t, d, s):
    tp = int((t & d).sum()); fp = int((~t & d).sum()); fn = int((t & ~d).sum()); tn = int((~t & ~d).sum())
    se = tp / max(tp + fn, 1); sp = tn / max(tn + fp, 1)
    out = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "prevalence": t.mean(), "referral_rate": d.mean(),
           "sensitivity": se, "specificity": sp, "PPV": tp / (tp + fp) if tp + fp else np.nan,
           "NPV": tn / (tn + fn) if tn + fn else np.nan, "LR_pos": se / (1 - sp) if sp < 1 else np.inf,
           "LR_neg": (1 - se) / sp if sp > 0 else np.inf, "DOR": (tp * tn) / (fp * fn) if fp * fn else np.inf,
           "youden": se + sp - 1}
    out["roc_auc"] = auc_fast(t, s)
    return out


def per_class(y, P):
    pred = P.argmax(1); rows = []
    for c in range(5):
        t = y == c; d = pred == c
        rows.append({"grade": c, "n": int(t.sum()), "precision": precision_score(t, d, zero_division=0),
                     "recall": recall_score(t, d, zero_division=0), "f1": f1_score(t, d, zero_division=0),
                     "auc": auc_fast(t, P[:, c])})
    return pd.DataFrame(rows)


# ============================================================================ bootstrap
class Boot:
    def __init__(self, groups, B, seed):
        g = pd.Series(groups).astype(str).values
        order = np.argsort(g, kind="stable"); gs = g[order]
        starts = np.r_[0, np.flatnonzero(gs[1:] != gs[:-1]) + 1]; ends = np.r_[starts[1:], len(gs)]
        self.pos = [order[s:e] for s, e in zip(starts, ends)]
        rng = np.random.default_rng(seed)
        self.draws = [rng.integers(0, len(self.pos), size=len(self.pos)) for _ in range(B)]

    def idx(self, b):
        return np.concatenate([self.pos[i] for i in self.draws[b]])

    def ci(self, fn, *arrays):
        """fn(*arrays_subset) -> dict; returns DataFrame metric, estimate, lower, upper."""
        est = fn(*arrays); reps = []
        for b in range(len(self.draws)):
            i = self.idx(b); reps.append(fn(*[a[i] for a in arrays]))
        R = pd.DataFrame(reps)
        return pd.DataFrame([{"metric": k, "estimate": v, "lower_95": R[k].quantile(0.025), "upper_95": R[k].quantile(0.975)}
                             for k, v in est.items() if np.isscalar(v)]), R


def fmt_ci(df):
    return {r.metric: r.estimate for r in df.itertuples()}


# ============================================================================ calibration / thresholds
def fit_ordinal_calibration(y, P):
    maps = []
    for k in range(1, 5):
        q = P[:, k:].sum(1); t = (y >= k).astype(float)
        maps.append(IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(q, t))
    return maps


def apply_ordinal_calibration(maps, P):
    Q = np.column_stack([maps[k - 1].predict(P[:, k:].sum(1)) for k in range(1, 5)])
    Q = np.minimum.accumulate(Q, axis=1)                       # q1 >= q2 >= q3 >= q4
    cum = np.column_stack([np.ones(len(P)), Q, np.zeros(len(P))])
    C = cum[:, :-1] - cum[:, 1:]
    return np.clip(C, 0, 1)


def threshold_for_sensitivity(score, t, target):
    s = np.sort(score[t]); return s[int(np.floor((1 - target) * len(s)))]


def net_benefit(t, s, th):
    d = s >= th; n = len(t)
    return (t & d).sum() / n - (~t & d).sum() / n * th / (1 - th)


# ============================================================================ loading
def load_runs(runs_dir):
    runs = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, "*__outer*"))):
        m = RUN_RE.match(os.path.basename(d))
        if not m or not os.path.exists(os.path.join(d, "DONE")):
            continue
        cfg = (m["bb"], m["loss"], m["smp"]); k = int(m["k"])
        rec = {"dir": d}
        for split in ("inner_val", "outer_test", "external_aptos"):
            p = os.path.join(d, f"pred_{split}.csv")
            if os.path.exists(p):
                rec[split] = pd.read_csv(p)
        rec["history"] = pd.read_csv(os.path.join(d, "history.csv"))
        rec["meta"] = json.load(open(os.path.join(d, "run_meta.json")))
        runs.setdefault(cfg, {})[k] = rec
    return runs


def pooled(runs_cfg, split, folds_df=None, ks=None):
    ks = sorted(runs_cfg) if ks is None else ks
    df = pd.concat([runs_cfg[k][split].assign(outer_fold=k) for k in ks], ignore_index=True)
    if folds_df is not None:
        df = df.merge(folds_df[["image_id", "subject_id", "eye_side"]], on="image_id", how="left", validate="many_to_one")
    return df


def calibrated_outer(runs_cfg, ks):
    """Fit maps on each fold's inner-val predictions and apply to that fold's outer-test and APTOS predictions."""
    out_t, out_e, maps_all = [], [], {}
    for k in ks:
        iv = runs_cfg[k]["inner_val"]; maps = fit_ordinal_calibration(iv.label.values, iv[PC].values); maps_all[k] = maps
        ot = runs_cfg[k]["outer_test"].copy(); ot[PC] = apply_ordinal_calibration(maps, ot[PC].values); out_t.append(ot)
        if "external_aptos" in runs_cfg[k]:
            ex = runs_cfg[k]["external_aptos"].copy(); ex[PC] = apply_ordinal_calibration(maps, ex[PC].values); out_e.append(ex.assign(outer_fold=k))
    return pd.concat(out_t, ignore_index=True), (pd.concat(out_e, ignore_index=True) if out_e else None), maps_all


def ensemble_external(dfs):
    """Average the five fold models' probabilities per external image."""
    d = pd.concat(dfs, ignore_index=True)
    g = d.groupby("image_id")
    E = g[PC].mean(); E["label"] = g.label.first(); E["n_models"] = g.size()
    return E.reset_index()


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="results_nested")
    ap.add_argument("--folds", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "fold_assignments.csv"))
    ap.add_argument("--legacy_oof", default="")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--primary", default="efficientnet_b4,focal,on", help="backbone,loss,sampler of the model given the full analysis")
    ap.add_argument("--skip_comparison", action="store_true", help="skip the model-comparison and external tables of the other models")
    a = ap.parse_args()
    global MAIN
    MAIN = tuple(a.primary.split(","))
    os.makedirs(a.out, exist_ok=True)
    folds = pd.read_csv(a.folds)
    runs = load_runs(a.runs)
    assert MAIN in runs, "primary EfficientNet-B4 runs not found"
    inv = {cfg: sorted(v) for cfg, v in runs.items()}
    json.dump({"|".join(k): v for k, v in inv.items()}, open(f"{a.out}/runs_found.json", "w"), indent=1)
    print("runs found:", {NAMES.get(k, k): v for k, v in inv.items()})

    # ----------------------------------------------------------------- training records
    rec_rows, curves = [], []
    for cfg, rr in runs.items():
        for k, r in rr.items():
            m = r["meta"]; h = r["history"]
            rec_rows.append({"model": NAMES.get(cfg, str(cfg)), "outer_fold": k, "epochs_run": m["epochs_run"], "best_epoch": m["best_epoch"],
                             "best_inner_val_macro_f1": m["best_inner_val_macro_f1"], "train_hours": m["train_wallclock_seconds"] / 3600,
                             "minutes_per_epoch": h.epoch_seconds.mean() / 60, "gpu": m["env"]["gpu"], "gpu_peak_mem_gb": h.gpu_peak_mem_gb.max(),
                             "n_train": m["n_train"], "n_inner_val": m["n_inner_val"], "n_outer_test": m["n_outer_test"],
                             "torch": m["env"]["torch"], "torchvision": m["env"]["torchvision"], "best_model_sha256": m["best_model_sha256"]})
            curves.append(h.assign(model=NAMES.get(cfg, str(cfg)), outer_fold=k))
    pd.DataFrame(rec_rows).sort_values(["model", "outer_fold"]).to_csv(f"{a.out}/training_records.csv", index=False)
    pd.concat(curves).to_csv(f"{a.out}/learning_curves.csv", index=False)
    env = runs[MAIN][sorted(runs[MAIN])[0]]["meta"]["env"]; json.dump(env, open(f"{a.out}/software_environment.json", "w"), indent=1)

    # ----------------------------------------------------------------- primary model
    ks = inv[MAIN]
    prim = pooled(runs[MAIN], "outer_test", folds, ks)
    y = prim.label.values; P = prim[PC].values; G = prim.subject_id.values
    boot = Boot(G, a.B, a.seed)
    T, _ = boot.ci(lambda y_, P_: multiclass_metrics(y_, P_), y, P); T.to_csv(f"{a.out}/primary_metrics.csv", index=False)
    pcs = per_class(y, P)
    _, Rpc = boot.ci(lambda y_, P_: {f"{s}_{c}": v for c, row in per_class(y_, P_).set_index("grade").iterrows() for s, v in row.items() if s != "n"}, y, P)
    for s in ("precision", "recall", "f1", "auc"):
        pcs[f"{s}_lower_95"] = [Rpc[f"{s}_{c}"].quantile(0.025) for c in range(5)]
        pcs[f"{s}_upper_95"] = [Rpc[f"{s}_{c}"].quantile(0.975) for c in range(5)]
    pcs.to_csv(f"{a.out}/primary_per_class.csv", index=False)
    pd.DataFrame(confusion_matrix(y, P.argmax(1), labels=range(5)), index=[f"true_{i}" for i in range(5)],
                 columns=[f"pred_{j}" for j in range(5)]).to_csv(f"{a.out}/primary_confusion_matrix.csv")
    pd.DataFrame([{"outer_fold": k, **multiclass_metrics(prim[prim.outer_fold == k].label.values, prim[prim.outer_fold == k][PC].values)} for k in ks]
                 ).to_csv(f"{a.out}/primary_per_fold.csv", index=False)

    # endpoints (image level)
    rows = []
    for nm, kk in (("any_DR_ge1", 1), ("referable_DR_ge2", 2), ("vision_threatening_ge3", 3)):
        t = y >= kk; d = P.argmax(1) >= kk; s = P[:, kk:].sum(1)
        df, _ = boot.ci(lambda t_, d_, s_: binary_metrics(t_, d_, s_), t, d, s)
        rows.append(df.assign(endpoint=nm, level="image"))
    # group level (either eye): referral if either eye is predicted / truly at or above the grade
    gdf = prim.assign(pred=P.argmax(1))
    for kk in (1, 2, 3):
        gdf[f"s{kk}"] = P[:, kk:].sum(1)
    agg = gdf.groupby("subject_id").agg(label=("label", "max"), pred=("pred", "max"), n=("image_id", "size"),
                                        s1=("s1", "max"), s2=("s2", "max"), s3=("s3", "max")).reset_index()
    gboot = Boot(agg.subject_id.values, a.B, a.seed)
    for nm, kk in (("any_DR_ge1", 1), ("referable_DR_ge2", 2), ("vision_threatening_ge3", 3)):
        t = agg.label.values >= kk; d = agg.pred.values >= kk; s = agg[f"s{kk}"].values
        df, _ = gboot.ci(lambda t_, d_, s_: binary_metrics(t_, d_, s_), t, d, s)
        rows.append(df.assign(endpoint=nm, level="group_either_eye"))
    pd.concat(rows).to_csv(f"{a.out}/primary_endpoints.csv", index=False)

    # missed referable cases by grade, prevalence-adjusted values
    fnm = (y >= 2) & (P.argmax(1) < 2)
    mc = pd.crosstab(pd.Series(y[fnm], name="true_grade"), pd.Series(P.argmax(1)[fnm], name="predicted_grade"))
    mc["total"] = mc.sum(axis=1); mc["n_true_grade"] = [int((y == g).sum()) for g in mc.index]; mc.to_csv(f"{a.out}/primary_missed_referable.csv")
    bm = binary_metrics(y >= 2, P.argmax(1) >= 2, P[:, 2:].sum(1)); se, sp = bm["sensitivity"], bm["specificity"]
    pd.DataFrame([{"prevalence": p, "PPV": se * p / (se * p + (1 - sp) * (1 - p)), "NPV": sp * (1 - p) / (sp * (1 - p) + (1 - se) * p),
                   "referrals_per_1000": 1000 * (se * p + (1 - sp) * (1 - p)), "missed_per_1000": 1000 * (1 - se) * p}
                  for p in (bm["prevalence"], 0.05, 0.10, 0.20, 0.30)]).to_csv(f"{a.out}/primary_prevalence_adjusted.csv", index=False)

    # ----------------------------------------------------------------- calibration (inner-val fitted)
    calt, cale, maps = calibrated_outer(runs[MAIN], ks)
    calt = calt.merge(prim[["image_id", "subject_id"]], on="image_id")
    calt = prim[["image_id"]].merge(calt, on="image_id")      # same order as prim
    Pc = calt[PC].values
    Tc, _ = boot.ci(lambda y_, P_: multiclass_metrics(y_, P_), y, Pc); Tc.to_csv(f"{a.out}/calibrated_metrics.csv", index=False)
    per_class(y, Pc).to_csv(f"{a.out}/calibrated_per_class.csv", index=False)
    pd.DataFrame({"grade": range(5), "raw_predicted": np.bincount(P.argmax(1), minlength=5), "calibrated_predicted": np.bincount(Pc.argmax(1), minlength=5),
                  "true": np.bincount(y, minlength=5)}).to_csv(f"{a.out}/calibration_decision_counts.csv", index=False)
    diff, _ = boot.ci(lambda y_, P_, Q_: {k: multiclass_metrics(y_, Q_)[k] - multiclass_metrics(y_, P_)[k] for k in
                                          ("accuracy", "balanced_accuracy", "macro_f1", "qwk", "macro_auc_ovr", "log_loss", "ece15", "brier", "mae", "within_one")}, y, P, Pc)
    diff.to_csv(f"{a.out}/calibration_paired_differences.csv", index=False)
    # reliability of cumulative endpoints P(Y>=k), raw vs calibrated, 10 equal-width bins
    rel = []
    for kk in range(1, 5):
        for lab, M in (("raw", P), ("calibrated", Pc)):
            q = M[:, kk:].sum(1); t = (y >= kk).astype(float); b = np.minimum((q * 10).astype(int), 9)
            for i in range(10):
                m = b == i
                if m.any():
                    rel.append({"endpoint": f"P(Y>={kk})", "probabilities": lab, "bin": i, "n": int(m.sum()), "mean_predicted": q[m].mean(), "observed": t[m].mean()})
            e = sum((b == i).mean() * abs(t[b == i].mean() - q[b == i].mean()) for i in range(10) if (b == i).any())
            rel.append({"endpoint": f"P(Y>={kk})", "probabilities": lab, "bin": "ECE10", "n": len(q), "mean_predicted": e, "observed": np.nan})
    pd.DataFrame(rel).to_csv(f"{a.out}/cumulative_reliability.csv", index=False)

    # ----------------------------------------------------------------- squared-distance (posterior-mean) decision
    sq = []
    for lab, M in (("raw", P), ("calibrated", Pc)):
        pr = np.clip(np.rint(M @ np.arange(5)), 0, 4).astype(int)
        df, _ = boot.ci(lambda y_, M_: multiclass_metrics(y_, M_, np.clip(np.rint(M_ @ np.arange(5)), 0, 4).astype(int)), y, M)
        sq.append(df.assign(probabilities=lab, decisions_changed_vs_argmax=int((pr != M.argmax(1)).sum())))
    pd.concat(sq).to_csv(f"{a.out}/squared_distance_rule.csv", index=False)

    # ----------------------------------------------------------------- referral thresholds chosen on inner-val
    thr_rows = []
    for target in (0.85, 0.90, 0.95):
        dec = np.zeros(len(prim), bool); ths = {}
        for k in ks:
            iv = runs[MAIN][k]["inner_val"]; th = threshold_for_sensitivity(iv[PC].values[:, 2:].sum(1), iv.label.values >= 2, target); ths[k] = th
            m = prim.outer_fold.values == k; dec[m] = P[m, 2:].sum(1) >= th
        df, _ = boot.ci(lambda t_, d_, s_: binary_metrics(t_, d_, s_), y >= 2, dec, P[:, 2:].sum(1))
        d2 = fmt_ci(df); lohi = df.set_index("metric")
        thr_rows.append({"target_sensitivity": target, "thresholds": ";".join(f"{k}:{v:.4f}" for k, v in ths.items()),
                         **{m_: d2[m_] for m_ in ("sensitivity", "specificity", "PPV", "NPV", "referral_rate", "LR_pos", "LR_neg")},
                         **{f"{m_}_lower_95": lohi.loc[m_, "lower_95"] for m_ in ("sensitivity", "specificity", "PPV", "NPV")},
                         **{f"{m_}_upper_95": lohi.loc[m_, "upper_95"] for m_ in ("sensitivity", "specificity", "PPV", "NPV")},
                         "missed_grade3_4": int(((y >= 3) & ~dec).sum()), "n_grade3_4": int((y >= 3).sum())})
    pd.DataFrame(thr_rows).to_csv(f"{a.out}/referral_thresholds_innerval.csv", index=False)
    t2 = y >= 2; prev = t2.mean()
    pd.DataFrame([{"threshold": th, "net_benefit_raw": net_benefit(t2, P[:, 2:].sum(1), th), "net_benefit_calibrated": net_benefit(t2, Pc[:, 2:].sum(1), th),
                   "refer_all": prev - (1 - prev) * th / (1 - th), "refer_none": 0.0} for th in np.round(np.arange(0.05, 0.51, 0.01), 2)]
                 ).to_csv(f"{a.out}/decision_curve.csv", index=False)

    # ----------------------------------------------------------------- model comparison (common folds, paired)
    comp_rows, pair_rows = [], []
    keym = ("balanced_accuracy", "macro_f1", "qwk", "macro_auc_ovr", "log_loss", "ece15", "mae")
    for cfg in ([MAIN] if a.skip_comparison else runs):
        common = sorted(set(inv[cfg]) & set(ks))
        if not common:
            continue
        A = pooled(runs[cfg], "outer_test", folds, common); Bm = pooled(runs[MAIN], "outer_test", folds, common)
        A = Bm[["image_id"]].merge(A, on="image_id")
        yy = Bm.label.values; PA = A[PC].values; PB = Bm[PC].values
        bt = Boot(Bm.subject_id.values, a.B, a.seed)
        def f(y_, PA_):
            mm = multiclass_metrics(y_, PA_); mm["referable_auc"] = auc_fast(y_ >= 2, PA_[:, 2:].sum(1))
            bb_ = binary_metrics(y_ >= 2, PA_.argmax(1) >= 2, PA_[:, 2:].sum(1)); mm["referable_sensitivity"] = bb_["sensitivity"]; mm["referable_specificity"] = bb_["specificity"]
            return mm
        df, _ = bt.ci(f, yy, PA)
        comp_rows.append(df.assign(model=NAMES.get(cfg, str(cfg)), folds=",".join(map(str, common)), n_images=len(yy)))
        if cfg != MAIN:
            dd, _ = bt.ci(lambda y_, PA_, PB_: {k: f(y_, PA_)[k] - f(y_, PB_)[k] for k in (*keym, "referable_auc")}, yy, PA, PB)
            pair_rows.append(dd.assign(model=NAMES.get(cfg, str(cfg)), versus=NAMES[MAIN], folds=",".join(map(str, common))))
    pd.concat(comp_rows).to_csv(f"{a.out}/model_comparison.csv", index=False)
    if pair_rows:
        pd.concat(pair_rows).to_csv(f"{a.out}/model_comparison_paired_differences.csv", index=False)

    # ----------------------------------------------------------------- external validation: APTOS 2019
    ext_rows = []
    for cfg in ([MAIN] if a.skip_comparison else runs):
        kk_ = [k for k in inv[cfg] if "external_aptos" in runs[cfg][k]]
        if not kk_:
            continue
        E = ensemble_external([runs[cfg][k]["external_aptos"] for k in kk_])
        ye = E.label.values.astype(int); Pe = E[PC].values
        eb = Boot(E.image_id.values, a.B, a.seed)
        def fe(y_, P_):
            mm = multiclass_metrics(y_, P_)
            bb_ = binary_metrics(y_ >= 2, P_.argmax(1) >= 2, P_[:, 2:].sum(1))
            mm.update({f"referable_{k}": bb_[k] for k in ("sensitivity", "specificity", "PPV", "NPV", "roc_auc", "LR_pos", "LR_neg")})
            return mm
        df, _ = eb.ci(fe, ye, Pe)
        ext_rows.append(df.assign(model=NAMES.get(cfg, str(cfg)), probabilities="raw (mean of fold models)", n_models=len(kk_), n_images=len(ye)))
        if cfg == MAIN:
            _, cale_, _ = calibrated_outer(runs[cfg], kk_)
            Ec = ensemble_external([cale_[cale_.outer_fold == k] for k in kk_]); Ec = E[["image_id"]].merge(Ec, on="image_id")
            dfc, _ = eb.ci(fe, ye, Ec[PC].values)
            ext_rows.append(dfc.assign(model=NAMES[cfg], probabilities="calibrated on EyePACS inner-val (mean of fold models)", n_models=len(kk_), n_images=len(ye)))
            per_class(ye, Pe).to_csv(f"{a.out}/external_aptos_per_class.csv", index=False)
            pd.DataFrame(confusion_matrix(ye, Pe.argmax(1), labels=range(5)), index=[f"true_{i}" for i in range(5)],
                         columns=[f"pred_{j}" for j in range(5)]).to_csv(f"{a.out}/external_aptos_confusion_matrix.csv")
            pf = [{"outer_fold": k, **multiclass_metrics(runs[cfg][k]["external_aptos"].label.values.astype(int), runs[cfg][k]["external_aptos"][PC].values)} for k in kk_]
            pd.DataFrame(pf).to_csv(f"{a.out}/external_aptos_per_fold_model.csv", index=False)
    if ext_rows:
        pd.concat(ext_rows).to_csv(f"{a.out}/external_aptos.csv", index=False)

    # ----------------------------------------------------------------- legacy protocol comparison
    if a.legacy_oof and os.path.exists(a.legacy_oof):
        L = pd.read_csv(a.legacy_oof); L = prim[["image_id"]].merge(L, on="image_id")
        dl, _ = boot.ci(lambda y_, PN_, PL_: {k: multiclass_metrics(y_, PN_)[k] - multiclass_metrics(y_, PL_)[k] for k in keym}, y, P, L[PC].values)
        dl.to_csv(f"{a.out}/nested_minus_legacy.csv", index=False)
        Tl, _ = boot.ci(lambda y_, P_: multiclass_metrics(y_, P_), y, L[PC].values); Tl.to_csv(f"{a.out}/legacy_metrics_same_images.csv", index=False)

    # ----------------------------------------------------------------- example lists for figures (needs images; see make_example_figure.py)
    pr = prim.assign(pred=P.argmax(1), conf=P.max(1), p_true=P[np.arange(len(y)), y])
    pr[(pr.label == 1) & (pr.pred != 1)].sort_values("conf", ascending=False).head(12).to_csv(f"{a.out}/examples_grade1_errors.csv", index=False)
    pr[(pr.label >= 3) & (pr.pred < 2)].sort_values(["label", "conf"], ascending=[False, False]).to_csv(f"{a.out}/examples_missed_severe_pdr.csv", index=False)
    print("analysis written to", a.out)


if __name__ == "__main__":
    main()

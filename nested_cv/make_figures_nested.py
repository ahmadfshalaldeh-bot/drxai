"""Figures for the nested study, drawn from the CSV files written by analyze_nested.py.

Usage: python make_figures_nested.py --res results_nested --out results_nested/figures
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
MAIN = "EfficientNet-B4 (focal + sampler)"


def learning_curves(res, out):
    L = pd.read_csv(f"{res}/learning_curves.csv")
    models = [m for m in [MAIN, "ResNet-50 (focal + sampler)", "DenseNet-121 (focal + sampler)"] if m in set(L.model)]
    fig, ax = plt.subplots(len(models), 3, figsize=(10, 2.6 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for k, g in L[L.model == m].groupby("outer_fold"):
            for j, (col, lab) in enumerate((("train_loss", "Training loss"), ("inner_val_nll", "Inner-validation log loss"),
                                            ("inner_val_macro_f1", "Inner-validation macro-F1"))):
                ax[i, j].plot(g.epoch, g[col], marker="o", ms=2.5, lw=1, label=f"outer fold {k}")
                best = g[g.improved].epoch.max()
                if j == 2 and pd.notna(best):
                    ax[i, j].scatter([best], g.loc[g.epoch == best, col], s=25, facecolors="none", edgecolors="k", zorder=3)
                ax[i, j].set_title(f"{m}\n{lab}" if j == 0 else lab, fontsize=8.5, loc="left")
                ax[i, j].set_xlabel("Epoch")
    ax[0, 2].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/learning_curves.png"); plt.close(fig)


def reliability(res, out):
    R = pd.read_csv(f"{res}/cumulative_reliability.csv"); R = R[R.bin != "ECE10"].copy()
    E = pd.read_csv(f"{res}/cumulative_reliability.csv"); E = E[E.bin == "ECE10"]
    fig, ax = plt.subplots(1, 4, figsize=(11, 3))
    for i, k in enumerate(range(1, 5)):
        a = ax[i]; a.plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
        for lab, c in (("raw", "#c0504d"), ("calibrated", "#1f4e79")):
            r = R[(R.endpoint == f"P(Y>={k})") & (R.probabilities == lab) & (R.n >= 30)]  # bins with <30 images not drawn
            e = E[(E.endpoint == f"P(Y>={k})") & (E.probabilities == lab)].mean_predicted.iloc[0]
            a.plot(r.mean_predicted, r.observed, marker="o", ms=3, c=c, label=f"{lab} (ECE {e:.3f})")
        a.set_title(f"Grade \u2265 {k}", loc="left"); a.set_xlabel("Predicted probability"); a.set_xlim(0, 1); a.set_ylim(0, 1)
        a.legend(fontsize=7, frameon=False, loc="upper left")
    ax[0].set_ylabel("Observed proportion")
    fig.tight_layout(); fig.savefig(f"{out}/cumulative_reliability.png"); plt.close(fig)


def decision_curve(res, out):
    D = pd.read_csv(f"{res}/decision_curve.csv")
    fig, a = plt.subplots(figsize=(4.5, 3.2))
    a.plot(D.threshold, D.net_benefit_raw, c="#c0504d", label="Model (raw)")
    a.plot(D.threshold, D.net_benefit_calibrated, c="#1f4e79", label="Model (calibrated)")
    a.plot(D.threshold, D.refer_all, c="grey", ls="--", label="Refer all")
    a.axhline(0, c="k", lw=0.8, label="Refer none")
    a.set_ylim(min(-0.02, D[["net_benefit_raw", "net_benefit_calibrated"]].min().min() - 0.01), D.refer_all.max() + 0.03)
    a.set_xlabel("Threshold probability (referable DR)"); a.set_ylabel("Net benefit"); a.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/decision_curve.png"); plt.close(fig)


def model_comparison(res, out):
    C = pd.read_csv(f"{res}/model_comparison.csv")
    mets = [("qwk", "QWK"), ("macro_f1", "Macro-F1"), ("referable_auc", "Referable DR AUC")]
    models = list(dict.fromkeys(C.model)); models = [MAIN] + [m for m in models if m != MAIN]
    fig, ax = plt.subplots(1, 3, figsize=(11, 0.45 * len(models) + 1.2), sharey=True)
    for j, (m, lab) in enumerate(mets):
        d = C[C.metric == m].set_index("model").loc[models]
        y = np.arange(len(models))[::-1]
        ax[j].errorbar(d.estimate, y, xerr=[d.estimate - d.lower_95, d.upper_95 - d.estimate], fmt="o", c="#1f4e79", ms=4, capsize=2)
        ax[j].set_title(lab, loc="left")
    ax[0].set_yticks(np.arange(len(models))[::-1]); ax[0].set_yticklabels([f"{m} [folds {f}]" for m, f in C.drop_duplicates("model").set_index("model").loc[models].folds.items()], fontsize=7.5)
    fig.tight_layout(); fig.savefig(f"{out}/model_comparison.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results_nested"); ap.add_argument("--out", default="")
    a = ap.parse_args(); out = a.out or f"{a.res}/figures"; os.makedirs(out, exist_ok=True)
    for f in (learning_curves, reliability, decision_curve, model_comparison):
        f(a.res, out); print("wrote", f.__name__)

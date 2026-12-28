"""Paper figures for the revision (two EfficientNet-B4 models in full, all models in comparison).
Usage: python make_paper_figures.py --a results_focal_sampler --b results_ce_nosampler --out figs"""
import argparse, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
A_LAB = "EfficientNet-B4, focal loss + sampler (pre-specified)"; B_LAB = "EfficientNet-B4, cross-entropy, no sampler"
CA, CB = "#1f4e79", "#c55a11"

def design(out):
    fig, ax = plt.subplots(figsize=(10, 4.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.1, 4.2)
    cols = {"train": "#d9e2f3", "val": "#fde9d9", "test": "#e2efda"}
    ax.text(0.05, 4.0, "Nested group-aware five-fold cross-validation (17,563 left/right groups, 35,126 EyePACS images)", fontsize=9.5, weight="bold")
    for k in range(5):
        y = 3.35 - k * 0.55; ax.text(0.05, y + 0.12, f"Outer fold {k}", fontsize=8.5)
        for f in range(5):
            role = "test" if f == k else ("val" if f == (k + 1) % 5 else "train")
            ax.add_patch(FancyBboxPatch((1.1 + f * 0.62, y), 0.56, 0.38, boxstyle="round,pad=0.01", fc=cols[role], ec="grey", lw=0.6))
            ax.text(1.38 + f * 0.62, y + 0.19, {"train": "Train", "val": "Val", "test": "Test"}[role], ha="center", va="center", fontsize=7.5)
    leg = (("train", "Training (3 folds)"), ("val", "Inner validation: LR schedule, early stopping,\ncheckpoint, calibration maps, thresholds"), ("test", "Outer test: evaluation only"))
    for i, (r, t) in enumerate(leg):
        y = 0.62 - i * 0.3
        ax.add_patch(FancyBboxPatch((1.1, y), 0.3, 0.2, boxstyle="round,pad=0.01", fc=cols[r], ec="grey", lw=0.6))
        ax.text(1.5, y + 0.1, t, fontsize=7, va="center")
    steps = ["Image audit and\nGraham preprocessing", "6 configurations × 5 outer folds\n(3 backbones; 3 loss/sampler ablations)",
             "Pooled outer-test predictions\n(every image predicted once)", "Ordinal calibration and referral\nthresholds fitted on inner validation",
             "Five-class, ordinal, referral (image and\nperson level) and decision-curve analysis", "External test: APTOS 2019\n(3662 images, no retraining)"]
    for i, s in enumerate(steps):
        y = 3.45 - i * 0.62
        ax.add_patch(FancyBboxPatch((5.0, y), 4.8, 0.5, boxstyle="round,pad=0.02", fc="white", ec=CA, lw=0.9))
        ax.text(7.4, y + 0.25, s, ha="center", va="center", fontsize=7.6)
        if i < len(steps) - 1: ax.annotate("", xy=(7.4, y - 0.1), xytext=(7.4, y + 0.0), arrowprops=dict(arrowstyle="-|>", color=CA, lw=0.8))
    fig.savefig(f"{out}/fig1_design.png", bbox_inches="tight"); plt.close(fig)

def curves(a, out):
    L = pd.read_csv(f"{a}/learning_curves.csv")
    ms = [("EfficientNet-B4 (focal + sampler)", A_LAB), ("EfficientNet-B4: CE, no sampler", B_LAB)]
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    for i, (m, lab) in enumerate(ms):
        for k, g in L[L.model == m].groupby("outer_fold"):
            for j, (col, t) in enumerate((("train_loss", "Training loss"), ("inner_val_nll", "Inner-validation log loss"), ("inner_val_macro_f1", "Inner-validation macro-F1"))):
                ax[i, j].plot(g.epoch, g[col], marker="o", ms=2.2, lw=1, label=f"Outer fold {k}")
                if j == 2:
                    b = g.loc[g[col].idxmax()]; ax[i, j].scatter([b.epoch], [b[col]], s=28, facecolors="none", edgecolors="k", zorder=3)
                ax[i, j].set_title(t, fontsize=8.5, loc="left")
        ax[i, 0].text(-0.28, 0.5, lab.replace(", ", ",\n", 1), transform=ax[i, 0].transAxes, rotation=90, va="center", ha="center", fontsize=8)
    for j in range(3): ax[1, j].set_xlabel("Epoch")
    ax[0, 2].legend(fontsize=6.5, frameon=False, ncol=1)
    fig.tight_layout(); fig.savefig(f"{out}/fig4_learning_curves.png"); plt.close(fig)

def confusion(a, b, out):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for x, d, lab in ((ax[0], a, A_LAB), (ax[1], b, B_LAB)):
        C = pd.read_csv(f"{d}/primary_confusion_matrix.csv", index_col=0).values; R = C / C.sum(1, keepdims=True)
        x.imshow(R, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                x.text(j, i, f"{C[i, j]}\n{R[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if R[i, j] > 0.55 else "black")
        x.set_xticks(range(5)); x.set_yticks(range(5)); x.set_xlabel("Predicted grade"); x.set_ylabel("Reference grade"); x.set_title(lab, fontsize=8.5)
        x.spines[:].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{out}/fig5_confusion.png"); plt.close(fig)

def reliability(a, b, out):
    fig, ax = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True, sharey=True)
    for i, (d, lab) in enumerate(((a, A_LAB), (b, B_LAB))):
        R = pd.read_csv(f"{d}/cumulative_reliability.csv"); E = R[R.bin == "ECE10"]; R = R[R.bin != "ECE10"].copy(); R["n"] = R.n.astype(int)
        for k in range(1, 5):
            x = ax[i, k - 1]; x.plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
            for p, c in (("raw", "#c00000"), ("calibrated", CA)):
                r = R[(R.endpoint == f"P(Y>={k})") & (R.probabilities == p) & (R.n >= 30)]
                e = E[(E.endpoint == f"P(Y>={k})") & (E.probabilities == p)].mean_predicted.iloc[0]
                x.plot(r.mean_predicted, r.observed, marker="o", ms=3, c=c, lw=1, label=f"{p} (ECE {e:.3f})")
            x.legend(fontsize=6.5, frameon=False, loc="upper left"); x.set_title(f"Grade ≥ {k}", fontsize=8.5, loc="left")
            if i == 1: x.set_xlabel("Predicted probability")
        ax[i, 0].set_ylabel(lab.replace(", ", ",\n", 1) + "\nObserved proportion", fontsize=7.5)
    fig.tight_layout(); fig.savefig(f"{out}/fig6_cumulative_reliability.png"); plt.close(fig)

def decision(a, b, out):
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for d, lab, c in ((a, "Focal + sampler", CA), (b, "Cross-entropy, no sampler", CB)):
        D = pd.read_csv(f"{d}/decision_curve.csv")
        ax.plot(D.threshold, D.net_benefit_raw, c=c, lw=1.4, label=f"{lab}, raw")
        ax.plot(D.threshold, D.net_benefit_calibrated, c=c, lw=1.1, ls=":", label=f"{lab}, calibrated")
    ax.plot(D.threshold, D.refer_all, c="grey", ls="--", lw=1, label="Refer all"); ax.axhline(0, c="k", lw=0.7, label="Refer none")
    ax.set_ylim(-0.02, 0.2); ax.set_xlabel("Threshold probability for referable DR"); ax.set_ylabel("Net benefit"); ax.legend(fontsize=6.8, frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/fig7_decision_curve.png"); plt.close(fig)

def comparison(a, out):
    P = pd.read_csv(f"{a}/model_comparison_paired_differences.csv")
    order = ["ResNet-50 (focal + sampler)", "DenseNet-121 (focal + sampler)", "EfficientNet-B4: CE + sampler", "EfficientNet-B4: focal, no sampler", "EfficientNet-B4: CE, no sampler"]
    mets = [("qwk", "QWK"), ("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"), ("referable_auc", "Referable-DR AUC"), ("log_loss", "Log loss (lower is better)")]
    fig, ax = plt.subplots(1, 5, figsize=(12, 3.0), sharey=True)
    y = np.arange(len(order))[::-1]
    for j, (m, t) in enumerate(mets):
        d = P[P.metric == m].set_index("model").loc[order]
        ax[j].errorbar(d.estimate, y, xerr=[d.estimate - d.lower_95, d.upper_95 - d.estimate], fmt="o", ms=4, c=CA, capsize=2)
        ax[j].axvline(0, c="grey", lw=0.8, ls="--"); ax[j].set_title(t, fontsize=8.5, loc="left"); ax[j].set_xlabel("Difference vs. primary")
    ax[0].set_yticks(y); ax[0].set_yticklabels(order, fontsize=7.5)
    fig.tight_layout(); fig.savefig(f"{out}/fig8_model_comparison.png"); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--a"); ap.add_argument("--b"); ap.add_argument("--out")
    x = ap.parse_args(); os.makedirs(x.out, exist_ok=True)
    design(x.out); curves(x.a, x.out); confusion(x.a, x.b, x.out); reliability(x.a, x.b, x.out); decision(x.a, x.b, x.out); comparison(x.a, x.out); print("ok")

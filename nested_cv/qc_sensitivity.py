"""QC sensitivity: metrics without the four low-variance photographs (paired group bootstrap of the change)."""
import sys, pandas as pd, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_nested as A
runs = A.load_runs(sys.argv[1]); folds = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fold_assignments.csv'))
QC = {'1986_left', '34689_left', '43457_left', '32253_right'}
rows = []
for cfg in [("efficientnet_b4", "focal", "on"), ("efficientnet_b4", "ce", "off")]:
    P = A.pooled(runs[cfg], 'outer_test', folds); y = P.label.values; M = P[A.PC].values; keep = ~P.image_id.isin(QC).values
    print(cfg, 'flagged present:', (~keep).sum(), 'labels:', P[~keep][['image_id', 'label', 'pred']].values.tolist())
    b = A.Boot(P.subject_id.values, 1000, 2026)
    keys = ('accuracy', 'balanced_accuracy', 'macro_f1', 'qwk', 'macro_auc_ovr', 'log_loss')
    def f(y_, M_, k_):
        full = A.multiclass_metrics(y_, M_); red = A.multiclass_metrics(y_[k_], M_[k_])
        return {k: red[k] - full[k] for k in keys}
    d, _ = b.ci(f, y, M, keep)
    rows.append(d.assign(model=A.NAMES[cfg]))
out = pd.concat(rows); out.to_csv(sys.argv[2], index=False); print(out.round(5).to_string(index=False))

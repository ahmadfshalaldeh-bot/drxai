"""Paired group-bootstrap differences (CE without sampler minus focal + sampler) for all five-class and endpoint metrics."""
import sys, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_nested as A
runs = A.load_runs(sys.argv[1]); folds = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fold_assignments.csv'))
a = A.pooled(runs[("efficientnet_b4", "focal", "on")], 'outer_test', folds)
b = a[["image_id"]].merge(A.pooled(runs[("efficientnet_b4", "ce", "off")], 'outer_test', folds), on="image_id")
y = a.label.values; PA = a[A.PC].values; PB = b[A.PC].values
boot = A.Boot(a.subject_id.values, 1000, 2026)
def f(y_, PA_, PB_):
    ma, mb = A.multiclass_metrics(y_, PA_), A.multiclass_metrics(y_, PB_)
    out = {k: mb[k] - ma[k] for k in ma}
    for kk, nm in ((1, 'any'), (2, 'ref'), (3, 'vt')):
        ba = A.binary_metrics(y_ >= kk, PA_.argmax(1) >= kk, PA_[:, kk:].sum(1)); bb = A.binary_metrics(y_ >= kk, PB_.argmax(1) >= kk, PB_[:, kk:].sum(1))
        for m in ('sensitivity', 'specificity', 'roc_auc'): out[f'{nm}_{m}'] = bb[m] - ba[m]
    return out
d, _ = boot.ci(f, y, PA, PB); d.to_csv(sys.argv[2], index=False); print(d.round(4).to_string(index=False))

"""In-sample illusion check + temperature-only variant (same protocol as weight_edit.py)."""
import json, numpy as np
from scipy.special import softmax
import weight_edit as w
R = w.blend(); allr = np.arange(w.N)
# (a) in-sample: decision bias fitted on ALL four folds and scored on the same rows (what a leaky edit reports)
d = w.fit_wf1_bias(np.log(R), w.y); Qin = softmax(np.log(R) + d, 1)
print("IN-SAMPLE decision bias  %.5f -> %.5f (d %+.5f)  delta=%s" % (w.wf1(w.y, R), w.wf1(w.y, Qin), w.wf1(w.y, Qin) - w.wf1(w.y, R), np.round(d, 2).tolist()))
# (b) nested temperature only
def temp_only(tr):
    return {g: (w.fit_nll(np.concatenate([l[tr] for l in ls]), np.tile(w.y[tr], len(ls)), True, l2=1e3)[0], np.zeros(10)) for g, ls in w.LOG.items()}, None
Q, fitted = w.nested(temp_only); o = w.compare(Q, R)
print("E6_temp_only  %.5f -> %.5f d %+.5f P %.2f folds %s fixed %d broken %d" % (o['ref'], o['cand'], o['d'], o['P'], o['folds'], o['fixed'], o['broken']))
for f, v in fitted.items(): print(" fold", f, {g: t for g, (t, _) in v['edit'].items()})
r = json.load(open("results_nested.json"))
for f, v in r["E2_temp_bias_nll"]["fitted"].items(): print(" E2 fold", f, {g: t for g, (t, _) in v['edit'].items()})
print("recall ref ", r["E2_temp_bias_nll"]["recall_ref"]); print("recall E2  ", r["E2_temp_bias_nll"]["recall_cand"]); print("support", r["class_support"])

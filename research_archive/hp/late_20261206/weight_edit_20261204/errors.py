"""Where is the deployed 13b ensemble wrong? Strict OOF folds 1-4 (2,104 images)."""
import numpy as np
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import weight_edit as w
R = w.blend(); y = w.y; p = R.argmax(1)
np.set_printoptions(linewidth=200)
C = confusion_matrix(y, p); print("confusion (rows=true):\n", C)
pr, rc, f1, n = precision_recall_fscore_support(y, p, zero_division=0)
for c in range(10): print(f"class {c} n={n[c]:3d} P={pr[c]:.3f} R={rc[c]:.3f} F1={f1[c]:.3f} weighted-F1 loss share={(n[c]/len(y))*(1-f1[c]):.4f}")
off = [(C[i, j], i, j) for i in range(10) for j in range(10) if i != j]; off.sort(reverse=True)
print("top confusions (count, true, pred):", off[:12])
q = {g: np.mean([softmax(l, 1) for l in ls], 0) for g, ls in w.LOG.items()}
print("member standalone wF1:", {g: round(w.wf1(y, v), 4) for g, v in q.items()})
A = np.stack([v.argmax(1) for v in q.values()])
unan = (A == A[0]).all(0); print(f"all 5 members agree on {unan.mean():.3f} of images; accuracy there {(p[unan]==y[unan]).mean():.3f}; errors there {(p[unan]!=y[unan]).sum()} of {(p!=y).sum()} total errors")
oracle = (A == y).any(0); print(f"oracle (some member right) {oracle.mean():.3f} vs ensemble acc {(p==y).mean():.3f}")
conf = R.max(1)
for lo, hi in ((0, .5), (.5, .7), (.7, .9), (.9, 1.01)):
    m = (conf >= lo) & (conf < hi); print(f"conf [{lo},{hi}) n={m.sum()} acc={(p[m]==y[m]).mean():.3f}")
# second-choice analysis: when wrong, is the truth the 2nd choice?
s2 = np.argsort(-R, 1)[:, 1]; wr = p != y; print(f"wrong: truth is 2nd choice {(s2[wr]==y[wr]).mean():.3f}")

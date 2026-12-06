"""T08 - clarifications for (a) meta-level LOFO selection optimism and (b) grey-image weighted-F1 sensitivity.

(a) Meta-level leave-one-fold-out (LOFO) over EXISTING OOF probabilities, for a wider family of
    choices than the 22 Wave4 arms: HP inference policy (hp1..hp5) x Dell weight {0..0.5} x physical
    weight {0..0.2}. Reports in-hindsight best vs LOFO estimate, and per-fold picks.
    This is NOT fully nested cross-fitting: OOF predictions on fold j come from base models whose
    training set contained fold k != j, so labels of the meta-test fold influenced the base models
    that produced the meta-training predictions. Quantifying that would require retraining.
(b) Empirical sensitivity of weighted F1 to the prediction convention on grey-like images: choose a
    random subset of OOF images from classes {2,3,5,6} with size equal to a fraction f of the set, and
    set their predictions either to the supplied label or to its swapped partner (2<->3, 5<->6).
    The difference measures how much weighted F1 can move if grey test images follow one label
    convention and the model the other. f in {0.021, 0.0275, 0.036} (approx. 95% Wilson interval for
    55/2000 grey in the notebook-01 test sample). 200 random subsets per f.
Usage: python t08_statistical_clarification.py <worktree-root>
"""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
R = Path(sys.argv[1]); W4 = R/'outputs/runs/dell/wave4/oof_v1'; PC = [f'p{i}' for i in range(10)]
def load(n): f = pd.read_csv(W4/f'{n}.csv').sort_values('id').reset_index(drop=True); return f, f[PC].to_numpy(float)
ref, _ = load('hp2'); y = ref.label.to_numpy(); fold = ref.fold.to_numpy()
M = {n: load(n)[1] for n in ('hp1', 'hp2', 'hp3', 'hp4', 'hp5', 'dell', 'physical')}
def wf1(p, ix=slice(None)): return f1_score(y[ix], p[ix].argmax(1), average='weighted')
arms = {}
for h in ('hp1', 'hp2', 'hp3', 'hp4', 'hp5'):
    for wd in np.round(np.arange(0, .51, .1), 2):
        for wp in np.round(np.arange(0, .21, .1), 2):
            if wd + wp <= .5: arms[f'{h}|dell{wd}|phys{wp}'] = (1 - wd - wp) * M[h] + wd * M['dell'] + wp * M['physical']
res = {'a_n_arms': len(arms)}
full = {k: wf1(p) for k, p in arms.items()}; best = max(full, key=full.get)
res['a_best_in_hindsight'] = [best, full[best]]
pred = np.empty(len(y), int); picks = {}
for k in (1, 2, 3, 4):
    tr = fold != k; sc = {a: wf1(p, tr) for a, p in arms.items()}; a = max(sc, key=sc.get); picks[k] = [a, sc[a], wf1(arms[a], fold == k)]; pred[fold == k] = arms[a][fold == k].argmax(1)
res['a_lofo_picks'] = picks; res['a_lofo_wf1'] = f1_score(y, pred, average='weighted'); res['a_optimism'] = full[best] - res['a_lofo_wf1']
res['a_hp2_only'] = full['hp2|dell0.0|phys0.0']; res['a_hp2_dell30'] = full['hp2|dell0.3|phys0.0']
# rank stability: how often is the HP70/Dell30 arm within 0.002 of the per-fold best
res['a_top5_in_hindsight'] = sorted(full.items(), key=lambda t: -t[1])[:5]
# (b) grey-convention sensitivity
rng = np.random.default_rng(0); swap = {2: 3, 3: 2, 5: 6, 6: 5}
base_pred = (.7 * M['hp2'] + .3 * M['dell']).argmax(1)
elig = np.flatnonzero(np.isin(y, [2, 3, 5, 6])); out = {}
for f in (.021, .0275, .036):
    n = int(round(f * len(y))); d = []
    for _ in range(200):
        s = rng.choice(elig, n, replace=False)
        a = base_pred.copy(); a[s] = y[s]                      # model agrees with label convention
        b = base_pred.copy(); b[s] = [swap[v] for v in y[s]]   # model predicts the other convention
        d.append(f1_score(y, a, average='weighted') - f1_score(y, b, average='weighted'))
    out[f] = dict(n=n, mean=float(np.mean(d)), min=float(np.min(d)), max=float(np.max(d)))
res['b_full_swing_correct_vs_swapped'] = out
# linear heuristic used in REVIEW.md
res['b_review_heuristic_0.0275x0.139'] = .0275 * .139
print(json.dumps(res, indent=1, default=float))

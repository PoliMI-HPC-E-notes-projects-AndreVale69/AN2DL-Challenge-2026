"""Wave 10 report figures (static PNG, light surface, recessive axes, single-series blue marks)."""
import sys, json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from w10common import W
BLUE, TXT, TXT2, GRID = '#257de0', '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({'font.size': 10, 'text.color': TXT, 'axes.labelcolor': TXT2, 'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.edgecolor': GRID,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white'})
B = json.loads((W / 'ensemble_results/primary_matrix_results.json').read_text())
keys = ['B-A', 'C-A', 'D-A', 'E-A', 'F-A', 'R1-A', 'R2-A', 'R3-A', 'E-B', 'D-DN', 'E-EN', 'B4-A4', 'E4-A4', 'A-A4']
lab = {'B-A': 'B  .5 HP6 + .5 X58  vs A', 'C-A': 'C  .7 HP6 + .3 X58  vs A', 'D-A': 'D  .7 HP6 + .3 Dell-perm  vs A', 'E-A': 'E  .5/.25/.25  vs A',
       'F-A': 'F  .6/.2/.2  vs A', 'R1-A': 'R1 .5 HP6 + .5 HP4-radial  vs A', 'R2-A': 'R2 .7 HP6 + .3 HP4-radial  vs A', 'R3-A': 'R3 .5 HP6/.25 radial/.25 X58  vs A',
       'E-B': 'E vs B (adding Dell to HP6+X58)', 'D-DN': 'D vs DN (Dell perm vs no-perm)', 'E-EN': 'E vs EN (Dell perm vs no-perm)',
       'B4-A4': 'HP4 control: B4 vs A4', 'E4-A4': 'HP4 control: E4 vs A4', 'A-A4': 'HP6 vs HP4 (standalone)'}
fig, ax = plt.subplots(figsize=(8.5, 5.6))
for i, k in enumerate(keys[::-1]):
    v = B['paired'][k]; lo, hi = v['ci95']
    ax.plot([lo, hi], [i, i], color=BLUE, lw=2, solid_capstyle='round'); ax.plot(v['delta_weighted_f1'], i, 'o', color=BLUE, ms=7, mec='white', mew=2)
ax.axvline(0, color=TXT2, lw=1); ax.set_yticks(range(len(keys))); ax.set_yticklabels([lab[k] for k in keys[::-1]])
ax.grid(axis='x', color=GRID, lw=.8); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ('top', 'right', 'left')]
ax.set_xlabel('Δ pooled weighted F1 (strict OOF, 2,104 rows) · 95% paired source-family bootstrap')
ax.set_title('Predefined ensemble comparisons', loc='left', fontsize=12, color=TXT)
fig.tight_layout(); fig.savefig(W / 'figures/ensemble_paired_deltas.png', dpi=150)

R = json.loads((W / 'robustness_results/robustness.json').read_text())['complete_oof']
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
names = [n for n in ['A', 'B', 'C', 'D', 'E', 'F', 'A4', 'B4', 'E4', 'DN', 'EN'] if 'summary' in R.get(n, {})]
for ax, key, xl in [(axs[0], 'mixture_A', 'mixture_A weighted F1'), (axs[1], 'perm_mean', 'mean over 5 RGB permutations')]:
    for n in names:
        s = R[n]['summary']; ax.plot(s[key], s['clean_c4'], 'o', color=BLUE if not n.endswith('4') else '#9c9c9c', ms=8, mec='white', mew=2)
        ax.annotate(n, (s[key], s['clean_c4']), xytext=(5, 3), textcoords='offset points', fontsize=9, color=TXT)
    ax.set_xlabel(xl); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
axs[0].set_ylabel('clean weighted F1 (C4 identity views)')
fig.suptitle('Clean vs corrupted performance (complete strict OOF; grey = HP4-based controls)', x=0.01, ha='left', fontsize=12, color=TXT)
fig.tight_layout(); fig.savefig(W / 'figures/robustness_tradeoff.png', dpi=150)
print('figures written')

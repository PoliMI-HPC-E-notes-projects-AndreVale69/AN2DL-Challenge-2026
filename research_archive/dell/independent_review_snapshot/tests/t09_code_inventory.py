"""T09 - static inventory of the untracked Dell research code (read-only, no imports executed).

Per file: lines, characters, longest line, lines > 120 chars, statements per line proxy (';' count),
comment lines, module docstring, local imports (dependency graph), defined functions, and feature
flags (training loop, checkpoint save/load, image loading, argparse CLI, metrics, bootstrap, D4 view).
Pairwise similarity (difflib ratio on normalised source) flags near-duplicate implementations.
Usage: python t09_code_inventory.py <worktree-root> <artifacts-dir>
"""
import ast, sys, json, re, difflib, itertools
from pathlib import Path
import pandas as pd
R, A = Path(sys.argv[1]), Path(sys.argv[2]); S = R/'src'
files = sorted(p for p in S.glob('*.py') if p.name.startswith(('dell_', 'final_', 'submission_')))
local = {p.stem for p in S.glob('*.py')}
rows, srcs = [], {}
for p in files:
    s = p.read_text(); srcs[p.name] = s; L = s.splitlines(); t = ast.parse(s)
    imps = set()
    for n in ast.walk(t):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.split('.')[0] in local: imps.add(n.module)
        if isinstance(n, ast.Import): imps |= {a.name for a in n.names if a.name in local}
    fns = [n.name for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    rows.append(dict(file=p.name, lines=len(L), chars=len(s), max_line=max(map(len, L)), lines_gt_120=sum(len(l) > 120 for l in L),
                     semicolons=s.count(';'), comment_lines=sum(l.strip().startswith('#') for l in L),
                     docstring=(ast.get_docstring(t) or '').split('\n')[0][:110], imports_local=' '.join(sorted(imps)), defs=' '.join(fns),
                     trains=('.backward(' in s), saves_ckpt=('torch.save' in s), loads_ckpt=('torch.load' in s), reads_images=('Image.open' in s),
                     cli=('argparse' in s), f1=('f1_score' in s), bootstrap=('bootstrap' in s.lower() or 'nboot' in s), d4_view=('rot90' in s),
                     sha_guard=('sha(' in s or 'sha256' in s), writes_notebook=('nbformat' in s or '.ipynb' in s)))
inv = pd.DataFrame(rows); inv.to_csv(A/'t09_code_inventory.csv', index=False)
def norm(s): return re.sub(r'\s+', ' ', re.sub(r'#.*', '', s))
sims = []
for a, b in itertools.combinations(srcs, 2):
    r = difflib.SequenceMatcher(None, norm(srcs[a]), norm(srcs[b]), autojunk=False).quick_ratio()
    if r > .6: sims.append(dict(a=a, b=b, quick_ratio=round(r, 3), ratio=round(difflib.SequenceMatcher(None, norm(srcs[a]), norm(srcs[b]), autojunk=False).ratio(), 3)))
sim = pd.DataFrame(sims).sort_values('ratio', ascending=False); sim = sim[sim.ratio > .5]; sim.to_csv(A/'t09_similar_pairs.csv', index=False)
# repeated helper definitions across files
defs = {}
for r in rows:
    for d in r['defs'].split():
        defs.setdefault(d, []).append(r['file'])
dup_defs = {k: v for k, v in defs.items() if len(v) > 2}
importers = {}
for r in rows:
    for m in r['imports_local'].split(): importers.setdefault(m, []).append(r['file'])
summary = dict(n_files=len(rows), total_lines=int(inv.lines.sum()), total_chars=int(inv.chars.sum()), lines_gt_120=int(inv.lines_gt_120.sum()),
               max_line=int(inv.max_line.max()), comment_lines=int(inv.comment_lines.sum()), files_training=int(inv.trains.sum()), files_saving_ckpt=int(inv.saves_ckpt.sum()),
               files_reading_images=int(inv.reads_images.sum()), files_with_f1=int(inv.f1.sum()), files_with_d4=int(inv.d4_view.sum()),
               helper_names_defined_in_3plus_files=dup_defs, most_imported_modules=dict(sorted(((k, len(v)) for k, v in importers.items()), key=lambda t: -t[1])[:12]))
json.dump(summary, open(A/'t09_summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1)); print(sim.to_string(index=False))
print(inv[['file', 'lines', 'chars', 'max_line', 'lines_gt_120', 'comment_lines', 'trains', 'imports_local', 'docstring']].to_string(index=False))

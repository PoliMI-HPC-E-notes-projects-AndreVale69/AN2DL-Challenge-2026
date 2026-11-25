"""Mutation testing: apply textual mutations to the real Wave 5 source in memory (never on disk) and
record which acceptance checks detect each mutant. Writes WAVE5_MUTATION_RESULTS.json next to this file."""
import sys, json, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch; torch.set_num_threads(2)
import harness as H, checks as C
M = {
 'M1_kl_reversed': [("F.kl_div(deterministic_logits(h,zg).float().log_softmax(1),teacher,reduction='none')", "F.kl_div(teacher.log(),deterministic_logits(h,zg).float().softmax(1),reduction='none')")],
 'M2_embedding_not_detached': [("1-F.cosine_similarity(zc.detach().float(),zg.float(),dim=1)", "1-F.cosine_similarity(zc.float(),zg.float(),dim=1)")],
 'M3_teacher_with_grad': [("with torch.no_grad():teacher=deterministic_logits(h,zc.detach()).float().softmax(1)", "teacher=deterministic_logits(h,zc.detach()).float().softmax(1)")],
 'M4_grey_row_off_by_one': [("else tensors(g,np.array(jj))", "else tensors(g,np.array(jj)+1)")],
 'M5_lambda_ignored': [("loss=ce+lam*norm", "loss=ce+norm")],
 'M6_no_pair_normalisation': [("norm=raw.sum()/max(len(pair_by_group)/steps,1e-8)", "norm=raw.sum()")],
 'M7_no_copy_cycling': [("chosen={k:int(v[(seed+cycle)%len(v)]) for k,v in pair_by_group.items()}", "chosen={k:int(v[0]) for k,v in pair_by_group.items()}")],
 'M8_student_with_dropout': [("F.kl_div(deterministic_logits(h,zg).float().log_softmax(1)", "F.kl_div(logits(h,zg).float().log_softmax(1)")],
 'M9_macro_without_ten_labels': [("macro_f1=float(f1_score(y,q,labels=np.arange(10),average='macro',zero_division=0))", "macro_f1=float(f1_score(y,q,average='macro',zero_division=0))")],
}
NAMES = [n for n in dir(C) if n.startswith('check_')]
out = {}
for name, muts in M.items():
    mod = H.load(muts); C._run.cache_clear(); failed = {}
    for n in NAMES:
        try: getattr(C, n)(mod)
        except Exception as e: failed[n] = f'{type(e).__name__}: {str(e)[:120]}'
    out[name] = dict(detected=bool(failed), failing_checks=failed); print(name, 'DETECTED' if failed else 'SURVIVED', list(failed)[:4], flush=True)
json.dump(out, open(Path(__file__).parent/'WAVE5_MUTATION_RESULTS.json', 'w'), indent=1)

"""Wave 5 acceptance tests against the REAL dell_wave5_train source (CPU only, stdlib unittest).
Kept in a separate directory so the original 26-test equivalence suite and its golden fixtures stay unchanged.
Run from the main repository root:
  OMP_NUM_THREADS=2 nice -n 19 uv run --locked --no-sync python -m unittest discover -s tmp/claude-independent-review/equivalence_wave5 -p 'test_*.py' -v
"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch; torch.set_num_threads(2)
import harness as H, checks as C
MOD = H.load()
def make(name):
    def t(self): getattr(C, name)(MOD)
    t.__name__ = 'test_' + name[len('check_'):]; return t
NAMES = [n for n in dir(C) if n.startswith('check_')]
Wave5 = type('Wave5', (unittest.TestCase,), {('test_' + n[len('check_'):]): make(n) for n in NAMES})
if __name__ == '__main__': unittest.main(verbosity=2)

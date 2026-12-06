# Consolidation verification — 25 November 2026

| Suite | Location | Tests | Result | Runtime |
|---|---|---:|---|---:|
| Original numerical equivalence | Original review | 26 | pass | 32.403 s |
| Original Wave 5 acceptance | Original review | 14 | pass | 53.753 s |
| Relocated numerical equivalence | Consolidation source + original private artifact layout | 26 | pass | 27.146 s |
| Relocated Wave 5 acceptance | Consolidation source + tiny synthetic harness | 14 | pass | 54.890 s |
| Relocated Wave 6 KD objective/leakage | Consolidation source | 5 | pass | 0.118 s |

Original and relocated suites are separate runs, not 85 distinct tests. No failures, fixture regeneration or model training. CPU operators used with existing XPU-compatible environment; full clean CPU install not qualified. All test code remains byte-identical, with only invocation paths set by environment. Golden fixtures exact and off Git. The original review's mutation checks (4 original, 9 Wave5) are archived historical evidence, not rerun in this snapshot. Full logs retained locally in ignored tmp/consolidation. The Wave6 KD results notebook has seven executed code cells, no error outputs.

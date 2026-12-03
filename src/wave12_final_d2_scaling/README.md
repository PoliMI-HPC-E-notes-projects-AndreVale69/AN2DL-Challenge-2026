# Wave 12 final D2 scaling (Dell, 2026-11-30 / 12-03)

Code-only copies of the git-ignored run directories under outputs/runs/dell/wave11_foundation_optimization_20261128/
(final_s_next7_20261130, final_cnb_20261130, final_cnl_20261130, rgb_policy_20261201, final_lp_20261201, final_lpl_20261201):
S-next-7..12 final fits on the approved 2,979-image population, selective-RGB test inference, combiners and the selective-RGB threshold audit.

- final_s_next7, final_cnb, final_cnl: DINOv3 ConvNeXt T/B/L final fits and the S-next-7/8/9 combiners.
- final_lp (s10lp.py, s10combine.py, queue5.sh): log-polar ConvNeXt-Tiny finals s42-44 = the LP member of the final 10c blend
  (.35 HP6 + .65 (LP s42-44 + B s42-43 + L s42-44)/3, public 0.8688).
- final_lpl (s10lpl.py, s11combine.py, queue6.sh): log-polar ConvNeXt-L finals s42-44 for S-next-11/11b/11c/12 (public .8652-.8685; not adopted).
- queue4.sh: the cnb/cnl seed queue stopped by hand (STOP4) to free the XPU for the LP finals.
- hp6_xpu_seeds/dell_hp6_seed.py: HP6 recipe ported to Intel XPU (FP32, SDPA math backend, thermal governor with the 90 C hard limit),
  strict OOF seeds 45/46 plus per-fold test predictions; stopped by the governor after fold 1 (see the research log).

Outputs, probabilities, checkpoints and submissions stay local. Results: src/RESEARCH_LOG_DELL.md and the HP log (src/RESEARCH_LOG_HP.md on the HP branch).

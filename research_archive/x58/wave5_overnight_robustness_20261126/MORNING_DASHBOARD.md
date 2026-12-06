# Wave 5 morning dashboard

Generated 2026-11-26T23:26:17.475538+00:00 · final
Controller phase: report_final · elapsed 2.10h
GPU: {'utc': '2026-11-26T23:26:14.083901+00:00', 'gpu_util': 0, 'gpu_mib': 0, 'gpu_total_mib': 4096, 'gpu_temp': 42, 'free_gib': 308.3147392272949, 'load': [0.4638671875, 1.205078125, 1.2900390625], 'host_mem_available_kib': 9775360}

## Completed runs
- mild_seed43_fold4: clean F1 0.72980, macro 0.69671, 33.0 min, final loss 0.96232
- perm_seed43_fold4: clean F1 0.72217, macro 0.67877, 30.4 min, final loss 0.92672
- permblur_seed43_fold4: clean F1 0.70651, macro 0.66626, 34.0 min, final loss 1.03098
New completed fits: 3; total completed fit wall time 1.62h (includes validation/CPU preprocessing; not GPU kernel occupancy).
Registry completed/failed/skipped: {'complete': 20, 'failed': 0, 'skipped': 0}

## Primary results and confirmation
### baseline_oof — 2104 rows, folds [1, 2, 3, 4]
| Policy | Clean | Macro | Perm mean | Strong blur | Mixture | ECE |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.73175 | 0.70728 | 0.57116 | 0.42004 | 0.58095 | 0.05625 |
### mild_screen — 525 rows, folds [4]
| Policy | Clean | Macro | Perm mean | Strong blur | Mixture | ECE |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.73904 | 0.71240 | 0.60261 | 0.35239 | 0.57854 | 0.06095 |
| perm | 0.72217 | 0.67877 | 0.72478 | 0.45703 | 0.65919 | 0.08120 |
| permblur | 0.70651 | 0.66626 | 0.70560 | 0.70451 | 0.67826 | 0.08468 |
| mild | 0.72980 | 0.69671 | 0.72043 | 0.71052 | 0.70489 | 0.09221 |
- perm_minus_baseline: mix delta +0.08065, paired CI [0.043033278806715515, 0.12186267429707766].
- permblur_minus_baseline: mix delta +0.09972, paired CI [0.05704864267094432, 0.14208030831517268].
- mild_minus_baseline: mix delta +0.12635, paired CI [0.08085859832737456, 0.1715339128965848].
### screening — 525 rows, folds [4]
| Policy | Clean | Macro | Perm mean | Strong blur | Mixture | ECE |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.73904 | 0.71240 | 0.60261 | 0.35239 | 0.57854 | 0.06095 |
| perm | 0.72217 | 0.67877 | 0.72478 | 0.45703 | 0.65919 | 0.08120 |
| permblur | 0.70651 | 0.66626 | 0.70560 | 0.70451 | 0.67826 | 0.08468 |
- perm_minus_baseline: mix delta +0.08065, paired CI [0.043033278806715515, 0.12186267429707766].
- permblur_minus_baseline: mix delta +0.09972, paired CI [0.05704864267094432, 0.14208030831517268].

## Decisions and compatible ensembles
- mild_gate.json: {'selected': None, 'mild_trigger': True}
- screen_gate.json: {'selected': None, 'mild_trigger': True}
- baseline_oof/hp4_control: hp=0.78959, baseline=0.73175, hp_baseline=0.79879
- baseline_oof/six_block: {'status': 'missing', 'available_folds': [1, 4]}
- mild_screen/hp4_control: hp=0.79210, baseline=0.73904, hp_baseline=0.80967, perm=0.72217, hp_perm=0.80288, permblur=0.70651, hp_permblur=0.80087, mild=0.72980, hp_mild=0.80174
- mild_screen/six_block: hp=0.83388, baseline=0.73904, hp_baseline=0.84264, perm=0.72217, hp_perm=0.83434, permblur=0.70651, hp_permblur=0.83615, mild=0.72980, hp_mild=0.83635
- screening/hp4_control: hp=0.79210, baseline=0.73904, hp_baseline=0.80967, perm=0.72217, hp_perm=0.80288, permblur=0.70651, hp_permblur=0.80087
- screening/six_block: hp=0.83388, baseline=0.73904, hp_baseline=0.84264, perm=0.72217, hp_perm=0.83434, permblur=0.70651, hp_permblur=0.83615

## Delivery and recommendations
All complete artifacts are staged for private SHA-256-verified Dell delivery; receipt files distinguish delivered from pending. No competition fit or inference authorized. A complete passing confirmation gate is required for recommending a new final-fit recipe. See REPORT.md for detailed class support, calibration, uncertainty, negative results, and dependencies.

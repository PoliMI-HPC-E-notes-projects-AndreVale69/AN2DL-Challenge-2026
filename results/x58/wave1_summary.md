# X58 wave 1 — development only

No fold 0, no test predictions; TTA scores reported only after complete training.

| Experiment | Parameters | Inner weighted F1 (TTA) | Inner macro F1 (TTA) | Training s | Peak MiB | Status |
|---|---:|---:|---:|---:|---:|---|
| X58-001_smallcnn128_seed42 | 584170 | 0.7202 | 0.6799 | 575.8 | 1223 | complete |
| X58-002_smallcnn192_seed42 | 584170 | 0.6610 | 0.5954 | 1250.0 | 2719 | complete |
| X58-003_smallcnn256_seed42 | 584170 | 0.5977 | 0.5268 | 2232.7 | 2420 | complete |
| X58-004_widecnn128_seed42 | 911650 | 0.7138 | 0.6795 | 1223.9 | 2496 | complete |
| X58-005_residual128_seed42 | 594954 | 0.7062 | 0.6708 | 671.0 | 1431 | complete |
| X58-010_shared_c4_128_seed42 | 584170 | 0.7350 | 0.7065 | 2031.3 | 1227 | complete |
| X58-011_c4_matched_cnn128_seed42 | 423918 | 0.7231 | 0.6807 | 600.4 | 1580 | complete |
| X58-012_group_c4_128_seed42 | 420318 | 0.7009 | 0.6470 | 1165.9 | 994 | complete |

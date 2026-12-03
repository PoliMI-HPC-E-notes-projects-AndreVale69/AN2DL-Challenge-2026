# Class-0 morphology recovery

Confidently wrong strict validation images and feature maps, train-only frozen stage probes, 0/6/7 confusion and prediction disagreement with HP6 and DINOv3. No relabelling or robust-loss sweeps.

| Model | Class0 F1 | Recall | Class6 F1 | Class7 F1 |
|---|---:|---:|---:|---:|
| A | 0.27723 | 0.21053 | 0.69118 | 0.62222 |
| D | 0.24731 | 0.17293 | 0.69927 | 0.65899 |
| HP6 | 0.42798 | 0.39098 | 0.74473 | 0.69497 |
| D2 | 0.43478 | 0.37594 | 0.75472 | 0.68308 |
| corrected | 0.42795 | 0.36842 | 0.75472 | 0.68203 |
Frozen feature probes completed: 32. Full per-stage before/after-pooling AUC/AP, confusion and class trajectories in metrics/class0_diagnostics.json. Gallery heatmaps are mean activations, not causal saliency.

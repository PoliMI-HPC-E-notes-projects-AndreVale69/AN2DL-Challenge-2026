# Family-view and label-efficiency study

Frozen ResGC4/N2 anchor, strict development only. All comparisons use equal image presentations and optimizer updates within a fold; reduced-label CE repeats the labeled family subset, while SSL phase 1 accesses all eligible train-side families without class targets. This isolates label efficiency, not reduced image access. No claim of extra independent galaxies.

## Membership audit
- Clean anchors: 2097; verified gray derivatives: 667 in 477 families.
- Overlay derivatives: 8 in 8 families; exploratory only.
- Frozen common-error cohort: 216 strict held-out rows.

## 100% label fraction

| Arm | Standalone F1 | Macro F1 | HP6 blend | HP6+D2 | Class 0 F1 | Common-error rescues vs D |
|---|---:|---:|---:|---:|---:|---:|
| clean_42 | 0.755741 | 0.729276 | 0.823779 | 0.832115 | 0.2346 | 18/216 |
| clean_44 | 0.753604 | 0.726322 | 0.823224 | 0.829539 | 0.2209 | 24/216 |
| clean_mean | 0.765321 | 0.736330 | 0.825701 | 0.831083 | 0.2222 | 19/216 |
| synthetic_42 | 0.762525 | 0.738969 | 0.826811 | 0.829967 | 0.1946 | 25/216 |
| synthetic_44 | 0.766427 | 0.740380 | 0.823945 | 0.829569 | 0.2081 | 25/216 |
| synthetic_mean | 0.774070 | 0.749027 | 0.823458 | 0.829499 | 0.2147 | 21/216 |
| real_42 | 0.757815 | 0.730227 | 0.828476 | 0.832242 | 0.1609 | 20/216 |
| real_44 | 0.764635 | 0.738051 | 0.828539 | 0.829671 | 0.1235 | 26/216 |
| real_mean | 0.771604 | 0.745312 | 0.829208 | 0.829371 | 0.1212 | 26/216 |
| ssl_real_42 | 0.703475 | 0.664323 | 0.825271 | 0.829947 | 0.0526 | 20/216 |
| ssl_real_44 | 0.724117 | 0.685819 | 0.828065 | 0.830147 | 0.1060 | 25/216 |
| ssl_real_mean | 0.722906 | 0.679446 | 0.825336 | 0.829513 | 0.0544 | 24/216 |

Matched gates:
- clean_42__vs__synthetic_42: practical gain=True, all guards=True, screen=True.
- clean_42__vs__real_42: practical gain=True, all guards=False, screen=False.
- clean_42__vs__ssl_real_42: practical gain=False, all guards=False, screen=False.
- clean_44__vs__synthetic_44: practical gain=True, all guards=True, screen=True.
- clean_44__vs__real_44: practical gain=True, all guards=False, screen=False.
- clean_44__vs__ssl_real_44: practical gain=True, all guards=False, screen=False.
- clean_mean__vs__synthetic_mean: practical gain=True, all guards=True, screen=True.
- clean_mean__vs__real_mean: practical gain=True, all guards=False, screen=False.
- clean_mean__vs__ssl_real_mean: practical gain=False, all guards=False, screen=False.

## Controller state

{
  "phase": "analysis",
  "start_utc": "2026-11-28T20:12:38.463666+00:00",
  "active": {
    "fraction": 1.0,
    "seed": 44
  },
  "completed_runs": [
    "clean_p100_seed42_fold1",
    "clean_p100_seed42_fold2",
    "clean_p100_seed42_fold3",
    "clean_p100_seed42_fold4",
    "synthetic_p100_seed42_fold1",
    "synthetic_p100_seed42_fold2",
    "synthetic_p100_seed42_fold3",
    "synthetic_p100_seed42_fold4",
    "real_p100_seed42_fold1",
    "real_p100_seed42_fold2",
    "real_p100_seed42_fold3",
    "real_p100_seed42_fold4",
    "ssl_real_p100_seed42_fold1",
    "ssl_real_p100_seed42_fold2",
    "ssl_real_p100_seed42_fold3",
    "ssl_real_p100_seed42_fold4",
    "clean_p100_seed44_fold1",
    "clean_p100_seed44_fold2",
    "clean_p100_seed44_fold3",
    "clean_p100_seed44_fold4",
    "synthetic_p100_seed44_fold1",
    "synthetic_p100_seed44_fold2",
    "synthetic_p100_seed44_fold3",
    "synthetic_p100_seed44_fold4",
    "real_p100_seed44_fold1",
    "real_p100_seed44_fold2",
    "real_p100_seed44_fold3",
    "real_p100_seed44_fold4",
    "ssl_real_p100_seed44_fold1",
    "ssl_real_p100_seed44_fold2",
    "ssl_real_p100_seed44_fold3",
    "ssl_real_p100_seed44_fold4"
  ],
  "errors": [],
  "no_deadline": true,
  "updated_utc": "2026-12-03T08:18:39.873428+00:00"
}

No independent final-fit authorization; overlays cannot be promoted from this underpowered arm. The original Wave10 architecture gates remain binding for any later deployment proposal.

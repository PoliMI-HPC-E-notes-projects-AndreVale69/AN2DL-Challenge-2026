# Dell Wave 11 foundation optimization

Controller state **queue_processed**.

Strict development uses 2,104 images in 2,097 safety groups. Screens use folds 1 and 4. Candidate confirmation uses folds 2 and 3. Stage 2 and later compute use the shared Dell XPU lock.

## Phase status

- **phase1_F** complete. 
- **final_F_recipe** authorization_required. The exact D2 checkpoint was restored on CPU
- **phase2** queue_processed. 
- **phase3** queue_processed. 
- **phase4** queue_processed. 
- **phase5** queue_processed. 
- **phase6** queue_processed. X58 residual-C4 evidence is assessed separately in phase 8
- **phase7** complete. reused the verified F view bank to compare all eight policies
- **phase8** complete. 
- **phase9** complete. sequential controller processed all scheduled gates

## Candidate decisions

- **D2_adapters** screen_rejected.  fold 1/4 gates missed
- **D2_depth_average** conditional_blocked.  requires independently promoted depth and averaging parents
- **D2_ema** screen_rejected.  fold 1/4 gates missed
- **D2_full** promoted. robustness
- **D2_full_discriminative** screen_rejected.  fold 1/4 gates missed
- **D2_full_llrd** not_confirmed.
- **D2_last3** promoted. robustness
- **D2_lora** not_confirmed.
- **D2_progressive** not_confirmed.
- **D2_swa** screen_rejected.  fold 1/4 gates missed
- **B2_substantial** conditional_blocked.  B2 has a historical hardware qualification and a tiny probe; no two-level corrective intervention was demonstrated
- **D4_CNN** conditional_blocked.  tiny-set comparisons did not establish a reproducible correctable D4 cause
- **D4_groupnorm** conditional_blocked.  tiny-set comparisons did not establish a reproducible correctable D4 cause
- **Haar_CNN** conditional_blocked.  tiny-set comparisons did not establish a reproducible correctable Haar cause
- **Haar_noise** conditional_blocked.  tiny-set comparisons did not establish a reproducible correctable Haar cause
- **MS_adapt_123** screen_rejected.  fold 1/4 gates missed
- **MS_adapt_23** screen_rejected.  fold 1/4 gates missed
- **MS_adapt_attention** not_confirmed.
- **MS_adapt_gated** not_confirmed.
- **MS_adapt_pyramid** screen_rejected.  fold 1/4 gates missed
- **MS_adapt_weighted** screen_rejected.  fold 1/4 gates missed
- **MS_frozen_123** promoted. standalone, robustness
- **MS_frozen_23** promoted. standalone, robustness
- **MS_frozen_attention** promoted. standalone, robustness
- **MS_frozen_gated** screen_rejected.  fold 1/4 gates missed
- **MS_frozen_pyramid** promoted. standalone, robustness
- **MS_frozen_stage3** control_complete.
- **MS_frozen_weighted** screen_rejected.  fold 1/4 gates missed
- **V2_full** conditional_blocked.  clean V2 last-stage control has no qualifying fold 1/4 evidence
- **V2_full_llrd** conditional_blocked.  clean V2 last-stage control has no qualifying fold 1/4 evidence
- **V2_last1_control** screen_rejected.  fold 1/4 gates missed
- **V2_last2** conditional_blocked.  clean V2 last-stage control has no qualifying fold 1/4 evidence
- **V2_last3** conditional_blocked.  clean V2 last-stage control has no qualifying fold 1/4 evidence
- **V2_progressive** conditional_blocked.  clean V2 last-stage control has no qualifying fold 1/4 evidence
- **polar_linear_separate** screen_rejected.  fold 1/4 gates missed
- **polar_linear_shared** screen_rejected.  fold 1/4 gates missed
- **polar_log_gated** not_confirmed.
- **polar_log_multiradius** screen_rejected.  fold 1/4 gates missed
- **polar_log_no_wrap_control** screen_rejected.  fold 1/4 gates missed
- **polar_log_separate** screen_rejected.  fold 1/4 gates missed
- **polar_log_shared** not_confirmed.

Final F fit and test inference require separately authorized exact recipe hashes.

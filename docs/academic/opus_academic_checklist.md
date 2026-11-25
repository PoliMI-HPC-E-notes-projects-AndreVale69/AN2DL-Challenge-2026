# Academic and competition checklist (updated 2026-11-25, evening)

Evidence and exact sources: `ACADEMIC_REQUIREMENTS_VERIFICATION.md`.
- **KP** = Kaggle competition pages incl. Foundational Rules (via CLI)
- **KS** = Kaggle submission counters
- **OT** = official Overleaf template
- **LB** = Logbook
- **SL** = intro slides

## Confirmed

| # | Requirement | Source |
|---|---|---|
| 1 | Competition 25 Nov 00:00 → **8 Dec 23:59 CET** | KP |
| 2 | Report PDF + notebook ZIP email deadline **8 Dec 23:59** (separate obligation, same date) | KP |
| 3 | **20 submissions per day** (2 used + 18 remaining on 25/11) | KS |
| 4 | **Every student ≥ 1 submission** from their own single Kaggle account, otherwise 0 | KP Rules 1, Foundational §5a |
| 5 | Metric: weighted F1; public LB on one subset, final ranking on a separate private subset | KP |
| 6 | CSV `id,label`, every test id, integer 0–9 | KP |
| 7 | No external data; general-purpose pretrained models only (ours comply); OSI-licensed open-source code | KP |
| 8 | No hand labelling or human prediction of validation/test records | KP Foundational |
| 9 | No code sharing between teams; identical submissions penalised | KP |
| 10 | Report: mandatory Overleaf template, unchanged; main body ≤ 3 pages excluding references **and appendix** (compile error otherwise) | KP, OT |
| 11 | Report structure: Dataset (≤ 5 lines), optional Pre-processing, Experiments Log in chronological order with fixed `Variant / Offline / Public LB` tables; no explanations of standard methods | OT |
| 12 | **Mandatory appendix: Team Contributions** (one line per member) | OT |
| 13 | **Mandatory appendix: Use of AI and External Tools**: every AI model or tool with exact name and version and its use | OT |
| 14 | ZIP: fully executed, well-commented, reproducible notebooks with model creation and training code and visible local results | KP |
| 15 | Email: one member, exact subject and body format, no extra text | KP |
| 16 | Grade 0–6 (+0.5) × individual oral factor α ∈ [0,1]; every member must master the whole project | KP, SL |
| 17 | AI use permitted as a learning, asking and checking aid; members must explain every line | SL, LB |

## Unresolved

| # | Item | Action |
|---|---|---|
| U1 | Number of selectable final submissions and default behaviour | Kaggle web UI → Submissions tab |
| U2 | Each member's own submission | Each member checks "My Submissions" |
| U3 | Oral-exam dates and booking (slides say 17–22/12; slides' challenge dates are outdated) | WeBeep or teaching assistants |
| U4 | Public-subset size | Not documented; do not infer |
| U5 | Grey-test label convention | Ask on the Discussion tab |
| U6 | Uploaded Dell file byte-identical to the local SHA | Optional `submission-download`, needs team approval |

## Deliverable readiness

- [x] Submission pipeline with ID, order, format and argmax checks (verified on the real Dell v1 artifact).
- [x] Pretrained-model eligibility and data policy documented with hashes.
- [ ] AI-use appendix: compile the exact tools and versions used by every member and agent (e.g. Claude Opus 5.5 via Claude Code, ChatGPT/Codex as recorded in `RESEARCH_LOG_DELL.md`, Junie if used), with their uses.
- [ ] Team-contributions appendix.
- [ ] Training notebooks for each reported model, executed with outputs.
- [ ] Readable, commented code (consolidation plan).
- [ ] Report written in the template (`ACADEMIC_REPORT_OUTLINE.md`).
- [ ] Oral preparation (`ORAL_EXAM_STUDY_GUIDE.md`).

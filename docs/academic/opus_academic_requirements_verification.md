# Academic and competition requirements — verification record

Verified on 2026-11-25 (evening CET). All sources were accessed read-only with the team's own authorised access. Nothing was submitted, edited or uploaded. Wording is paraphrased; short quotations are marked.

## Sources

| ID | Source | Access path | Evidence kept locally |
|---|---|---|---|
| KP | Kaggle competition pages (Description, How To Participate, Evaluation, Rules, Miscellaneous, Data, **Foundational Rules**) | project Kaggle CLI launcher: `kaggle-cli competitions pages an2dl2627 list an2dl2627 --content` (existing credentials, read-only) | `academic_sources/kaggle_pages_20261125.json` (8 pages) |
| KS | Kaggle submission counters and team submission list | `kaggle-cli competitions submission-limits an2dl2627`, `kaggle-cli competitions submissions an2dl2627` | quoted below |
| KD | Kaggle Discussion forum | `kaggle-cli competitions topics list an2dl2627` | "No topics found" at time of check |
| OT | Official Overleaf template "AN2DL Report Template 2026-2027" (`main.tex`, `an2dl.sty` dated 2026/11/18) | built-in browser, view-only via the share link on the Evaluation page | content summarised below |
| LB | Instructor Logbook (Google Doc) | Google Drive connector, read-only | latest entry: "ADVICE 25/11 – AI Assistants" (no newer entry) |
| SL | Course intro slides `00 - AN2DL Intro.pdf`, pp. 16–18 | private course reference | — |

Not accessible: **WeBeep** (university login required, not used). The browser could not open the Kaggle web pages without a signed-in session (HTTP 404 for a private competition), so the CLI was used instead.

## Verified requirements

| Topic | Finding | Source | Status |
|---|---|---|---|
| Competition window | 25 Nov 00:00 → **8 Dec 23:59, Italian time (CET)** | KP Description | **verified** |
| Report + notebook email deadline | "The deadline for sending the email is **December 8 (23:59)**". The report and ZIP go in the same email. | KP Evaluation | **verified** (same date as the competition, stated separately) |
| Daily submission limit | **20 per day**: counter shows 2 used today + 18 remaining (lifetime 3). The foundational rules defer the number to the competition website. | KS, KP Foundational §5a | **verified** (from counters) |
| Final-submission selection | Not stated in any competition page or foundational rule. Foundational §7: winners are determined by the **private** leaderboard only. | KP | **UNRESOLVED**: check the Submissions tab in the Kaggle web UI |
| Individual participation | Every student must make at least one submission during the competition; students with no leaderboard entry get 0 for the challenge. One Kaggle account per person; submissions only from one's own account. | KP Rules 1, Foundational §5a | **verified rule**. Per-member compliance **UNRESOLVED**: the CLI shows 3 team submissions but not the submitting member |
| Teams | 4 members (except agreed cases); team must be created in the Team tab; the template accepts 3–5 members | KP How To Participate, OT `an2dl.sty` | verified |
| External data | All external data sources strictly prohibited | KP Rules 2 | verified |
| Pretrained models | General-purpose pretrained models permitted; models designed specifically for space imagery are not | KP Rules 3 | verified. EfficientNetV2-S (ImageNet-1k), DINOv2 ViT-B/14 and ConvNeXt-T comply; X58 uses none |
| Manual labelling | Foundational §: submissions may not use information from **hand labelling or human prediction of the validation dataset or test data records** | KP Foundational | **verified**. The team's manual overlay review covered development *training* images only. Do not inspect or label test images; do not hand-relabel the 3 conflicting clean duplicates (training data; not explicitly forbidden, but avoid) |
| Code sharing | Code sharing between teams forbidden; identical submissions across teams penalised (40/40, 60/0, 0/0) | KP Rules 4 | verified |
| Open-source licences | If open-source code is used in the model, it must be under an OSI-approved licence that does not limit commercial use | KP Foundational §6c | verified. timm and DINOv2 are Apache-2.0; ConvNeXt original weights MIT (screening only) |
| Leaderboard | Public LB = one test subset; final results on a separate subset at the end | KP Evaluation | verified |
| Grade | Leaderboard + report = 0–6 per team, + 0.5 for exceptional work; oral exam graded individually | KP Evaluation | verified |
| Oral multiplier | Challenge points multiplied by α ∈ [0,1] from the oral discussion; any number of members may be interviewed; non-interviewed α = 1, no-show α = 0 | SL pp. 16–17 | verified (slides) |
| Report format | PDF; **mandatory Overleaf template; no changes**; main body ≤ 3 pages **excluding references and appendix**; template change or extra page penalised. `an2dl.sty` raises a compile error if the main body ends after page 3. | KP Evaluation, OT | **verified** |
| Report structure (template) | §1 Dataset Description: ≤ 5 lines. §2 Pre-processing: optional, shared steps only. §3 Experiments Log: setup table, then one subsection per experiment (E01, E02, …) in **chronological order**, each with a fixed `results` table **Variant / Offline / Public LB** ("--" if not computed). Template rules: include only experiments that shaped the final solution (motivated failures welcome); do not explain standard methods, describe what changed and why; remove `\showrules` and every gray `\guide{}` | OT | **verified** |
| **AI-use disclosure** | **Mandatory appendix "Use of AI and External Tools"**: list every AI model or tool with **exact name and version** and what it was used for (or "None") | OT `main.tex` | **verified (new)** |
| Team contributions | **Mandatory appendix "Team Contributions"**: one line per member | OT | **verified (new)** |
| Notebooks (ZIP) | Notebook(s) that precisely demonstrate the reported models, including model creation **and training** code and local results in visible outputs; fully executed; well-commented; reproducible | KP Evaluation | verified |
| Email format | One member emails `airlab.official.polimi@gmail.com`; subject `AN2DL2627 - Challenge`; exact body template; no additional text; non-conforming emails are not considered | KP Evaluation | verified |
| AI-assisted development | Not prohibited. Slides: using an LLM to solve the challenge voids its purpose; all members must master the whole project. Logbook 25/11: use AI "to learn, to ask, to check"; be able to explain why every line exists | SL p.17, LB | verified |
| Logbook | No entry after 25/11; no technical clarification yet | LB | verified at time of check |
| Discussion forum | No topics posted | KD | verified at time of check |

## The date discrepancy

| Source | Dates |
|---|---|
| Kaggle Description and Evaluation (current, competition-specific) | competition 25 Nov → **8 Dec 23:59 CET**; report/ZIP email **8 Dec 23:59** |
| Course intro slides p.18 (earlier in the semester) | "Homework challenge from 03/12 @23:59 to 16/12 @23:59"; oral interviews 17/12, 18/12, 21/12, 22/12 |

**Resolution:**
- For the competition and the report/notebook email, the Kaggle pages are the operative, competition-specific source: the competition is live since 25 Nov and both deadlines are stated there explicitly. Treat **8 Dec 23:59 CET** as binding for both. This deadline applies to the leaderboard and to the email, but they are two distinct obligations.
- The **oral-exam dates remain UNRESOLVED.** The only source (slides) is internally inconsistent with the competition schedule (orals listed one day after a 16/12 deadline that no longer applies). Confirm on WeBeep or with the teaching assistants (via the Discussion tab, per the Miscellaneous page).

## Kaggle submission provenance (Dell v1)

KS lists, for the team:
- ref 58903302, `submission.csv`, 2026-11-25 18:09:42 (Kaggle time, UTC = 19:09 CET), description "Dell V1 — EfficientNetV2-S … Development OOF weighted F1: 0.718537", public **0.7074**;
- 58857907 `cnn_long_ens3_v1.csv` 0.6661;
- 58854342 `hgb_balanced_v1.csv` 0.5741.

The upload follows the pipeline's 19:05 CET completion by four minutes and carries the same filename as `validated_candidate/submission.csv`. Byte identity with SHA `c7106c90…` was **not** checked: that would require downloading the submitted file (`kaggle-cli competitions submission-download`), which needs explicit team approval.

## Still unresolved

1. Number of final submissions selectable, and Kaggle's default if none is selected: Kaggle web UI, Submissions tab.
2. Whether each of the 4 members has submitted from their own account: each member checks their own Kaggle "My Submissions"; the team list shows 3 entries without the submitter.
3. Oral-exam dates and booking: WeBeep or teaching assistants.
4. Size of the public test subset: not documented.
5. Grey/corrupted test-label convention: not documented; ask on the Discussion tab, never probe via the leaderboard.

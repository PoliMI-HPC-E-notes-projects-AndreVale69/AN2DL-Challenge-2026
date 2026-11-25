# Instructor, rule and deliverable requirements — verification

Date checked: 2026-11-25 (≈18:50 CET).

## Sources used

All were authorized and read-only. Nothing was uploaded or transferred to any external service.

| # | Source | How accessed | Status |
|---|---|---|---|
| S1 | `CHALLENGE.md` (transcribed official Kaggle Overview + Dataset description) | local file | read in full |
| S2 | Official Kaggle Rules excerpt captured by the team on 2026-11-25 (`outputs/runs/dell/independent_submission_v1/official_rules.json`, SHA-256 `002dc832…a4782`) | local file | read; **not re-fetched** (no Kaggle access used in this session) |
| S3 | Kaggle submission counter snapshot (`…/submission_limits_at_start.txt`) | local file | read |
| S4 | Instructor Logbook (Google Doc `1cT5GYReh-…`) | Google Drive connector, read-only, as AGENTS.md prescribes | read in full; latest entry "ADVICE 25/11 – AI Assistants" |
| S5 | Course introduction slides `knowledge/course-materials/theory/00 - AN2DL Intro.pdf`, PDF pp. 16–18 | course retrieval (MCP) | read |
| S6 | Repository instructions `AGENTS.md`, `CLAUDE.md`, `README.md` | local files | read |
| S7 | Team research log `src/RESEARCH_LOG.md` (records a Kaggle CLI rules check on 24/11) | local file | secondary source only |

**Not checked:** the live Kaggle Rules/Data tabs and the Discussion forum (no authenticated Kaggle session was used), and the Overleaf template (external link). Re-check these before the final submission. Logbook content is treated as instructor guidance; the playful text was not over-interpreted.

## 1. AI-assisted development

| Requirement | Source | Status / action |
|---|---|---|
| "You might use an LLM to solve the challenge, but this would simply void its purpose both in terms of learning and evaluating." All team members are expected to be proficient in the entire project and report. | S5 p.17 | **No explicit ban**, but the oral exam tests understanding. |
| Logbook 25/11: use AI "to learn, to ask, to check". If you cannot say "why every line is there", the work is not yours, "and the judgeses, they knows". | S4 | Main risk for this team: 50 dense untracked scripts written with AI help (REPOSITORY_CONSOLIDATION_PLAN §2). |
| Challenge grade (0–6) is multiplied by an oral factor α ∈ [0,1]; non-interviewed members α = 1, interviewed α ∈ [0,1], no-show α = 0. Interviewed members are chosen on the spot. | S5 pp.16–17 | Every member must be able to explain every component. |
| Do not conceal AI assistance or fabricate results; every important decision must be explainable by all members. | S6 (AGENTS.md) | Recommendation: one sentence in the report acknowledging AI assistance for review and implementation support. Not a stated official requirement; it follows the repository's own policy. |

## 2. Notebook reproducibility and documentation

| Requirement | Source |
|---|---|
| Email must attach a ZIP with "one (or more) notebook(s) that precisely demonstrate the models described in the report", including the code for creating **and training** the models, with local performance results visible in output cells. | S1 Final Report |
| Notebooks must be **fully executed, with all outputs visible**. | S1 |
| Code must be **well-commented** and **reproducible**, highlighting the roles of functions and variables and the main steps. | S1 |
| Executable from a clean kernel top-to-bottom; relative/configurable paths; no hidden state; helpers must be included or self-contained; record versions, device and seeds. | S6 (AGENTS.md) |

Current gap: the models in the candidate submissions are trained by `.py` scripts on three machines, and the executed `dell_wave*` notebooks are *audit* notebooks, not training notebooks. A compliant ZIP needs notebooks that contain or clearly invoke the training code, and show the training and validation outputs for each reported model (EfficientNet, DINOv2, Shared C4, ensemble). See REPOSITORY_CONSOLIDATION_PLAN §4–5. Including the helper package inside the ZIP satisfies "reproducible" only if the notebooks import it from the ZIP's relative path.

## 3. Report

| Requirement | Source |
|---|---|
| PDF, **max 3 pages excluding references**, **mandatory Overleaf LaTeX template**; any template change or extra page is penalised. | S1 |
| Content: team members; development process; ideas behind the final solution; all information needed to demonstrate the work. | S1 |
| Sent by **one** member to `airlab.official.polimi@gmail.com`; subject `AN2DL2627 - Challenge`; body exactly the template (group name, 4 × name/ID/email, report and ZIP filenames); "no additional text"; non-conforming emails are not considered. | S1 |
| Deadline **December 8, 23:59** (CET). | S1 |
| +0.5 points for exceptional works. | S1 |

## 4. Kaggle submissions and limits

| Item | Finding | Source / confidence |
|---|---|---|
| Format | CSV header `id,label`; every test id; integer label 0–9. The team validator enforces exact template order (stricter than required). | S1; verified by T04 |
| Metric | Weighted F1 with test-support weights. Public leaderboard = one subset of the test set; final ranking on a **separate** subset revealed at the end. | S1 |
| Daily limit | Snapshot shows "Submissions today: 1 … Remaining today: 19", which **implies 20 per day** for the account/team at that moment. | S3; inferred, not read from the Rules page |
| Lifetime count | "Lifetime submissions: 2" at the start of the independent Dell run (consistent with the two historical submissions: HGB 0.5741, CNN 0.6661). | S3, S7 |
| Final-submission selection | **Not verified.** Kaggle competitions typically let teams select a small number of final submissions; check the Rules tab and select deliberately before 8/12. | gap |
| Leaderboard use | Team policy: public scores recorded, never used for tuning. Consistent with the anti-overfitting intent of the public/private split. | S7, S1 |

## 5. Individual participation and teams

| Requirement | Source | Status |
|---|---|---|
| **Every student must make at least one submission** during the competition; students with no leaderboard entry score **0** for the challenge. | S2 rule 1 | **Action:** verify that each of the 4 members has submitted from their own account. Two lifetime submissions are recorded for one account (S3); other members are unverified. This is a plausible purpose for an "independent" Dell-only entry. |
| Teams of 4 (except agreed cases); team must be created in the Kaggle Team tab; Kaggle nickname must match the registration form. | S1 | not verifiable here |
| Challenge score same for all members; oral graded individually. | S1, S5 | — |
| Code sharing between teams is forbidden. Identical submissions (same model and weights) across teams are penalised (40/40, 60/0 or 0/0 split). | S2 rule 4 | Do not share code or weights with other teams. Do not publish the repository during the competition. |

## 6. Data and pretrained-model eligibility

| Requirement | Source | Assessment of current models |
|---|---|---|
| All external data sources prohibited; only competition data. | S2 rule 2, S1 | Compliant, as far as the code shows: training uses only `data/train` + `train.csv`. Galaxy10/DECaLS is not downloaded or matched. Duplicate and corruption analyses use training images only. |
| General-purpose pretrained models permitted; models designed for space imagery not. | S2 rule 3 | `tf_efficientnetv2_s.in1k` (ImageNet-1k, Apache-2.0), `convnext_tiny.fb_in1k` (screening only) and DINOv2 ViT-B/14 (general-purpose self-supervised natural-image model, Apache-2.0) are general-purpose. X58 uses no pretrained weights. **Eligible.** Record the exact checkpoint revisions and hashes in the report (already pinned in configs). |
| "No hand labelling of validation/test records" | S7 only (team's 24/11 reading of Kaggle foundational rules) | Not in the captured excerpt S2, so **unverified** here. Manual overlay review covered development *training* images only (fold 0 refused by the tool). Recommendation: do **not** hand-relabel the three conflicting clean duplicates (DUPLICATE_DETECTION_REVIEW §4); drop or keep them instead. Never inspect test images manually for labels. |

## 7. Dates — conflict to resolve

- Kaggle overview (S1): challenge **25 Nov 00:00 → 8 Dec 23:59 CET**; report/ZIP email deadline 8 Dec 23:59.
- Course slides (S5 p.18, from earlier in the semester): "Homework challenge from 03/12 to 16/12"; oral interviews on 17, 18, 21 and 22/12.

The Kaggle page is the current official source for the challenge window. **Follow S1** for submissions and the report. The oral dates on the slides may also have moved: confirm on WeBeep or with the instructors before booking.

## 8. Checklist before 8 December

- [ ] Each of the 4 members has ≥ 1 Kaggle submission from their own account.
- [ ] Final leaderboard submissions selected deliberately (check how many may be selected).
- [ ] Re-read the live Kaggle Rules, Discussion and Logbook within 48 h of the deadline.
- [ ] Report: Overleaf template unchanged, ≤ 3 pages plus references, all members listed, pretrained checkpoints and data policy stated, AI-assistance sentence.
- [ ] ZIP: fully executed notebooks with visible outputs for every reported model, well-commented, relative paths, helper code included.
- [ ] Email: exact subject and body template, sent by one member, report and ZIP attached, before 8/12 23:59.
- [ ] Oral: each member can explain data cleaning, duplicate-aware split, prefix/tail fine-tuning, D4/C4 invariance, DINOv2 adaptation, ensemble weighting and its selection caveats, and the bootstrap.

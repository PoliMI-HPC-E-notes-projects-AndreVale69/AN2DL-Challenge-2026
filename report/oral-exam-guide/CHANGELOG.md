# Oral exam study guide changelog

## v1.0.0 — 2026-12-14

- First major release of the oral exam study guide, consolidating the
  explanations, worked examples, figures and experimental evidence developed
  throughout the v0.2 series.
- Promote the reviewed v0.2.43 content to v1.0.0; no scientific results or
  experimental claims are changed in this release.

## v0.2.43

- Expand Section 13.6 with the original 30 November weight-selection evidence,
  the member-selection history, equal-member-weight experiment, per-network
  coefficients and the later retrospective 0.40 sweep.
- Distinguish documented experiments from unproven optimality.

## v0.2.42

- Clarify Section 13.5 member names, backbones, input views, fine-tuning
  depths, epochs, seeds and final fit counts.
- Explain the 12- and 21-network submissions, nine shared fits, 24 distinct
  fits across both, and hierarchical rather than equal per-network weights.

## v0.2.41

- Fix Diagram 58: separate the probability bars, vote labels and shared
  connector bus from the hard/soft voting result boxes; route both arrows
  vertically without crossing the box headings.

## v0.2.40

- Rebuild Section 13 from ensemble fundamentals through hard/soft voting,
  member recipes, seed and fold bags, slots and the exact submission formulas.
- Add TikZ training/inference, voting, full W6 pipeline, effective weights
  and nested selection diagrams; add a worked three-class 35/65 example.
- Preserve the diversity explanation and verified OOF/public results; clarify
  that weight selection operates on stored OOF predictions.

## v0.2.39

- Expand Section 12.1 into the actual four-step RGB order detection workflow.
- Add diagrams for synthetic order labels, the 27 feature groups and the
  separate training/inference pipelines, plus a worked inverse permutation.
- Clarify simulated validation versus unlabelled test detections and preserve
  the member-specific hard/soft correction explanation in Section 12.2.

## v0.2.38

- Clarify the geometric inductive bias of log-polar inputs in Section 11.1:
  contrast rotated and translated patterns, explain shared convolutional
  filters and pooling, and distinguish input resampling from Shared-C4.
- Clarify the limits of translation equivariance and why TTA is retained.

## v0.2.37

- Expand Section 11 with an intuitive ring-unrolling explanation, the
  polar versus log-polar sampling distinction, and actual numerical
  transformations of synthetic shapes and the credited M74 photograph.
- Add a reproducible figure script using the delivered grid and verify the
  90-degree rotation against a 56-column circular roll.

## v0.2.36

- Introduce conventional knowledge distillation before DINO in Section 8.1.
  Explain teacher and student roles through soft targets, a worked animal
  example, and a TikZ comparison of fixed-teacher versus EMA self-distillation.

## v0.2.35

- Expand the DINO self-supervision box with the Word2Vec analogy, teacher
  and student initialisation, projection heads, crop matching, gradient and
  EMA updates, and collapse prevention. Preserve the existing TikZ diagram.
- Add a worked soft-target and EMA example, distinguish original DINO from
  later pretraining/distillation and our downstream transfer learning.

## v0.2.34

- Explain the actual Shared-C4 encoder in Section 7.2, including convolutional
  blocks, tensor shapes, global average pooling, shared parameters and head.
- Add a worked two-feature example showing how the C4 orbit mean stays
  unchanged when the input is rotated by a quarter turn.

## v0.2.33

- Give each Section 6.1 route a paradigm heading and a specific subtitle.
- Expand Route 2 with decision-tree, gradient-boosting and histogram-binning
  explanations, native TikZ examples, and the verified Notebook 06 settings
  and class-balanced versus unweighted historical results.

## v0.2.32

- Label the three baseline approaches in Section 6.1 as Route 1, Route 2
  and Route 3 instead of plain numbered headings.

## v0.2.31

- Clarify why transfer learning typically freezes early layers and fine-tunes
  deeper layers, distinguishing reusable fine-grained features from
  task-specific combinations through an ImageNet-to-galaxy example.

## v0.2.30

- Expand Section 6.1 with separate general transfer-learning remark boxes:
  pretraining, backbone/head, replacement classifiers, freezing, unfreezing,
  partial/full fine-tuning and differential learning rates.
- Reframe the ResNet-18 baseline around its motivation, actual adaptation and
  results; add native TikZ diagrams for head replacement and E01 configuration.

## v0.2.29

- Refine the Section 4 recap spacing around the DoG graph, group-aware
  diagram, final population box and OOF locked column; remove the takeaway
  panel and redistribute the freed space.

## v0.2.28

- Add a full-page native TikZ recap at the end of Section 4, covering duplicate
  retrieval and DoG, stratified group-aware splitting, the three populations,
  selection bias and the pooled four-fold OOF protocol and final inference.

## v0.2.27

- Explain duplicate-group construction in Section 4.1, including D4 thumbnail
  retrieval, full-resolution DoG/NCC verification and connected components.
- Add native TikZ diagrams and a mathematical, intuitive DoG explanation;
  distinguish inferred source identity from conservative safety groups and
  describe the later exhaustive duplicate audit and cross-fold/locked-family
  exclusion accounting.

## v0.2.26

- Rewrite the model-selection-bias remark with a concrete equal-performance
  example, separate weight fitting from hyperparameter selection, and explain
  why choosing the maximum validation score selects favourable fluctuations.

## v0.2.25

- Explain model selection bias with a worked illustrative example and distinguish
  it from duplicate leakage; clarify why fold 0 was historically reserved and
  later locked, including the limits of strict OOF and final-pool evaluation.

## v0.2.24

- Add a native TikZ workflow for alien-overlay detection, including rotated
  and scaled templates, sliding positions, silhouette masking and score screening.
- Explain the provenance and purpose of the membership ledger, with real CSV
  rows, the distinction between clean and included, and the final manifest checks.
- Add a full-page Section 3 visual recap combining grey corruption, masked NCC,
  exclusive removal counts and final training membership; refine panel spacing
  to keep the overlay screening text within its frame.

## v0.2.23

- Align the two NCC denominator radicals and separate them with an explicit
  multiplication dot; apply the same radical sizing in enumeration point 2
  and the diagram caption for consistent mathematical typography.

## v0.2.22

- Map each NCC explanation step to its exact numerator or denominator terms.
- Add a compact three-pixel worked example before the existing diagram and
  explain score interpretation and brightness/contrast invariance.

## v0.2.21

- Reorganise grey-corruption identification around observations, a coefficient-free
  hypothesis, data preparation, least-squares fitting, residuals and aggregation.
- Compare three candidate regression lines, distinguish illustrative examples
  from measured coefficients, and explicitly calculate the overall RGB means
  and rounded representative model.

## v0.2.20

- Clarify the origin and interpretation of residuals in Step 5, with a
  worked pixel table, the reason for using standard deviation and its
  role in the statistical corruption model and restoration limits.

## v0.2.19

- Add a compact worked table illustrating both intensity cut-offs, near-saturation
  exclusion and clipping before least-squares fitting.

## v0.2.18

- Add a native TikZ visualisation of NCC using aligned six-pixel profiles,
  illustrating centring, length normalisation and the final dot product.
- Expand the diagram caption to connect each panel to the NCC formula.
- Explain the descriptive name grey corruption and distinguish it from an
  explicit grayscale conversion.
- Clarify why saturated pixels bias the affine fit, annotate the clipping
  graph and explain the original and grey intensity cut-offs.

## v0.2.17

- Refactor the six grey-corruption parameter-estimation steps into visual
  blocks for preparing the data, fitting one pair and aggregating results.
- Add six native TikZ illustrations covering pair selection, alignment,
  clipping, least-squares fitting, residuals and RGB aggregation.
- Move the detailed least-squares derivation into a beyond-the-course box
  and add a complete TikZ pipeline summary (Diagram 9).
- Preserve the measured notebook values and the illustrative regression example.

## v0.2.16

- Explain grey-copy parameter estimation step by step, from selecting and
  aligning matched pairs to excluding near-saturated pixels and fitting
  gain and offset with least squares.
- Add a noisy numerical regression example, derive residual standard
  deviation and explain the 734-pair aggregation behind the reported
  RGB means, with limitations of the noise estimate.

## v0.2.15

- Clarify the motivation and construction of the grey-corruption hypothesis
  in Step 2 of Section 3.1, with pixel-level examples for gain, offset, noise
  and clipping.
- Distinguish the hypothesised corruption function from the measured
  statistics and subsequent parameter estimation.

## v0.2.14

- Introduce the threshold only after explaining the per-image median and
  measured histogram; define its units, empirical selection and decision rule.
- Return to the worked example after introducing the threshold and distinguish
  measurement, screening and confirmation.

## v0.2.13

- Explain the red-channel choice in Section 3.1 using the observed bimodality
  and fitted RGB gains, distinguishing sufficiency from proven optimality.

## v0.2.12

- Clarify the median-versus-mean reasoning with a controlled bright-pixel
  example and separate the role of the border from the role of the statistic.
- Reproduce the measured sky-background histogram from Notebook 01, mark
  the threshold of 50 and explain the two modes and logarithmic count axis.

## v0.2.11

- Clarify why background measurements use the outer 16-pixel ring and red
  channel median, with a schematic and a worked sky-versus-star example.
- Explain the observed bimodal distribution and the empirical threshold of 50.
- Derive the representative grey-copy model from the delivered notebooks:
  hypothesis, 734 development pairs, alignment, unsaturated least-squares
  fitting, per-channel estimates and residual noise.
- Keep Steps 3 onward unchanged.

## v0.2.10

- Refactor Section 3.1 into a step-by-step explanation of grey-copy
  detection, the intensity transformation, normalised cross-correlation,
  label verification and the cleaning decision.
- Add Red3 definitions, illustrative calculations and remark boxes that
  distinguish suspicious backgrounds from confirmed duplicates and label noise.
- Preserve the original report audit counts and clarify the NCC example,
  including its undefined constant-signal case.

## v0.2.9

- Clarify the guide-to-report figure reference in Section 3 using an automatic
  cross-reference to the reproduced data examples.
- Introduce the two training-image investigations and membership ledger, and
  direct readers to the separate section on test-set colour-channel correction.

## v0.2.8

- Expand Section 2.2 with a worked weighted F1 calculation derived from the
  existing ten-class confusion matrix, including support and class weights.
- Define macro F1 and multiclass accuracy, compare their results on the same
  predictions, and clarify how class imbalance affects the official metric.

## v0.2.7

- Replace the abstract multiclass confusion matrix in Diagram 4 with a
  complete illustrative ten-class matrix consistent with the 100-galaxy example.
- Explain how to read individual cells, row and column totals, and the four
  one-vs-rest regions, recovering the same precision and recall.

## v0.2.6

- Introduce the Red3 definition style from the HPC university notes.
- Clarify actual and predicted positives in Section 2.1, and explain the
  information-retrieval intuition behind precision and recall with the
  existing Gnocchi example.

## v0.2.5

- Make the guide self-contained for standalone compilation and Overleaf.
- Copy the Politecnico di Milano logo and the nine referenced report figures
  into the guide’s own figures directory, without modifying the originals.
- Resolve all graphics paths relative to the guide.

## v0.2.4

- Expand Section 2.1 with a worked 100-galaxy one-vs-rest example, a numerical
  confusion matrix, step-by-step precision, recall and F1 calculations, and
  a remark distinguishing binary from multiclass correctness.
- Expand the linked table of contents to include the guide overview and all
  numbered sections and subsections, with hierarchy and page numbers.

## v0.2.3

- Illustrate galaxy morphology with four attributed Hubble photographs,
  linked to their original sources and stored alongside the guide.
- Add a beyond-the-course explanation of elliptical galaxies, including
  how their appearance differs from a nearly edge-on disk.
- Clarify morphology and its connection to supervised multiclass classification.

## v0.2.2

- Expand the opening course connection section with worked examples of the
  course map, beyond-the-course, remark and section summary boxes.
- Introduce a reusable green remark box for concise clarifications, assumptions,
  limitations and common misconceptions in future sections.
- Explain how to use the boxes for a first reading and oral-exam revision.

## v0.2.1

- Use black typography for the cover, contents, body, internal links, running
  headers, page numbers and figure caption labels.
- Remove the running version footer while retaining the version on the cover
  and in the PDF metadata.
- Preserve the colour-coded diagrams and study boxes.

## v0.2.0

- Move the guide and changelog into a dedicated folder alongside the final report.
- Add a cover with the course, team and guide version.
- Give the linked table of contents and project overview their own pages. Use
  Roman numerals for the front matter and start the study sections at page 1.
- Show the guide version in the running footer and PDF metadata.
- Keep the compiled PDF beside its LaTeX source for version control and ignore
  LaTeX auxiliary files.

## v0.1.0

- Record the first study guide, including the project walkthrough, course links,
  report reading map, practice questions and glossary.
- Add the version to the guide title and PDF metadata.

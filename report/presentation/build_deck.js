// Builds the oral presentation deck (PowerPoint) from the delivered report.
// Every number on the slides is taken from report/report.pdf (report.tex).
// Usage: NODE_PATH=<dir with pptxgenjs> node build_deck.js <apply_theme.js path>
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.argv[2]);

const fs = require("fs");
const A = (f) => path.join(__dirname, "assets", f);
// width / height of a PNG asset, read from its IHDR chunk
const AR = (f) => { const b = fs.readFileSync(A(f)); return b.readUInt32BE(16) / b.readUInt32BE(20); };
const OUT = path.join(__dirname, "AlDenteLayers_AN2DL2627_presentation.pptx");

const THEME = {
  name: "Politecnico AN2DL",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1F2B", lt1: "FFFFFF", dk2: "13315C", lt2: "EAF1FA",
    accent1: "2A7DE1", accent2: "F0803C", accent3: "12B886",
    accent4: "5F6B7A", accent5: "9DB7D5", accent6: "C0392B",
    hlink: "2A7DE1", folHlink: "13315C",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Al Dente Layers - AN2DL Challenge 2026/2027";
pres.author = "Al Dente Layers";
pres.company = "Politecnico di Milano";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const W = 13.333, M = 0.6;
const FOOT = "Politecnico di Milano  ·  AN2DL Challenge 2026/2027  ·  Al Dente Layers";

// ---------------- layouts ----------------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { image: { x: M, y: 0.5, w: 1.25, h: 1.25, path: A("polimi_white.png") } },
  ],
});

// CONTENT: kicker + title; CONTENT_EXP: same, with room for an experiment tag (E01-E06) before the kicker
function contentLayout(title, kx) {
  pres.defineSlideMaster({
    title,
    background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: kx, y: 0.32, w: 10.5, h: 0.34,
          fontSize: 12, bold: true, color: C.accent1, charSpacing: 1, margin: 0, valign: "middle", align: "left" }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: M, y: 0.7, w: 11.2, h: 0.72,
          fontSize: 30, bold: true, color: C.text2, margin: 0, valign: "top", align: "left", fontFace: "Arial" }, text: "" } },
      { image: { x: W - M - 0.55, y: 0.3, w: 0.55, h: 0.55, path: A("polimi_black.png") } },
      { text: { text: FOOT, options: { x: M, y: 7.0, w: 7, h: 0.28, fontSize: 10, color: C.accent4, margin: 0, valign: "middle" } } },
    ],
    slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.28, fontSize: 10, color: C.accent4, align: "right", margin: 0, valign: "middle" },
  });
}
contentLayout("CONTENT", M);
contentLayout("CONTENT_EXP", M + 0.78);

// ---------------- helpers ----------------
const tb = (o) => Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 15, color: C.text1 }, o);

function card(s, x, y, w, h, name, fill) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 }, line: { type: "none" }, objectName: name,
  });
}
function stat(s, x, y, w, big, label, opts = {}) {
  s.addText(big, tb({ x, y, w, h: 0.7, fontSize: opts.size || 36, bold: true, color: opts.color || C.text2,
    fontFace: "Arial", valign: "bottom", objectName: "stat " + big }));
  s.addText(label, tb({ x, y: y + 0.75, w, h: opts.lh || 0.6, fontSize: 13, color: C.accent4, objectName: "stat label " + big }));
}
function heading(s, x, y, w, text, color) {
  s.addText(text, tb({ x, y, w, h: 0.38, fontSize: 17, bold: true, color: color || C.text2, objectName: "heading " + text }));
}
function bullets(s, items, o) {
  const runs = items.map((t, i) => {
    const r = typeof t === "string" ? [{ text: t }] : t;
    return r.map((p, j) => ({ text: p.text, options: Object.assign({
      bullet: j === 0 ? { indent: 16 } : undefined, breakLine: j === r.length - 1 && i < items.length - 1,
      paraSpaceAfter: 6 }, p.options || {}) }));
  }).flat();
  s.addText(runs, tb(Object.assign({ fontSize: 15, valign: "top" }, o)));
}
function circleNum(s, x, y, n, fill) {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color: fill || C.accent1 }, line: { type: "none" }, objectName: "badge " + n });
  s.addText(String(n), tb({ x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" }));
}
function arrowR(s, x, y, w) {
  s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color: HEX.accent4, width: 1.5, endArrowType: "triangle" } });
}
function arrowD(s, x, y, h) {
  s.addShape(pres.shapes.LINE, { x, y, w: 0, h, line: { color: HEX.accent4, width: 1.5, endArrowType: "triangle" } });
}
const HDR = { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, fontSize: 13 };
function resultsTable(s, rows, o) {
  const head = ["Variant", "Offline", "Public LB"].map((t, i) => ({ text: t, options: Object.assign({ align: i ? "center" : "left" }, HDR) }));
  const body = rows.map((r, k) => r.map((t, i) => ({ text: t, options: {
    align: i ? "center" : "left", fontSize: 13, color: HEX.dk1,
    bold: !!(r.hl && i), fill: { color: r.hl ? "D6E6FA" : (k % 2 ? "F5F8FC" : "FFFFFF") } } })));
  s.addTable([head, ...body], Object.assign({ colW: [o.w - 3.0, 1.75, 1.25], rowH: 0.36, border: { type: "solid", pt: 0.5, color: "D5DEEA" },
    fontFace: "Calibri", valign: "middle", margin: [0.03, 0.1, 0.03, 0.1] }, o));
}
function hl(r) { r.hl = true; return r; }
function content(sectionTitle, kicker, title, tag) {
  const s = pres.addSlide({ masterName: tag ? "CONTENT_EXP" : "CONTENT", sectionTitle });
  if (tag) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y: 0.32, w: 0.64, h: 0.34, rectRadius: 0.17,
      fill: { color: C.text2 }, line: { type: "none" }, objectName: "experiment tag " + tag });
    s.addText(tag, tb({ x: M, y: 0.32, w: 0.64, h: 0.34, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" }));
  }
  s.addText(kicker.toUpperCase(), { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  return s;
}
// galaxy image in a circle with a thin ring (motif of the dark slides)
function galaxy(s, name, x, y, d) {
  s.addImage({ path: A("galaxy_" + name + ".png"), x, y, w: d, h: d, objectName: "galaxy " + name });
  s.addShape(pres.shapes.OVAL, { x: x - 0.06, y: y - 0.06, w: d + 0.12, h: d + 0.12, fill: { type: "none" },
    line: { color: HEX.accent5, width: 1.25 }, objectName: "ring " + name });
}

// =====================================================================
// 1. Title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("ARTIFICIAL NEURAL NETWORKS AND DEEP LEARNING  ·  CHALLENGE A.Y. 2026/2027",
  tb({ x: M, y: 2.35, w: 8.6, h: 0.35, fontSize: 13, bold: true, color: C.accent5, charSpacing: 1 }));
s.addText("Classifying galaxies from a corrupted telescope",
  tb({ x: M, y: 2.8, w: 8.4, h: 1.7, fontSize: 40, bold: true, color: C.background1, fontFace: "Arial" }));
s.addText("Data audit, self-supervised backbones and a two-family ensemble",
  tb({ x: M, y: 4.55, w: 8.4, h: 0.5, fontSize: 20, color: C.background2 }));
s.addText([
  { text: "Team Al Dente Layers", options: { bold: true, breakLine: true, color: C.background1 } },
  { text: "Andrea Valentini  ·  Valeriia Potrebina  ·  Roméo Rizzon-Pallia  ·  Samuel Brunot-Mueller", options: { color: C.accent5 } },
], tb({ x: M, y: 5.6, w: 9.5, h: 0.8, fontSize: 15 }));
galaxy(s, "original", 9.25, 1.15, 3.2);
galaxy(s, "corrected", 8.55, 4.35, 1.9);
galaxy(s, "alien", 10.85, 4.75, 1.45);
s.addText("Images from the challenge data: a clean galaxy, a colour-corrected test image, an alien overlay", tb({
  x: 8.4, y: 6.45, w: 4.33, h: 0.5, fontSize: 10, color: C.accent5, align: "right" }));
s.addNotes(`[~0:45] Introduce the team and the challenge. One sentence on the result: our two final submissions reach 0.8758 and 0.8744 weighted F1 on the private leaderboard. Roadmap: the data were corrupted, so we first audited them; then a careful validation; then six experiments, E01 to E06, from baselines to the final ensembles; then the analysis of what still fails.`);

// 2. Agenda
s = content("Introduction", "Outline", "From corrupted data to a two-family ensemble");
const agenda = [["01", "Data", "Task, metric, and the corruption we found and removed"],
  ["02", "Validation", "Group-aware 5-fold split and strict out-of-fold scores"],
  ["03", "Experiments", "E01–E06: baselines, symmetry, DINOv2, ConvNeXt, ensembles"],
  ["04", "Analysis", "Where the gains came from, what still fails, conclusions"]];
const aw = 2.8, ag = (12.13 - 4 * aw) / 3;
agenda.forEach(([n, h, d], i) => {
  const x = M + i * (aw + ag);
  card(s, x, 1.9, aw, 3.6, "agenda " + n, i === 2 ? C.text2 : undefined);
  const fg = i === 2 ? C.background1 : C.text2;
  s.addText(n, tb({ x: x + 0.3, y: 2.15, w: aw - 0.6, h: 0.9, fontSize: 44, bold: true, fontFace: "Arial", color: i === 2 ? C.accent5 : C.accent1 }));
  s.addText(h, tb({ x: x + 0.3, y: 3.2, w: aw - 0.6, h: 0.5, fontSize: 22, bold: true, color: fg }));
  s.addText(d, tb({ x: x + 0.3, y: 3.8, w: aw - 0.6, h: 1.5, fontSize: 15, color: i === 2 ? C.background2 : C.text1 }));
});
s.addText("Every number in this talk comes from our delivered report and notebooks, except the private leaderboard scores, released after the deadline.",
  tb({ x: M, y: 5.9, w: 12.13, h: 0.4, fontSize: 13, color: C.accent4 }));
s.addNotes(`[~0:20] Four parts: the data and its corruption, the validation protocol, the six experiments E01-E06, and the analysis. Most of the time goes to experiments.`);

// 2. Task
s = content("Introduction", "The task", "Ten galaxy classes, scored with weighted F1");
stat(s, M, 1.75, 2.6, "256×256", "RGB telescope images");
stat(s, M + 2.9, 1.75, 2.6, "10", "morphology classes");
stat(s, M, 3.35, 2.6, "4,328", "labelled training images");
stat(s, M + 2.9, 3.35, 2.6, "14,736", "test images to classify");
card(s, M, 5.0, 5.5, 1.3, "imbalance card");
s.addText([
  { text: "After cleaning: 2,979 training images", options: { bold: true, breakLine: true, color: C.text2 } },
  { text: "Most classes hold 10–15% of them, but classes 8, 0 and 4 only 8%, 6% and 2%." },
], tb({ x: M + 0.25, y: 5.15, w: 5.0, h: 1.05, fontSize: 15 }));
card(s, 6.75, 1.75, 5.98, 4.55, "metric card");
heading(s, 7.05, 1.95, 5.4, "Official metric");
s.addText([{ text: "F1" }, { text: "c", options: { subscript: true } }, { text: " = 2 · P" }, { text: "c", options: { subscript: true } }, { text: " · R" }, { text: "c", options: { subscript: true } }, { text: " / (P" }, { text: "c", options: { subscript: true } }, { text: " + R" }, { text: "c", options: { subscript: true } }, { text: ")" }], tb({ x: 7.05, y: 2.6, w: 5.4, h: 0.55, fontSize: 22, fontFace: "Cambria", color: C.text2 }));
s.addText([{ text: "F1" }, { text: "weighted", options: { subscript: true } }, { text: " = Σ" }, { text: "c", options: { subscript: true } }, { text: " (n" }, { text: "c", options: { subscript: true } }, { text: " / N) · F1" }, { text: "c", options: { subscript: true } }], tb({ x: 7.05, y: 3.35, w: 5.4, h: 0.55, fontSize: 22, fontFace: "Cambria", color: C.text2 }));
bullets(s, [
  "Per-class F1 weighted by each class's share of test images",
  "Computed on argmax predictions (one label per image)",
  "We report it offline on held-out data and on the public leaderboard",
], { x: 7.05, y: 4.3, w: 5.45, h: 1.9 });
s.addNotes(`[~1:00] Input: 256x256 RGB images, ten classes. 4,328 labelled training images, 14,736 test images. The metric is the official weighted F1: per-class F1 weighted by the class frequency. After cleaning we keep 2,979 images; classes 8, 0 and 4 are rare (8%, 6%, 2%). Every model in the following slides is compared with this metric.`);

// 3. Corruption
pres.addSection({ title: "Data" });
s = content("Data", "Dataset description", "The training set was corrupted on purpose");
s.addImage({ path: A("fig_data_examples.png"), x: M, y: 1.6, w: 12.13, h: 12.13 / AR("fig_data_examples.png"), objectName: "data examples" });
const cy = 5.05, cw = 3.85, cg = (12.13 - 3 * cw) / 2;
[["996", "grey copies", "Brighter, noisier copies of other training images, with labels swapped 2↔3 and 5↔6."],
 ["332 + 14", "alien overlays", "A pasted alien (from the 2011 film Paul); 332 clear and 14 uncertain cases."],
 ["31%", "of test images permuted", "The test set has few grey images (≈3%), almost no aliens, but permuted colour channels."]]
  .forEach(([n, l, d], i) => {
    const x = M + i * (cw + cg);
    card(s, x, cy, cw, 1.7, "corruption card " + i);
    s.addText([{ text: n + "  ", options: { bold: true, fontSize: 24, color: i === 2 ? C.accent2 : C.accent6, fontFace: "Arial" } },
      { text: l, options: { bold: true, fontSize: 15, color: C.text2 } }], tb({ x: x + 0.22, y: cy + 0.15, w: cw - 0.4, h: 0.5, valign: "middle" }));
    s.addText(d, tb({ x: x + 0.22, y: cy + 0.72, w: cw - 0.4, h: 0.9, fontSize: 14 }));
  });
s.addNotes(`[~1:15] Three problems (left to right in the figure). Grey copies: 996 images that are brighter, noisier copies of other images, and their label is swapped (2<->3, 5<->6). Aliens: 332 images with a pasted alien, plus 14 uncertain. The test set is different: about 3% grey, almost no aliens, but 31% of its images have permuted colour channels (the last two panels show a BGR test image and its correction).`);

// 4. Cleaning
s = content("Data", "Pre-processing", "Detect, verify, remove: 2,979 clean images");
heading(s, M, 1.65, 5.6, "Grey copies");
bullets(s, [
  "Median sky level of the image border is bimodal: border > 50 flags 996 images",
  "Normalised cross-correlation (NCC) over the 8 rotations and reflections: 946 are copies of a normal image, y ≈ clip(2x + 3 + ε)",
  [{ text: "In 916 of 917 pairs the label is swapped" , options: { bold: true } }],
], { x: M, y: 2.08, w: 6.0, h: 2.1, fontSize: 14 });
heading(s, M, 4.15, 5.6, "Alien overlays");
bullets(s, [
  "Always the same opaque picture: rotated by k·90°, rescaled 0.7–1.15, anywhere",
  "Maximum masked NCC against 40 rotated and scaled templates is bimodal",
], { x: M, y: 4.58, w: 6.0, h: 1.2, fontSize: 14 });
card(s, M, 5.85, 6.0, 0.95, "why card", "FDEFE4");
s.addText([{ text: "Why remove the grey copies? ", options: { bold: true, color: C.text2 } },
  { text: "No new galaxies, almost certainly wrong labels, and grey is a shortcut for classes 2, 3, 5, 6 that the test set does not share." }],
  tb({ x: M + 0.2, y: 5.95, w: 5.6, h: 0.8, fontSize: 13.5, valign: "middle" }));
// funnel
const fx = 7.25, fw = 5.48;
const steps = [["4,328", "labelled training images", C.text2], ["− 996", "grey copies", C.accent6], ["− 346", "alien overlays (332 clear + 14 uncertain)", C.accent6],
  ["− 7", "1 blank image, 6 copies with conflicting labels", C.accent6], ["2,979", "clean images, shared by every experiment", C.accent3]];
steps.forEach(([n, l, col], i) => {
  const y = 1.7 + i * 1.0;
  card(s, fx, y, fw, 0.8, "funnel " + i, i === 4 ? "E3F6EF" : undefined);
  s.addText(n, tb({ x: fx + 0.2, y, w: 1.45, h: 0.8, fontSize: 24, bold: true, color: col, valign: "middle", fontFace: "Arial" }));
  s.addText(l, tb({ x: fx + 1.75, y, w: fw - 1.9, h: 0.8, fontSize: 14, valign: "middle" }));
});
s.addNotes(`[~1:45] Grey copies: the sky level of the border is bimodal, so a threshold at 50 flags 996 grey images. Matching each image to its most similar ones with NCC over the 8 rotations/reflections shows 946 are copies of a normal image with a simple intensity transform y = clip(2x+3+noise), with no geometric change; in 916 of 917 pairs the label is swapped. Aliens: the overlay is always the same opaque picture, so a masked NCC against 40 rotated/scaled templates separates them (bimodal score). We remove grey copies (no new galaxies, wrong labels, and grey would be a shortcut for classes 2,3,5,6 that does not exist in the test set), aliens, 1 blank image and 6 conflicting copies: 2,979 images remain.`);

// 5. Validation
s = content("Data", "Validation protocol", "Related images never cross folds");
const fy = 1.75, fbw = 2.25, fgap = 0.2;
for (let i = 0; i < 5; i++) {
  const x = M + i * (fbw + fgap);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: fy, w: fbw, h: 1.0, rectRadius: 0.08,
    fill: { color: i === 0 ? C.text2 : C.accent1 }, line: { type: "none" }, objectName: "fold " + i });
  s.addText(i === 0 ? "Fold 0\nheld out · 603" : "Fold " + i, tb({ x, y: fy, w: fbw, h: 1.0, fontSize: 15, bold: true,
    color: C.background1, align: "center", valign: "middle" }));
}
// bracket under folds 1-4
const bx = M + fbw + fgap, bw4 = 4 * fbw + 3 * fgap;
s.addShape(pres.shapes.LINE, { x: bx, y: 2.95, w: bw4, h: 0, line: { color: HEX.accent4, width: 1 } });
s.addShape(pres.shapes.LINE, { x: bx, y: 2.88, w: 0, h: 0.07, line: { color: HEX.accent4, width: 1 } });
s.addShape(pres.shapes.LINE, { x: bx + bw4, y: 2.88, w: 0, h: 0.07, line: { color: HEX.accent4, width: 1 } });
s.addText([{ text: "Out-of-fold (OOF) predictions: 2,382 images", options: { bold: true, color: C.text2 } },
  { text: "   →   strict split, from E03 on: 2,104 images" }],
  tb({ x: bx, y: 3.05, w: bw4, h: 0.4, fontSize: 14, color: C.accent4, align: "center" }));
const vw = 2.85, vg = (12.13 - 4 * vw) / 3;
[["Group-aware", "Near-duplicate copies always stay in the same fold; the strict split also keeps relatives of fold-0 images out of the other folds."],
 ["Honest scores", "Each OOF prediction comes from a model trained on the other three folds. Fixed budget, no early stopping."],
 ["Repetitions", "Mean ± std over seeds 42–44; a bag averages the softmax outputs of the seeds."],
 ["Inputs", "Pretrained: 224×224 bicubic, ImageNet normalisation. Scratch CNNs: 128×128, noise-normalised, asinh-stretched."]]
  .forEach(([h, d], i) => {
    const x = M + i * (vw + vg);
    card(s, x, 3.75, vw, 2.95, "protocol card " + i);
    circleNum(s, x + 0.25, 3.95, i + 1, i === 3 ? C.accent3 : C.accent1);
    s.addText(h, tb({ x: x + 0.88, y: 3.95, w: vw - 1.0, h: 0.5, fontSize: 16, bold: true, color: C.text2, valign: "middle" }));
    s.addText(d, tb({ x: x + 0.25, y: 4.65, w: vw - 0.45, h: 1.95, fontSize: 14 }));
  });
s.addNotes(`[~1:15] All experiments share one stratified 5-fold split in which near-duplicate copies never cross folds, otherwise validation would reward recognising the same galaxy. Fold 0 (603 images) is held out; OOF predictions on folds 1-4 cover 2,382 images. From E03 on, the strict split also keeps relatives of fold-0 images out of folds 1-4: 2,104 OOF images. Fixed training budgets without early stopping keep scores unbiased. Seeds 42-44: we report mean +- std, and a bag averages the seeds' probabilities. Inputs: pretrained backbones get 224x224 bicubic resizes with ImageNet normalisation; the scratch CNNs get noise-normalised, asinh-stretched 128x128 images.`);

// 6. E01-E02
pres.addSection({ title: "Experiments" });
s = content("Experiments", "Baseline and geometric augmentation", "Small data: a CNN from scratch beat ResNet-18", "E01–02");
resultsTable(s, [
  ["E01  ResNet-18 (ImageNet), last two stages", "0.6190 ± 0.0191", "0.5361"],
  ["E01  Hand-crafted features + gradient boosting", "0.6198", "0.5741"],
  ["E01  CNN from scratch, 3-seed ensemble", "0.7454", "0.6661"],
  ["E02  ResNet-18 + flips + right-angle rotations", "0.7231 ± 0.0013", "–"],
  ["E02    + moderate zoom", "0.7442 ± 0.0088", "0.6771"],
  hl(["E02  Shared-C4 CNN, OOF on folds 1–4 †", "0.7367", "0.7365"]),
], { x: M, y: 1.7, w: 7.3 });
s.addText("Offline: held-out fold 0, or OOF where stated. † recorded at submission.", tb({ x: M, y: 4.35, w: 7.3, h: 0.3, fontSize: 11, color: C.accent4 }));
bullets(s, [
  "ResNet-18 overfits and loses 8 points on the leaderboard; weight decay, label smoothing and head warm-up did not help",
  "Arbitrary-angle rotations were worse than right-angle ones (interpolation and border artefacts)",
], { x: M, y: 4.85, w: 7.3, h: 1.8, fontSize: 14 });
// Shared-C4 diagram
const dx = 8.45, dw = 4.28;
card(s, dx, 1.7, dw, 5.0, "shared c4 card");
heading(s, dx + 0.25, 1.85, dw - 0.5, "Shared-C4: symmetry built in");
["0°", "90°", "180°", "270°"].forEach((a, i) => {
  const x = dx + 0.3 + i * 0.95;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.45, w: 0.8, h: 0.6, rectRadius: 0.06, fill: { color: C.background1 },
    line: { color: HEX.accent1, width: 1 }, objectName: "rotation " + a });
  s.addText(a, tb({ x, y: 2.45, w: 0.8, h: 0.6, fontSize: 14, align: "center", valign: "middle", color: C.text2, bold: true }));
  arrowD(s, x + 0.4, 3.1, 0.35);
});
const box = (y, t, fill, col) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: dx + 0.3, y, w: dw - 0.6, h: 0.55, rectRadius: 0.06, fill: { color: fill }, line: { type: "none" }, objectName: t });
  s.addText(t, tb({ x: dx + 0.3, y, w: dw - 0.6, h: 0.55, fontSize: 14, bold: true, align: "center", valign: "middle", color: col }));
};
box(3.5, "one shared encoder", C.accent1, C.background1);
arrowD(s, dx + dw / 2, 4.08, 0.3);
box(4.4, "average the 4 feature vectors", C.text2, C.background1);
arrowD(s, dx + dw / 2, 4.98, 0.3);
box(5.3, "head → exactly rotation-invariant", C.accent3, C.background1);
s.addText("+0.028 vs. the same CNN without sharing (fold 4; 95% CI [−0.0001, 0.055])", tb({ x: dx + 0.3, y: 6.0, w: dw - 0.6, h: 0.6, fontSize: 12, color: C.accent4 }));
s.addNotes(`[~1:45] E01: the ImageNet ResNet-18 with its last two stages fine-tuned overfits and loses 8 points between offline and public. Two references trained from scratch on the cleaned data do better: gradient boosting on 36 hand-crafted features, and a small four-block CNN (0.58M parameters) that reaches 0.6661 public. E02: flips, right-angle rotations and moderate zoom fix much of the ResNet overfitting; arbitrary angles hurt. Building the symmetry into the network works better: Shared-C4 applies one encoder to the 4 rotations and averages the features, so the prediction is exactly invariant to 90-degree rotations: 0.7365 public. Its gain over the non-shared CNN is +0.028 but the interval touches zero.`);

// 7. E03
s = content("Experiments", "Self-supervised Vision Transformer", "DINOv2 transfers far better than ImageNet", "E03");
const lad = [["Frozen backbone", "0.635", "fold 4", 0.635], ["Last block", "0.789", "fold 4", 0.789], ["Last 2 blocks", "0.7861", "OOF, 3 seeds", 0.7861],
  ["Last 4 blocks", "0.8037", "OOF, seed 42", 0.8037], ["Last 6 blocks (HP6)", "0.8161", "strict OOF", 0.8161]];
heading(s, M, 1.65, 7, "Unfreezing DINOv2 ViT-B/14 step by step (offline weighted F1)");
const bx0 = M + 2.35, bmax = 3.8;
lad.forEach(([l, v, p, n], i) => {
  const y = 2.15 + i * 0.62;
  s.addText(l, tb({ x: M, y, w: 2.25, h: 0.5, fontSize: 14, valign: "middle", bold: i === 4, color: C.text2 }));
  const bw = bmax * (n - 0.5) / (0.82 - 0.5);
  s.addShape(pres.shapes.RECTANGLE, { x: bx0, y: y + 0.05, w: bw, h: 0.4, fill: { color: i === 4 ? C.text2 : C.accent1 }, line: { type: "none" }, objectName: "ladder bar " + i });
  s.addText([{ text: v + "  ", options: { bold: true, color: C.text1 } }, { text: p, options: { color: C.accent4, fontSize: 12 } }],
    tb({ x: bx0 + bw + 0.12, y, w: 2.2, h: 0.5, fontSize: 14, valign: "middle" }));
});
s.addText("Bars start at 0.50. Protocols differ between rows, as labelled.", tb({ x: M, y: 5.2, w: 7, h: 0.3, fontSize: 11, color: C.accent4 }));
resultsTable(s, [["EfficientNetV2-S, ImageNet (OOF) †", "0.7185", "0.7074"], hl(["HP6: DINOv2, last 6 blocks (strict OOF)", "0.8161", "0.8250"])],
  { x: M, y: 5.6, w: 7.6 });
card(s, 8.65, 1.7, 4.08, 5.0, "e03 facts");
stat(s, 8.9, 5.0, 3.6, "0.8250", "HP6 public LB, vs. 0.7074 for EfficientNetV2-S", { size: 32 });
heading(s, 8.9, 1.88, 3.6, "Why it works, how it fits");
bullets(s, [
  "DINOv2 features are learnt without labels from 142 M images: they transfer much better to ~2,400 galaxies",
  "HP6: learning rate 3·10⁻⁵ for the backbone, 10⁻³ for the head, 20 epochs",
  "Full fine-tuning did not fit our 4 GB GPUs: we cache the output of the frozen blocks",
], { x: 8.9, y: 2.4, w: 3.6, h: 2.6, fontSize: 14 });
s.addNotes(`[~1:45] With about 2,400 images, ImageNet transfer (EfficientNetV2-S, last stage) is no better than Shared-C4. Self-supervised DINOv2 features, learnt from 142M unlabelled images, transfer much better. With a ViT-B/14: frozen backbone 0.635 on fold 4, last block 0.789; then we unfroze 2, 4 and 6 of the 12 blocks. HP6 (last 6 blocks, LR 3e-5 / head 1e-3, 20 epochs) reaches 0.8161 strict OOF and 0.8250 public. Full fine-tuning did not fit our 4 GB GPUs, so we cache the output of the frozen blocks and train only the top. Note the rows use different validation protocols, as labelled.`);

// 8. E04
s = content("Experiments", "Self-supervised ConvNeXt and log-polar view", "A second family that makes different mistakes", "E04");
const imgW = 5.3, imgH = imgW / AR("fig_logpolar_m74.png");
s.addImage({ path: A("fig_logpolar_m74.png"), x: M, y: 1.6, w: imgW, h: imgH, objectName: "log-polar m74" });
s.addText("Illustration on a public image (M74), not challenge data: a 90° rotation becomes a circular shift. Credit: NASA, ESA, Hubble Heritage (STScI/AURA)-ESA/Hubble, CC BY 4.0.",
  tb({ x: M, y: 1.65 + imgH, w: imgW, h: 0.65, fontSize: 10, color: C.accent4 }));
resultsTable(s, [
  ["ConvNeXt-B, all layers (2 seeds)", "0.8301 ± 0.0005", "–"],
  ["ConvNeXt-L, all layers (3 seeds)", "0.8333 ± 0.0043", "–"],
  ["LP: log-polar ConvNeXt-T (3 seeds)", "0.8327 ± 0.0067", "–"],
  hl(["LPL: log-polar ConvNeXt-L (3 seeds)", "0.8372 ± 0.0079", "–"]),
], { x: 6.3, y: 1.7, w: 6.43 });
bullets(s, [
  "DINOv3 ConvNeXts, all layers fine-tuned (12 epochs, layer-wise learning rates): convolutional inductive bias",
  "All layers beat the last two stages: 0.8371 vs. 0.8198 public (ConvNeXt-T)",
  "Galaxies are centred, so a log-polar resampling turns a rotation into a circular shift",
], { x: 6.3, y: 3.75, w: 6.43, h: 2.0, fontSize: 14 });
card(s, 6.3, 5.75, 6.43, 0.95, "jaccard card");
s.addText([{ text: "As accurate, but different errors: ", options: { bold: true, color: C.text2 } },
  { text: "error-set overlap (Jaccard) LP vs. ConvNeXt-B 0.55; ConvNeXt-B vs. -L 0.74." }],
  tb({ x: 6.5, y: 5.8, w: 6.05, h: 0.85, fontSize: 14, valign: "middle" }));
s.addNotes(`[~1:45] For a second model family with a convolutional inductive bias we fine-tune all layers of DINOv3 ConvNeXts; training all layers beats training only the last two stages (0.8371 vs 0.8198 public for ConvNeXt-T). Since the galaxies are centred, we also feed a log-polar resampling: rows are log-radius, columns are angle, so a rotation becomes a circular shift of the columns (the figure is only an illustration on a public Hubble image). The log-polar models are as accurate as the cartesian ones (LPL 0.8372) but make different mistakes: the error sets of LP and ConvNeXt-B overlap by only 0.55, while B and L overlap by 0.74. That diversity is what an ensemble needs.`);

// 9. E05
s = content("Experiments", "Two-family ensemble and channel-order correction", "Averaging two families, fixing the colour order", "E05");
const px = M, pw = 2.12, pg = 0.38, py = 1.75;
[["Test image", "14,736 files; 31% with permuted channels", C.background2, C.text2],
 ["Order detector", "logistic regression on 27 colour statistics, CV accuracy 96.9%", C.background2, C.text2],
 ["P(non-RGB) ≥ 0.8?", "4,522 images corrected", "FDEFE4", C.text2],
 ["Re-ordered views", "outputs weighted by the detector probabilities", C.background2, C.text2],
 ["Soft vote", "0.35 · ViT slot\n+ 0.65 · ConvNeXt slot", C.text2, C.background1]]
  .forEach(([h, d, f, col], i) => {
    const x = px + i * (pw + pg);
    card(s, x, py, pw, 1.95, "pipeline " + i, f);
    s.addText(h, tb({ x: x + 0.18, y: py + 0.18, w: pw - 0.3, h: 0.4, fontSize: 15, bold: true, color: col }));
    s.addText(d, tb({ x: x + 0.18, y: py + 0.68, w: pw - 0.33, h: 1.2, fontSize: 13.5, color: col }));
    if (i < 4) arrowR(s, x + pw + 0.05, py + 0.975, pg - 0.1);
  });
s.addText("ViT weight w = 0.35 chosen by nested OOF selection, then fixed. On simulated permutations of the OOF, the correction gains +0.0185 on permuted images and nothing on normal ones.",
  tb({ x: M, y: 3.9, w: 12.13, h: 0.5, fontSize: 13, color: C.accent4 }));
resultsTable(s, [
  ["0.5 HP6 + 0.5 ConvNeXt-T (all layers)", "–", "0.8413"],
  ["  + channel-order correction, weighted TTA", "–", "0.8552"],
  ["0.35 HP6 + 0.65 mean(T, B, L) †", "0.8466", "0.8646"],
  hl(["0.35 HP6 + 0.65 mean(LP, B, L)", "0.8499", "0.8688"]),
], { x: M, y: 4.65, w: 12.13, rowH: 0.41 });
s.addNotes(`[~1:45] The ensemble is a soft vote: we average probabilities of a ViT slot (weight 0.35, chosen by nested OOF selection and then fixed) and the mean of a ConvNeXt slot (0.65). For the test set we built a channel-order detector: a logistic regression on 27 colour statistics, 96.9% cross-validated accuracy. When it predicts a non-RGB order with probability >= 0.8 (4,522 images), each model is run on the re-ordered image and its outputs are weighted by the detector probabilities. Simulated on OOF: +0.0185 on permuted images, nothing lost on normal ones. Public: 0.8413 -> 0.8552 with the correction; replacing T by the log-polar LP gives 0.8688.`);

// 10. E06
s = content("Experiments", "Larger ViT and final submissions", "Two final ensembles, statistically tied", "E06");
card(s, M, 1.7, 12.13, 0.9, "motivation");
s.addText([{ text: "61% of the remaining OOF errors were shared by all model families  →  ", options: { color: C.text1 } },
  { text: "DINOv2 ViT-L/14, last 12 of 24 blocks, on Kaggle 2×T4: bag 0.823", options: { bold: true, color: C.text2 } }],
  tb({ x: M + 0.25, y: 1.7, w: 11.6, h: 0.9, fontSize: 15, valign: "middle" }));
const finals = [["S-next-12", "0.35 · HP6 + 0.65 · mean(LP, B, L, LPL)", "0.8521", "0.8685", "0.8758", "adds LPL to the ConvNeXt slot"],
  ["W6-ViTL14", "0.35 · mean(HP6, ViT-L) + 0.65 · mean(LP, B, L)", "0.8535", "0.8700", "0.8744", "adds ViT-L to the ViT slot"]];
finals.forEach(([n, f, o, p, pr, why], i) => {
  const x = M + i * 6.27, w = 5.86, y = 2.8;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 2.85, rectRadius: 0.08, fill: { color: C.background1 },
    line: { color: HEX.accent5, width: 1.5 }, objectName: "final " + n });
  s.addText([{ text: n + "   ", options: { fontSize: 22, bold: true, color: C.text2, fontFace: "Arial" } },
    { text: why, options: { fontSize: 13, color: C.accent4 } }], tb({ x: x + 0.3, y: y + 0.18, w: w - 0.6, h: 0.5, valign: "middle" }));
  s.addText(f, tb({ x: x + 0.3, y: y + 0.75, w: w - 0.6, h: 0.4, fontSize: 14, fontFace: "Cambria", color: C.text1 }));
  [["strict OOF", o, C.accent1], ["public LB", p, C.text2], ["private LB", pr, C.accent3]].forEach(([l, v, col], k) => {
    const sx = x + 0.3 + k * 1.82;
    s.addText(v, tb({ x: sx, y: y + 1.35, w: 1.75, h: 0.65, fontSize: 28, bold: true, color: col, fontFace: "Arial", valign: "bottom" }));
    s.addText(l, tb({ x: sx, y: y + 2.05, w: 1.75, h: 0.35, fontSize: 13, color: C.accent4 }));
  });
});
card(s, M, 5.85, 12.13, 0.85, "bootstrap card", "FDEFE4");
s.addText([{ text: "Paired bootstrap of the OOF difference: +0.0013, 95% interval [−0.0034, 0.0060]. ", options: { bold: true, color: C.text2 } },
  { text: "We submitted both: on the private split the order flips." }],
  tb({ x: M + 0.25, y: 5.85, w: 11.6, h: 0.85, fontSize: 14, valign: "middle" }));
s.addNotes(`[~1:30] 61% of the remaining OOF errors were shared by all families, so we trained a larger DINOv2 ViT-L/14 (last 12 of 24 blocks, on Kaggle 2xT4); its seed bag reaches 0.823. Our two finals: S-next-12 adds the log-polar ConvNeXt-L to the ConvNeXt slot; W6-ViTL14 adds ViT-L to the ViT slot. W6 is higher on both OOF and public, but the paired bootstrap difference is +0.0013 with a 95% interval [-0.0034, 0.0060] that contains zero: we cannot tell them apart, so we submitted both. The private leaderboard (released after the report, so not in it) confirms this: S-next-12 0.8758, W6-ViTL14 0.8744, the order flips. Both gained about 0.005-0.007 from public to private.`);

// 11. Development path
pres.addSection({ title: "Analysis" });
s = content("Analysis", "Development path", "Where the gains came from");
s.addImage({ path: A("fig_development_path_short.png"), x: M, y: 1.55, w: 12.13, h: 12.13 / AR("fig_development_path_short.png"), objectName: "development path" });
const gy = 5.0, gw = 2.85, gg = (12.13 - 4 * gw) / 3;
[["0.71 → 0.825", "self-supervised backbones on cleaned data"],
 ["→ 0.856", "second family + channel-order correction"],
 ["→ 0.869", "log-polar and larger ConvNeXts"],
 ["r = 0.99", "offline vs. public over 10 submissions; public ≈ OOF + 0.015"]]
  .forEach(([n, l], i) => {
    const x = M + i * (gw + gg);
    card(s, x, gy, gw, 1.7, "gain " + i, i === 3 ? "E3F6EF" : undefined);
    s.addText(n, tb({ x: x + 0.2, y: gy + 0.15, w: gw - 0.4, h: 0.6, fontSize: 24, bold: true, color: i === 3 ? C.accent3 : C.text2, fontFace: "Arial" }));
    s.addText(l, tb({ x: x + 0.2, y: gy + 0.8, w: gw - 0.4, h: 0.85, fontSize: 13.5 }));
  });
s.addNotes(`[~1:15] Public score of every team submission, with the best so far. Three jumps: self-supervised backbones on cleaned data (0.71 -> 0.825), the second family with the channel-order correction (-> 0.856), log-polar and larger ConvNeXts (-> 0.869). Our offline scores track the leaderboard: Pearson r = 0.99 over 10 submissions; public is about OOF + 0.015 because the final models are trained on all images. So we made decisions on validation, not on leaderboard feedback.`);

// 12. Limits
s = content("Analysis", "Error analysis", "What still fails: class 0");
const iw = 8.0, ih = iw / AR("fig_per_class_f1.png");
s.addImage({ path: A("fig_per_class_f1.png"), x: M, y: 1.65, w: iw, h: ih, objectName: "per class f1" });
s.addText("Per-class F1 on the strict OOF: members above the line, final ensembles below.", tb({ x: M, y: 1.7 + ih, w: iw, h: 0.3, fontSize: 11, color: C.accent4 }));
const rx = 9.0, rw = 3.73;
stat(s, rx, 1.6, rw, "0.49", "class-0 F1 of the finals; 24% of class 0 is predicted as class 7", { color: C.accent6, lh: 0.7 });
stat(s, rx, 3.15, rw, "172 / 304", "OOF errors shared by all six members: ambiguous images or label noise", { lh: 0.7 });
stat(s, rx, 4.7, rw, "0.034", "expected calibration error of the ensembles (0.06–0.11 for members)", { color: C.accent3, lh: 0.7 });
card(s, M, 6.05, iw, 0.65, "class card");
s.addText("Classes 2, 3, 8 and 9 exceed 0.90 F1; class 0 is the weakest for every model.", tb({ x: M + 0.2, y: 6.05, w: iw - 0.4, h: 0.65, fontSize: 14, valign: "middle" }));
s.addNotes(`[~0:50] The main limitation is class 0: F1 0.49 for both finals, with 24% of its images predicted as class 7 (confusion matrix in backup). 172 of the 304 OOF errors are shared by all six members, which suggests ambiguous images or label noise rather than a weakness of one model. The ensembles are also better calibrated than any member: ECE 0.034-0.035 against 0.06-0.11.`);

// 12b. Why class 0 fails
s = content("Analysis", "Error analysis", "Why class 0 still fails");
const why = [
  ["Few, diverse examples", "213 originals, 179 after cleaning (6%). Aliens were pasted at a similar count in every class, so cleaning removed 16% of class 0.", "−16%"],
  ["A catch-all class", "“Irregular or disturbed” is defined by the lack of a regular shape: errors spread over loose spirals (24% → 7), and round smooth galaxies (12% → 3, 7.5% → 2).", "24%"],
  ["Hard for every model", "57 of the 133 class-0 development images (43%) are wrong for all six members; no member exceeds 0.48 F1, so averaging cannot fix them.", "43%"],
  ["Under-predicted on test", "The finals predict class 0 for 4.3–4.6% of test images, against a 6.0% training share; class 7 is over-predicted.", "4.5%"]];
heading(s, M, 1.6, 7.4, "Measured in our notebooks");
why.forEach(([h, d, n], i) => {
  const y = 2.05 + i * 1.17;
  card(s, M, y, 7.45, 1.02, "why " + i);
  s.addText(n, tb({ x: M + 0.15, y, w: 1.45, h: 1.02, fontSize: 22, bold: true, color: i === 2 ? C.accent6 : C.text2, fontFace: "Arial", valign: "middle", align: "center" }));
  s.addText([{ text: h, options: { bold: true, color: C.text2, breakLine: true } }, { text: d, options: { fontSize: 12.5 } }],
    tb({ x: M + 1.75, y: y + 0.08, w: 5.55, h: 0.9, fontSize: 14, valign: "middle" }));
});
const hx = 8.35, hw = 4.38;
heading(s, hx, 1.6, hw, "Hypotheses, not tested", C.accent2);
card(s, hx, 2.05, hw, 2.9, "hypotheses", "FDEFE4");
bullets(s, [
  [{ text: "Label noise or ambiguity: ", options: { bold: true } }, { text: "irregular is a judgement call; needs independent relabelling" }],
  [{ text: "Little incentive: ", options: { bold: true } }, { text: "unweighted cross-entropy and a 6% weight in the metric" }],
  [{ text: "Resolution: ", options: { bold: true } }, { text: "224 px resizing may blur faint, clumpy structure" }],
], { x: hx + 0.2, y: 2.22, w: hw - 0.4, h: 2.65, fontSize: 15 });
card(s, hx, 5.15, hw, 1.43, "next step", C.text2);
s.addText([{ text: "Next step: ", options: { bold: true, color: C.background1 } },
  { text: "inspect the 57 always-wrong images, then test class weighting on the same group-aware validation, reporting class-0 precision and recall.", options: { color: C.background2 } }],
  tb({ x: hx + 0.2, y: 5.15, w: hw - 0.4, h: 1.43, fontSize: 14, valign: "middle" }));
s.addNotes(`[~1:00] Why class 0 still fails. Four measured facts, from the delivered notebooks (01 dataset reading, 08 report benchmarks), not printed in the report body. (1) Few examples: 213 original class-0 images, 179 after cleaning; the aliens were pasted at a similar count in every class (chi-square test of equal counts not rejected, p = 0.28), so the rare classes lost a larger share: 16% of class 0. (2) It is a catch-all class, defined by the absence of a regular shape: its errors spread over three classes, loose spirals (24% to class 7), Ravioli (12%) and Gnocchi (7.5%). (3) It is hard for every model: 57 of the 133 class-0 development images, 43%, are wrong for all six members, and no single member exceeds 0.48 F1, so the ensemble cannot fix them. (4) On the test set the finals predict class 0 less than its training share (4.3-4.6% vs 6.0%). Hypotheses we did not test: label noise or ambiguous labels (would need an independent relabelling), little incentive in the unweighted loss and the metric, and the 224-pixel resizing. The report itself says: ambiguous images or label noise.`);

// 13. Conclusions
s = content("Analysis", "Conclusions", "What we learned");
const tk = [["Audit the data first", "Grey copies with swapped labels and pasted aliens: removing them gave one clean, shared training set of 2,979 images."],
  ["Validate at the right unit", "Near-duplicates never cross folds; offline and public scores agree (r = 0.99)."],
  ["Self-supervised pretraining", "DINOv2 and DINOv3 backbones gave the largest gain on ~2,400 images."],
  ["Diversity and symmetry", "Right-angle TTA, a log-polar view and two families with different errors; finals at 0.8758 and 0.8744 private."]];
tk.forEach(([h, d], i) => {
  const col = i % 2, row = Math.floor(i / 2), x = M + col * 6.27, y = 1.7 + row * 1.85, w = 5.86;
  card(s, x, y, w, 1.6, "takeaway " + i);
  circleNum(s, x + 0.25, y + 0.25, i + 1, i === 3 ? C.accent3 : C.accent1);
  s.addText(h, tb({ x: x + 0.95, y: y + 0.22, w: w - 1.15, h: 0.45, fontSize: 17, bold: true, color: C.text2, valign: "middle" }));
  s.addText(d, tb({ x: x + 0.95, y: y + 0.72, w: w - 1.2, h: 0.8, fontSize: 15 }));
});
heading(s, M, 5.6, 6, "Untested, possible next steps");
let chipX = M;
["Higher resolution", "Full ViT fine-tuning", "Grey copies with labels swapped back"].forEach((t) => {
  const w = 0.5 + t.length * 0.105;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: chipX, y: 6.1, w, h: 0.48, rectRadius: 0.24, fill: { color: C.background1 },
    line: { color: HEX.accent1, width: 1.25 }, objectName: "chip " + t });
  s.addText(t, tb({ x: chipX, y: 6.1, w, h: 0.48, fontSize: 15, bold: true, color: C.text2, align: "center", valign: "middle" }));
  chipX += w + 0.3;
});
s.addNotes(`[~1:00] Four takeaways. First, look at the data: the corruption was systematic and detectable. Second, a validation that keeps near-duplicates together tracks the leaderboard (r = 0.99), so we could decide offline. Third, self-supervised backbones gave the largest gain. Fourth, symmetry and diversity: exact right-angle TTA, the log-polar view and two model families with different errors. Untested: higher resolution, full ViT fine-tuning, and reusing the grey copies with their labels swapped back.`);

// 14. Questions
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Analysis" });
s.addText("Thank you", tb({ x: M, y: 2.2, w: 7, h: 1.0, fontSize: 48, bold: true, color: C.background1, fontFace: "Arial" }));
s.addText("Questions are welcome", tb({ x: M, y: 3.2, w: 7, h: 0.6, fontSize: 22, color: C.accent5 }));
// final scores
const th = ["Final submission", "Strict OOF", "Public", "Private"].map((t, k) => ({ text: t, options: { bold: true, color: HEX.lt1, fontSize: 13, align: k ? "center" : "left",
  fill: { color: HEX.accent1 } } }));
const tr = [["S-next-12", "0.8521", "0.8685", "0.8758"], ["W6-ViTL14", "0.8535", "0.8700", "0.8744"]].map((r) => r.map((t, k) => ({ text: t,
  options: { color: HEX.lt1, fontSize: 14, bold: k === 0 || k === 3, align: k ? "center" : "left", fill: { color: HEX.dk2 } } })));
s.addTable([th, ...tr], { x: M, y: 4.1, w: 6.6, colW: [2.1, 1.5, 1.5, 1.5], rowH: 0.4, fontFace: "Calibri", valign: "middle",
  border: { type: "solid", pt: 0.75, color: HEX.accent5 }, margin: [0.03, 0.12, 0.03, 0.12] });
s.addText([
  { text: "Team Al Dente Layers", options: { bold: true, breakLine: true, color: C.background1 } },
  { text: "Andrea Valentini  ·  Valeriia Potrebina  ·  Roméo Rizzon-Pallia  ·  Samuel Brunot-Mueller", options: { color: C.accent5 } },
], tb({ x: M, y: 5.95, w: 8.5, h: 0.8, fontSize: 15 }));
galaxy(s, "original", 9.25, 1.15, 3.2);
galaxy(s, "corrected", 8.55, 4.35, 1.9);
galaxy(s, "alien", 10.85, 4.75, 1.45);
s.addNotes(`Close. The following slides are backup material from the report appendix (members, confusion, error overlap, weight sweep, leave-one-out, calibration, seed bagging, contributions): show them only if asked.`);

// ---------------- backup ----------------
pres.addSection({ title: "Backup" });
s = content("Backup", "Backup  ·  Report Table 2", "The six members of the final ensembles");
const mh = ["Member", "Backbone", "Trained layers, input view", "Epochs", "Seeds", "Strict OOF (bag)"].map((t) => ({ text: t, options: HDR }));
const mrows = [["HP6", "DINOv2 ViT-B/14", "last 6 of 12 blocks, cartesian, 4 rotations", "20", "42", "0.8161"],
  ["ViT-L", "DINOv2 ViT-L/14", "last 12 of 24 blocks, cartesian, 8 views", "20", "42–44", "0.8229"],
  ["LP", "DINOv3 ConvNeXt-T", "all layers, log-polar, 8 views", "12", "42–44", "0.8382"],
  ["B", "DINOv3 ConvNeXt-B", "all layers, cartesian, 8 views", "12", "42–43", "0.8339"],
  ["L", "DINOv3 ConvNeXt-L", "all layers, cartesian, 8 views", "12", "42–44", "0.8408"],
  ["LPL", "DINOv3 ConvNeXt-L", "all layers, log-polar, 8 views", "12", "42–44", "0.8417"]]
  .map((r, k) => r.map((t, i) => ({ text: t, options: { fontSize: 14, color: HEX.dk1, bold: i === 0, align: i >= 3 ? "center" : "left",
    fill: { color: k % 2 ? "F5F8FC" : "FFFFFF" } } })));
s.addTable([mh, ...mrows], { x: M, y: 1.75, w: 12.13, colW: [1.2, 2.4, 4.4, 1.1, 1.2, 1.83], rowH: 0.48,
  border: { type: "solid", pt: 0.5, color: "D5DEEA" }, fontFace: "Calibri", valign: "middle", margin: [0.03, 0.12, 0.03, 0.12] });
bullets(s, [
  "All: AdamW, warm-up and cosine decay, batch 32, 224×224 inputs, lower learning rate for pretrained layers than for the head",
  "Weight decay 0.01 (ViT) or 0.05 (ConvNeXt); TTA averages the softmax over 4 or 8 right-angle views",
  "Compute: three personal GPUs (GTX 1050 4 GB, GTX 1050 Ti, Intel Arc) and Kaggle (2×T4, TPU)",
], { x: M, y: 5.35, w: 12.13, h: 1.4, fontSize: 14 });
s.addNotes("Backup: Report Tables 1-2.");

function twoFig(kicker, title, a, ar, ca, b, br, cb, leftW) {
  const sl = content("Backup", kicker, title);
  const maxH = 4.55, lw = leftW || 5.9, rw = 12.13 - 0.33 - lw;
  [[a, ar, ca, M, lw], [b, br, cb, M + lw + 0.33, rw]].forEach(([f, r, cap, x, colW]) => {
    let w = colW, h = w / r;
    if (h > maxH) { h = maxH; w = h * r; }
    sl.addImage({ path: A(f), x: x + (colW - w) / 2, y: 1.7, w, h, objectName: f });
    sl.addText(cap, tb({ x, y: 1.85 + h, w: colW, h: 0.5, fontSize: 12, color: C.accent4 }));
  });
  return sl;
}
s = twoFig("Backup  ·  Report Figures 4 and 5", "Confusion and error overlap",
  "fig_confusion_snext12.png", AR("fig_confusion_snext12.png"), "S-next-12 strict OOF, rows normalised: most class-0 errors go to class 7.",
  "fig_error_overlap.png", AR("fig_error_overlap.png"), "Jaccard overlap of the members' error sets: LP and the ViTs share the fewest.");
s.addNotes("Backup: Report Figures 4 and 5.");
s = twoFig("Backup  ·  Report Figures 6 and 9", "Ensemble weight and leave-one-out",
  "fig_weight_sweep.png", AR("fig_weight_sweep.png"), "Strict OOF vs. ViT-slot weight w; we use w = 0.35. At w = 0 the four ConvNeXt bags reach 0.8543.",
  "fig_leave_one_out.png", AR("fig_leave_one_out.png"), "Change of strict OOF F1 when one member is removed: removing LP costs the most.", 4.6);
s.addNotes("Backup: Report Figures 6 and 9. On strict OOF HP6 adds nothing measurable to S-next-12 (-0.0021, 95% interval [-0.010, +0.006]); the ViT slot helps W6-ViTL14 (0.8485 at w=0, 0.8535 at w=0.35).");
s = twoFig("Backup  ·  Report Figures 7 and 8", "Seed bagging and calibration",
  "fig_seed_bagging.png", AR("fig_seed_bagging.png"), "Strict OOF F1 of the ConvNeXt members when averaging 1, 2 or 3 seeds.",
  "fig_calibration.png", AR("fig_calibration.png"), "Reliability on strict OOF. ECE 0.06–0.11 for members, 0.034–0.035 for the ensembles.");
s.addNotes("Backup: Report Figures 7 and 8.");

s = content("Backup", "Backup  ·  Report Appendices A and B", "Team contributions and use of AI");
const contrib = [["Andrea Valentini", "Data analysis and corruption study, validation protocol, channel-order detector, E01 scratch baselines, E02 Shared-C4, E03–E06, notebook delivery, report Sections 1–2 and E03–E06."],
  ["Valeriia Potrebina", "Incremental study from a naive CNN to transfer learning, one change per step with a fixed validation protocol."],
  ["Roméo Rizzon-Pallia", "Report set-up; with Samuel, ImageNet ResNet-18 baseline (E01) and geometric augmentation study (E02); text of E01–E02."],
  ["Samuel Brunot-Mueller", "ResNet-18 baseline (E01): lab-code adaptation, fine-tuning choices, regularisation comparison, overfitting analysis; with Roméo, E02; report revision."]];
contrib.forEach(([n, d], i) => {
  const y = 1.7 + i * 1.0;
  s.addText(n, tb({ x: M, y, w: 2.9, h: 0.85, fontSize: 15, bold: true, color: C.text2 }));
  s.addText(d, tb({ x: M + 3.0, y, w: 9.1, h: 0.85, fontSize: 14 }));
});
card(s, M, 5.75, 12.13, 0.95, "ai card");
s.addText("AI tools (Claude, OpenAI models, ChatGPT) were used for coding, debugging, brainstorming and language editing, as declared per member in the report. Every number comes from code we ran; pretrained weights are public; no external data.",
  tb({ x: M + 0.25, y: 5.75, w: 11.6, h: 0.95, fontSize: 13.5, valign: "middle" }));
s.addNotes("Backup: Report Appendix A (contributions) and B (use of AI).");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();

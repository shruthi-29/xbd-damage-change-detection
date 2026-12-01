// Builds the Word version of the Team 11 progress report. The text mirrors
// reports/progress_report/progress_report.html, which is the source of the PDF;
// edit both together.
//
// Usage (from the repository root):
//   npm install docx@9.5.1
//   node scripts/build_report_docx.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType,
  AlignmentType, BorderStyle, ShadingType, LevelFormat, Footer, PageNumber, VerticalAlign, ExternalHyperlink,
} = require("docx");

const REPORT = process.argv[2] || path.join(__dirname, "..", "reports", "progress_report");
const PIPELINE_PNG = process.argv[3] || path.join(REPORT, "figures", "pipeline.png");  // Figure 1 (rendered from the HTML's SVG)
const OUT = process.argv[4] || path.join(REPORT, "DATA255_Team11_Progress_Report.docx");

const FONT = "Calibri";
const BODY = 19;      // half-points: 9.5 pt (matches the PDF's compact layout)
const SMALL = 16;     // 8 pt for tables and captions
const ACCENT = "1F4E79";
const MUTED = "555D66";
const RULE = "C9D3DE";
const SHADE = "EEF3F8";
const CONTENT_W = 10800; // 7.5 in at 0.5 in margins (DXA)

// ---------- inline markup: **bold**, *italic*, `code`, {post|text} {done|text} {plan|text} {ok|text}
const TAG = {
  done: { color: "1F4E79", fill: "E8EEF5" },
  post: { color: "A12626", fill: "FDE8E8" },
  plan: { color: "8A5A00", fill: "FFF4D6" },
};
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*.+?\*\*|\*[^*\s][^*]*?\*|`[^`]+`|\{(?:post|done|plan|ok)\|[^}]+\})/g;
  let last = 0, m;
  const push = (t, extra = {}) => t && out.push(new TextRun({ text: t, font: FONT, size: base.size || BODY, ...base, ...extra }));
  while ((m = re.exec(text))) {
    push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith("**")) push(tok.slice(2, -2), { bold: true });
    else if (tok.startsWith("`")) push(tok.slice(1, -1), { font: "Consolas", size: (base.size || BODY) - 2 });
    else if (tok.startsWith("{")) {
      const [, t] = tok.slice(1, -1).split("|");
      push(t);  // status labels (done/planned/post-hoc) are plain text
    } else push(tok.slice(1, -1), { italics: true });
    last = m.index + tok.length;
  }
  push(text.slice(last));
  return out;
}

const P = (text, opts = {}) => new Paragraph({ children: runs(text, opts.run), spacing: { before: 0, after: 50, line: 240 }, ...opts.para });
// A paragraph made of several bolded lead-ins kept as one block (mirrors the HTML paragraphs).
const PJ = (parts, opts = {}) => P(parts.join(" "), opts);
const bullet = (text) => new Paragraph({ children: runs(text), numbering: { reference: "bul", level: 0 }, spacing: { before: 0, after: 30, line: 240 } });
const H1 = (t) => new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 29, bold: true, color: ACCENT })], spacing: { before: 0, after: 40 }, keepNext: true });
const H2 = (t) => new Paragraph({
  children: [new TextRun({ text: t, font: FONT, size: 22, bold: true, color: ACCENT })],
  spacing: { before: 140, after: 60 }, keepNext: true,
  border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: ACCENT, space: 1 } },
});
const H3 = (t) => new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 20, bold: true, color: "24323F" })], spacing: { before: 80, after: 30 }, keepNext: true });
const caption = (text) => new Paragraph({ children: runs(text, { size: SMALL, color: MUTED }), spacing: { before: 30, after: 100, line: 240 } });

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figure(file, widthFrac, cap) {
  const { w, h } = pngSize(file);
  const width = Math.round(720 * widthFrac);       // 7.5 in at 96 px/in
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 60, after: 0 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width, height: Math.round(width * h / w) },
        altText: { title: path.basename(file), description: cap.replace(/\*\*/g, "").slice(0, 120), name: path.basename(file) } })],
    }),
    caption(cap),
  ];
}

// ---------- tables
const border = { style: BorderStyle.SINGLE, size: 4, color: RULE };
const borders = { top: border, bottom: border, left: border, right: border };
function cell(text, width, o = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    borders: o.topRule ? { ...borders, top: { style: BorderStyle.SINGLE, size: 10, color: "8AA0B6" } } : borders,
    shading: o.header ? { type: ShadingType.CLEAR, color: "auto", fill: SHADE } : undefined,
    margins: { top: 25, bottom: 25, left: 70, right: 70 },
    verticalAlign: o.vcenter ? VerticalAlign.CENTER : VerticalAlign.TOP,
    columnSpan: o.colSpan, rowSpan: o.rowSpan,
    children: [new Paragraph({
      alignment: o.right ? AlignmentType.RIGHT : o.center ? AlignmentType.CENTER : AlignmentType.LEFT,
      spacing: { before: 0, after: 0, line: 228 },
      children: runs(text, { size: SMALL, bold: o.header || undefined, italics: o.muted || undefined, color: o.muted ? MUTED : undefined }),
    })],
  });
}
// rows: array of arrays of strings; first row is the header. rightCols: set of column indexes to right-align.
function table(widths, rows, rightCols = new Set()) {
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, i) => new TableRow({
      tableHeader: i === 0, cantSplit: true,
      children: r.map((t, j) => cell(t, widths[j], { header: i === 0, right: rightCols.has(j) })),
    })),
  });
}
const gap = () => new Paragraph({ children: [new TextRun({ text: "", size: 8 })], spacing: { before: 0, after: 0, line: 100, lineRule: "exact" } });

// ---------- content
const body = [];
body.push(H1("Uncertainty-Aware Change Detection for Building-Damage Assessment Across Unseen Disasters"));
body.push(P("**Progress Report — Team 11**  |  Akashkumar Senthilkumar, Denisha Tank, Kavan Siddesh, Shruthi Thirukumaran  |  DATA 255  |  Building-level damage classification from paired pre/post satellite crops (xBD)",
  { run: { color: MUTED, size: 18 }, para: { spacing: { after: 60 } } }));

body.push(H2("1. Updated Scope and Methods"));
body.push(P("**Research question (unchanged).** Does explicitly modelling visual change between pre- and post-disaster building crops improve damage classification and prediction reliability on disaster events unseen during training? **H1:** a Siamese change-aware model achieves higher macro-F1 and lower ordinal severity error than a post-only model and a simple pre/post fusion model. **H2:** uncertainty identifies difficult or corrupted cases; abstaining on the least certain predictions improves accepted accuracy and reveals calibration differences across events. **Status:** pipeline complete; 5 models × 3 seeds trained; team investigation {ok|complete (main run)}; post-hoc follow-ups below."));
body.push(table([4536, 6264], [
  ["Change since the approved proposal", "Reason"],
  ["Building count corrected to **159,794** four-class buildings (162,787 post-disaster polygons; 2,993 un-classified excluded), not 325,574.", "The proposal smoke test parsed pre and post JSON files, counting each building twice."],
  ["Event split chosen by a deterministic **label-count rule** (every class ≥ 100 buildings in each split; building shares closest to 70/15/15): 6 / 2 / 2 events.", "A random event shuffle could leave a split missing some classes, so macro-F1 would average different classes per split. The rule uses labels only."],
  ["Added a fifth model, [pre, post, |post−pre|], for the feature-difference ablation.", "Adds only the difference term (head input 1,024 → 1,536 features; +0.13 M parameters)."],
  ["MC dropout applied to the classifier head only (backbone features computed once per batch).", "ResNet-18 has no internal dropout; head-only sampling keeps 50 passes affordable. Stated as a limitation."],
  ["Robustness: optional contrast and haze added; noise not yet added.", "Cheap once the corruption pipeline existed."],
  ["Two **post-hoc** follow-ups after the test evaluation: A (validation-fitted temperature scaling [12], class offsets, seed ensembles; no retraining) and B (retraining with per-view photometric augmentation, random erasing and an ordinal loss term).", "To diagnose low held-out performance; exploratory and reported separately (§2). B changes several components at once, so it is a recipe comparison, not a loss ablation."],
  ["New experiments: leave-one-event-out (LOEO) on the development events (E12) and size/padding strata (E10).", "One event (Harvey) is 97% of the test set; conclusions need more held-out events."],
]));
body.push(gap());
body.push(H3("Implemented methods (shared crops, optimiser, budget, split and checkpoint rule; parameters in Table 1)"));
[
  "**Input:** pre and post crops centred on the building's annotation centre in each image, with a common side = 1.5 × the longer side of the post-polygon bounding box, clamped to [32, 384] px; resized to **128 × 128**, ImageNet normalisation. The centres coincide within 1 px for 97.9% of buildings (max 21 px); image registration accuracy was not measured.",
  "**Reference baseline:** small CNN trained from scratch on the post crop (3 conv blocks 32/64/128 ch + BN + ReLU, global pooling, dropout 0.3, linear). **Strong baseline:** ImageNet-pretrained ResNet-18 [7,8] on the post crop; head 512→256→4, dropout 0.3. **Fusion baseline:** shared-weight ResNet-18 on both crops, features [pre, post].",
  "**Team investigation:** shared-weight Siamese ResNet-18 with [post, |post − pre|]; ablation [pre, post, |post − pre|], motivated by explicit-change and fusion designs [1,2]; MC dropout [11] (50 passes) with validation-chosen abstention at 80% coverage.",
  "**Training:** AdamW (lr 1e-4, weight decay 1e-4), batch 64, 12 epochs, fp16 mixed precision, class-weighted cross-entropy (inverse frequency), checkpoint = best validation macro-F1. Augmentation (training only; §2): horizontal/vertical flips, 90° rotations, brightness × U(0.85, 1.15). Seeds 42, 123, 2026.",
].forEach((t) => body.push(bullet(t)));
body.push(...figure(PIPELINE_PNG, 0.96, "**Figure 1.** Pipeline. Split frozen before training; validation drives every selection; test events scored once for the main run, then disclosed post-hoc follow-ups (A, B)."));
body.push(table([3888, 6912], [
  ["Reused (cited)", "Written or modified by the team"],
  ["xBD/xView2 data [4,5]; torchvision ResNet-18 + ImageNet weights [7,8]; PyTorch [9] (AdamW, AMP, CrossEntropyLoss); scikit-learn [10] (precision/recall, QWK, AUROC); NumPy, pandas, SciPy, Pillow, matplotlib.", "Annotation parser and building index; split rule and leakage checks; crop cache; paired dataset and augmentation; small CNN and Siamese fusion heads; training loop; macro-F1, MAE and ECE code; scene bootstrap; head-only MC dropout and risk–coverage; corruption suite; follow-ups A and B."],
]));
body.push(gap());
body.push(H2("2. Data and Evaluation Protocol"));
body.push(table([1000, 3500, 700, 1500, 1000, 1000, 1000, 1100], [
  ["Split", "Events", "Scenes", "Buildings", "No damage", "Minor", "Major", "Destroyed"],
  ["Train", "florence, michael, mexico-eq., midwest-flooding, palu-tsunami, santa-rosa-fire", "1,327", "113,131 (70.8%)", "83.3%", "5.0%", "3.5%", "8.2%"],
  ["Validation", "hurricane-matthew, socal-fire", "600", "23,256 (14.6%)", "48.0%", "28.5%", "8.6%", "14.9%"],
  ["Test", "hurricane-harvey (22,725), guatemala-volcano (682)", "314", "23,407 (14.6%)", "51.5%", "11.4%", "35.2%", "1.8%"],
], new Set([2, 3, 4, 5, 6, 7])));
body.push(gap());
[
  "**Splits and leakage.** Split by disaster event (all buildings and scenes of an event in one partition), frozen to `event_split.json` before any training. Verified: **0** events, **0** scenes and **0** building IDs shared between any two splits. Class weights come from the training split only.",
  "**Preprocessing rationale.** Polygon-sized crops make small and large buildings fill a similar fraction of the input; 1.5× context keeps nearby debris, water and burn scars; a common side aligns the two views for differencing; 128 px keeps the cache to 14.6 GB and a run to ~25 min. Geometric augmentation suits overhead imagery (no canonical orientation) and is identical for both views, so it cannot create a spurious \"change\".",
  "**Data-quality findings.** (i) Imbalance: no-damage is 83% of training buildings. (ii) Label shift: major damage is 3.5% of training but 35.2% of test. (iii) 32,906 buildings (20.6%) hit the 32-px minimum crop; 2,796 have a longest side under 10 px. (iv) 24,562 crops (15.4%) extend past the 1024-px image border and are black-padded (Fig. 4h). (v) No duplicate building IDs. (vi) Guatemala has only 9 minor and 9 major buildings, so its per-class numbers are unreliable.",
  "**Metrics.** **Primary: macro-F1** (unweighted mean of per-class F1 over the classes present in the true labels, per run over all buildings of a split), chosen because no-damage dominates. Every full split, test event, test bootstrap resample, E10 stratum and E12 fold has all four classes; subsets missing a class (e.g. 58 Guatemala buildings in the robustness subset) are not compared as four-class scores. Secondary: per-class recall, severity MAE (labels 0–3), ECE (15 equal-width bins), risk–coverage (AURC); supplementary: balanced accuracy, QWK, per-event results, parameters, latency. Aggregation: mean ± SD over 3 seeds (t-based 95% CI); within-run 95% CIs from 1,000 bootstrap resamples of *scenes* (buildings in a scene are correlated), shared across models so comparisons are paired.",
  "**Validation vs test.** Validation alone selected checkpoints, the abstention threshold and follow-up A's temperatures and offsets; hyperparameters are fixed defaults (no search). **The test set has been evaluated** once for the main run, after all choices were fixed. Follow-ups A and B were decided *after* that evaluation and also scored on the test events, so they are labelled post-hoc and exploratory. **The test events are now frozen;** new experiments use LOEO on the 8 development events. In E12, 15% of scenes from each remaining development event form the inner validation set (one seed per fold); the held-out event is excluded from training and checkpoint selection.",
].forEach((t) => body.push(bullet(t)));
body.push(H2("3. Baseline and Preliminary Results"));
{
  const W = [3530, 1150, 600, 600, 650, 1150, 620, 850, 750, 900];
  const H = (t, w, o = {}) => cell(t, w, { header: true, vcenter: true, ...o });
  const head1 = new TableRow({ tableHeader: true, cantSplit: true, children: [
    H("Method (3 seeds each)", W[0], { rowSpan: 2 }),
    H("Validation (mean; SD for macro-F1)", W[1] + W[2] + W[3] + W[4], { colSpan: 4, center: true }),
    H("Test (main-run evaluation)", W[5] + W[6], { colSpan: 2, center: true }),
    H("Trainable params", W[7], { rowSpan: 2, right: true }),
    H("Train min/run", W[8], { rowSpan: 2, right: true }),
    H("Inference ms/bldg", W[9], { rowSpan: 2, right: true }),
  ] });
  const head2 = new TableRow({ tableHeader: true, cantSplit: true, children:
    ["Macro-F1", "MAE ↓", "ECE ↓", "Bal. acc", "Macro-F1", "MAE ↓"].map((t, k) => H(t, W[k + 1], { right: true })) });
  const data = [
    ["Small CNN, post only (reference)", "0.322 ± 0.030", "1.020", "0.091", "0.329", "0.216 ± 0.021", "1.023", "94 k", "22.5", "0.21"],
    ["ResNet-18, post only (strong baseline)", "0.435 ± 0.006", "0.636", "0.187", "0.448", "0.221 ± 0.014", "0.908", "11.31 M", "24.7", "0.035"],
    ["ResNet-18 pair, [pre, post] (fusion)", "0.446 ± 0.009", "0.653", "0.113", "0.473", "0.236 ± 0.008", "0.883", "11.44 M", "27.0", "0.047"],
    ["**Team: Siamese [post, |post−pre|]**", "**0.459 ± 0.004**", "**0.589**", "0.160", "0.467", "0.230 ± 0.005", "0.877", "11.44 M", "27.0", "0.046"],
    ["Ablation: [pre, post, |post−pre|]", "0.449 ± 0.013", "0.596", "0.154", "0.463", "0.240 ± 0.005", "0.866", "11.57 M", "27.1", "0.044"],
  ].map((r) => new TableRow({ cantSplit: true, children: r.map((t, j) => cell(t, W[j], { right: j > 0 })) }));
  const triv = (r, top) => new TableRow({ cantSplit: true, children: [
    ...r.map((t, j) => cell(t, W[j], { right: j > 0, muted: true, topRule: top })),
    cell("—", W[7] + W[8] + W[9], { colSpan: 3, muted: true, topRule: top }),
  ] });
  body.push(new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: W, rows: [
    head1, head2, ...data,
    triv(["Always \"no damage\" (trivial)", "0.162", "0.905", "—", "0.250", "0.170", "0.873"], true),
    triv(["Random in training-class proportions", "0.216", "1.009", "—", "—", "0.200", "0.985"], false),
  ] }));
}
body.push(caption("**Table 1.** Validation numbers come from checkpoints selected on validation, so they are optimistic. Inference = batched GPU fp16 forward pass (small-CNN timing is dominated by fixed overhead). All runs share budget, resolution and pretraining except the scratch-CNN reference."));
body.push(P("**Results and what they support** (test events; paired scene bootstrap per seed; no conclusion from a single seed):", { para: { spacing: { before: 0, after: 20, line: 240 } } }));
[
  "**H1 is mixed; as stated, it is not supported.** Post-only → team model: Δ macro-F1 +0.009 (CI > 0 in 2/3 seeds), Δ MAE −0.031 (2/3). [pre, post] → team model: Δ −0.006 (0/3), so the team model does not beat concatenation (0.230 vs 0.236). Adding |diff| to [pre, post]: Δ macro-F1 +0.004 (0/3) but Δ MAE −0.017 (3/3).",
  "**H2 has limited support.** MC dropout barely differs from softmax (ECE 0.391 vs 0.397, AURC 0.441 vs 0.442, error-detection AUROC 0.565 for both). The validation threshold for 80% coverage accepted 95% of test buildings (accuracy 0.507 vs 0.498). Calibration differs by event (ECE 0.07 Guatemala vs 0.41 Harvey).",
  "**Generalisation is the main limitation.** Harvey is 97.1% of test buildings (team: Harvey 0.226, Guatemala 0.316). An equal-event mean reverses the ranking (post-only 0.289 vs team 0.271), but Guatemala's minor and major counts are tiny (§2, vi). **Beyond the test events** (E12): the team model beats post-only on 6 of 8 held-out development events (per-fold CI above 0 in 3, below 0 in none; mean Δ +0.011, 95% CI −0.004 to +0.025).",
  "**Robustness** (team model, 2,048-building test subset, macro-F1): clean 0.243, blur 0.229, brightness 0.247, contrast 0.224, haze 0.213, masked 0.188.",
  "{post|post-hoc} **A:** temperature scaling roughly halved ECE (0.397 → 0.231) without changing predictions; offsets and ensembles moved macro-F1 by ≤ 0.006. **B** (combined recipe; no single component isolated): validation macro-F1 +0.02–0.03 for the ResNets, but test unchanged (0.226–0.232) and the pairing advantage gone (Δ −0.001, 0/3 seeds).",
].forEach((t) => body.push(bullet(t)));
body.push(P("**Pipeline correctness checks.** (1) **Initial loss** of the five untrained models: 1.36–1.46 vs ln 4 = 1.386. (2) **Tiny-batch overfit** (64 training buildings, 16 per class, team model): loss 1.36 → 0.0008 in 150 steps, 100% training accuracy. (3) **Tensors and labels:** batches [64, 3, 128, 128] float32; cache uint8 in [0, 255]; labels in {0, …, 3}; pre and post differ (mean |Δ| = 0.46). (4) **Metrics:** macro-F1 and MAE equal scikit-learn's on all 30 run/split pairs (max difference 0.0); ECE matches an independent implementation. (5) **Reproduction:** reloading the 15 checkpoints reproduces the logged test metrics. (6) An end-to-end smoke test on capped subsets preceded the full run.", { para: { keepLines: true } }));
body.push(...figure(path.join(REPORT, "figures", "curves.png"), 0.62, "**Figure 2.** Training loss falls smoothly for all seeds, but validation macro-F1 oscillates by about ±0.03 between epochs with no clear trend after epoch 2 (selected epochs 2–11). Falling loss without better validation F1 suggests overfitting to the training events; checkpoint selection is noisy, hence 3 seeds."));
body.push(H2("4. Initial Error Analysis"));
body.push(...figure(path.join(REPORT, "figures", "confusion.png"), 0.74, "**Figure 3.** Row-normalised confusion matrices (counts in brackets) for the team model, seed 42. On Harvey, 95% of minor and 94% of major buildings are predicted \"none\"; on validation the same model recovers 65% of destroyed buildings."));
body.push(...figure(path.join(REPORT, "figures", "examples.png"), 0.82, "**Figure 4.** Eight annotated pre/post pairs (team model, seed 42), sampled at random (seed 0) from each outcome group; confidence in brackets. Failures (e)–(g): Harvey buildings labelled damaged but predicted none at 0.97–1.00, two with intact-looking roofs; (h): a black-padded edge crop."));
body.push(P("**Beyond the headline metric.** Only 28.5% of the team model's test errors are between adjacent severity levels; most are major → none (2 levels). Errors are almost as confident as correct predictions (0.88 vs 0.91), hence the weak error-detection AUROC. On Harvey the model predicts major for 1.4% of buildings (seed 42), while 36% are major."));
body.push(H3("Candidate failure modes"));
body.push(table([1650, 2600, 2600, 3950], [
  ["Failure mode", "Hypothesis", "Test", "Finding"],
  ["**F1.** Damage not visible from overhead (flooding)", "Many Harvey labels describe water damage invisible in RGB nadir imagery (Fig. 4e–f: intact roofs).", "E11 (descriptive): two members blindly rate 100 random Harvey minor/major pairs for visible damage (inter-rater agreement); compare recall on visible vs not-visible subsets.", "Planned. Low recall on visibly damaged buildings would mean a model failure, not a label problem."],
  ["**F2.** Label-prior shift with class imbalance", "The model reproduces the training prior on a test set with ten times the major share (§2, ii).", "E12: major-damage recall vs class-mix gap per held-out event.", "*Not supported* (Spearman ρ −0.43 post-only, −0.14 team; p ≥ 0.29). Validation-fitted class offsets (A) do not transfer."],
  ["**F3.** Event-specific appearance instead of change cues", "Fig. 4g: a clear structural change is predicted \"none\" at 0.97.", "E12: do held-out floods (florence, midwest-flooding) collapse while other events do not?", "*Partly.* The team model is worse than post-only only on the flood folds (Δ macro-F1 −0.010, −0.001). Florence repeats the Harvey pattern (major recall ≤ 0.08), midwest-flooding does not (0.70), and major recall is also low on Matthew (≤ 0.11); cf. the location gap in [3] vs same-event scores [6]."],
  ["**F4.** Tiny and border-padded crops", "20.6% of buildings are at the minimum crop and 15.4% are padded (Fig. 4h).", "E10: validation macro-F1 by size quartile and padding.", "*Not a general effect.* Pooled, the smallest and padded crops score lower (12/12 ResNet runs), but small buildings score higher within hurricane-matthew and padding barely matters within socal-fire; the pooled gaps mostly reflect event and class mix."],
]));
body.push(gap());
body.push(H2("5. Remaining Experiments, Risks, and Revised Plan"));
body.push(table([800, 4400, 3700, 1900], [
  ["ID", "Experiment", "Question answered", "Status"],
  ["E1", "Main comparison: post-only vs [pre, post] vs [post, |diff|] (+ scratch CNN reference)", "H1 on unseen events", "{done|done, 3 seeds}"],
  ["E2", "Representation ablation: concat vs |diff| fusion", "Is |diff| better than concatenation?", "{done|done}"],
  ["E3", "Feature-difference ablation: [pre, post] vs [pre, post, |diff|]", "Does adding |diff| help?", "{done|done}"],
  ["E4", "Uncertainty ablation: softmax vs MC dropout; validation-chosen abstention", "H2: does uncertainty flag errors and aid abstention?", "{done|done}"],
  ["E5–E7", "Per-event generalisation; 5 corruptions with uncertainty; params/latency/train time", "Robustness, generalisation, cost trade-off", "{done|done}"],
  ["E8/E9", "A: temperature, offsets, ensembles · B: combined-recipe retrain", "Can calibration or a new recipe fix held-out failure? (exploratory)", "{post|done, post-hoc}"],
  ["E10", "Size and padding strata (validation, main-run checkpoints)", "F4", "{done|done: not supported}"],
  ["E11", "Blind visibility audit of Harvey damaged pairs (F1)", "F1", "{plan|planned}"],
  ["E12", "LOEO over 8 development events: post-only vs team", "F2, F3; H1 beyond one test event", "{done|done: H1 mixed}"],
  ["E13", "Fresh clone and environment: smoke test + one full seed (all 5 models)", "Reproducible from the documented code?", "{done|done: Δ = 0, identical weights}"],
  ["CR", "Cross-member reproduction: Kavan re-evaluates the post-only checkpoints", "Reproducible by a non-author?", "{plan|planned}"],
]));
body.push(gap());
body.push(P("**Variability.** All trained comparisons use 3 seeds (mean, SD, t-based CI, per-seed paired bootstrap); seeds measure training variability, not generalisation across disasters. E12 used one seed per fold; the 8 folds supply variability across events (proposed alternative for instructor review). **Compute.** 1 × RTX 4090 (24 GB), Ryzen 9 7950X, 128 GB RAM. Used: main run 6.4 GPU-h (6.7 h with evaluation); follow-up B 6.5 GPU-h (6.7 h); follow-up A < 10 min; E13 2.1 h; E12 6.1 GPU-h (16 runs); E10 5 min. Cumulative ≈ 21 GPU-h (proposal: 22–45). Remaining: E11 (manual, no GPU) and CR (evaluation only, no training)."));
body.push(table([3672, 7128], [
  ["Risk", "Mitigation / fallback"],
  ["R1. Conclusions rest on one test event (Harvey = 97% of test).", "E12 LOEO on 8 held-out development events (done; §3–4)."],
  ["R2. Test-set reuse after post-hoc follow-ups.", "Test frozen (§2); A and B labelled post-hoc."],
  ["R3. Flood labels invisible in RGB make H1 untestable on Harvey.", "E11 audit (descriptive); E12 flood folds (F3)."],
]));
body.push(gap());
body.push(P("**Timeline** (now week 5). Wk 5 (Nov 23–29): E1–E10, E12 and the **reproducibility checkpoint** (E13) done; this report ✔. Wk 6 (Nov 30–Dec 6): E11 and CR. Wk 7 (Dec 7–13): consolidate results; draft final report. Wk 8 (Dec 14–20): final report, presentation and **final submission**. **MVP vs stretch.** The MVP, the original stretch goals (Siamese uncertainty model, corruption robustness) and the new stretch goals E10 and E12 are complete; no scope reduction."));
body.push(H2("6. Team Status"));
body.push(table([2050, 4650, 2250, 1850], [
  ["Member", "Completed", "Next", "Reviewed by"],
  ["Denisha Tank", "Dataset audit, annotation parsing and building index, polygon crop cache, label-count event split and leakage checks.", "E11 audit.", "Kavan Siddesh"],
  ["Shruthi Thirukumaran", "Post-only and fusion baselines, training pipeline (class weights, AMP, config-checked checkpoints/resume), full 15-run training, follow-up B retraining, E10 and E12 runs, E13 reproducibility rerun.", "Final results tables and figures.", "Akashkumar Senthilkumar"],
  ["Kavan Siddesh", "Siamese change model, feature-difference ablation model, comparison/ablation analysis, ordinal loss term (B).", "Reproduction check; H1 write-up.", "Denisha Tank"],
  ["Akashkumar Senthilkumar", "MC dropout, calibration and risk–coverage, corruption suite, metrics and scene bootstrap, follow-up A.", "E11 audit.", "Shruthi Thirukumaran"],
]));
body.push(gap());

// References on a new page
const refs = [
  "[1] N. Kaur, C.-C. Lee, A. Mostafavi, A. Mahdavi-Amiri, \"Large-scale Building Damage Assessment using a Novel Hierarchical Transformer Architecture on Satellite Images,\" arXiv:2208.02205, 2022.",
  "[2] M. Żarski, J. A. Miszczak, \"Multi-step Feature Fusion for Natural Disaster Damage Assessment on Satellite Images,\" arXiv:2410.21901, 2024.",
  "[3] S. Gerard, P. Borne-Pons, J. Sullivan, \"A Simple, Strong Baseline for Building Damage Detection on the xBD Dataset,\" arXiv:2401.17271, 2024.",
  "[4] R. Gupta et al., \"xBD: A Dataset for Assessing Building Damage from Satellite Imagery,\" arXiv:1911.09296, 2019. Dataset licence: CC BY-NC-SA 4.0.",
  "[5] DIUx-xView, \"xView2 Dataset and Challenge Resources,\" https://xview2.org/dataset; download page (Challenge training set, SHA1 b37a4ef4…714b, verified locally), https://xview2.org/download-links.",
  "[6] IBM, \"The xView2 AI Challenge,\" https://www.ibm.com/think/insights/the-xview2-ai-challenge (project inspiration).",
  "[7] K. He, X. Zhang, S. Ren, J. Sun, \"Deep Residual Learning for Image Recognition,\" CVPR, 2016.",
  "[8] J. Deng et al., \"ImageNet: A Large-Scale Hierarchical Image Database,\" CVPR, 2009; torchvision ResNet18_Weights.DEFAULT.",
  "[9] A. Paszke et al., \"PyTorch: An Imperative Style, High-Performance Deep Learning Library,\" NeurIPS, 2019.",
  "[10] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" JMLR 12, 2011.",
  "[11] Y. Gal, Z. Ghahramani, \"Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning,\" ICML, 2016.",
  "[12] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, \"On Calibration of Modern Neural Networks,\" ICML, 2017.",
];
const REF_URLS = {"1": "https://arxiv.org/abs/2208.02205", "2": "https://arxiv.org/abs/2410.21901", "3": "https://arxiv.org/abs/2401.17271", "4": "https://arxiv.org/abs/1911.09296", "5": "https://xview2.org/dataset", "6": "https://www.ibm.com/think/insights/the-xview2-ai-challenge", "7": "https://arxiv.org/abs/1512.03385", "8": "https://doi.org/10.1109/CVPR.2009.5206848", "9": "https://arxiv.org/abs/1912.01703", "10": "https://jmlr.org/papers/v12/pedregosa11a.html", "11": "https://arxiv.org/abs/1506.02142", "12": "https://arxiv.org/abs/1706.04599"};
// Reference text with the quoted title linked to REF_URLS[n] and bare URLs linked to themselves.
function refChildren(text) {
  const n = text.match(/^\[(\d+)\]/)[1];
  const base = { font: FONT, size: 17 };
  const link = (t, url) => new ExternalHyperlink({ link: url, children: [new TextRun({ ...base, text: t, color: ACCENT, underline: {} })] });
  const out = [];
  const re = /"([^"]+?)(,?)"|(https?:\/\/[^\s,;)]*[^\s,;).])/g;
  let last = 0, m, titled = false;
  while ((m = re.exec(text))) {
    if (m[1] !== undefined && titled) continue;
    out.push(new TextRun({ ...base, text: text.slice(last, m.index) }));
    if (m[1] !== undefined) {
      out.push(new TextRun({ ...base, text: "\"" }), link(m[1], REF_URLS[n]), new TextRun({ ...base, text: m[2] + "\"" }));
      titled = true;
    } else out.push(link(m[3], m[3]));
    last = m.index + m[0].length;
  }
  out.push(new TextRun({ ...base, text: text.slice(last) }));
  return out;
}
body.push(new Paragraph({
  children: [new TextRun({ text: "References", font: FONT, size: 22, bold: true, color: ACCENT })],
  spacing: { before: 0, after: 60 }, keepNext: true, pageBreakBefore: true,
  border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: ACCENT, space: 1 } },
}));
refs.forEach((r) => body.push(new Paragraph({
  children: refChildren(r), spacing: { before: 0, after: 30, line: 240 }, indent: { left: 360, hanging: 360 },
})));

body.push(new Paragraph({
  children: [new TextRun({ text: "Assistance Disclosure", font: FONT, size: 22, bold: true, color: ACCENT })],
  spacing: { before: 200, after: 60 }, keepNext: true,
  border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: ACCENT, space: 1 } },
}));
body.push(P("We used ChatGPT/Codex for coding assistance, debugging, organizing the repository and report, and editing for clarity. AI assistance included suggestions for code and report structure. Our team reviewed and tested the suggested code and checked technical claims against the implementation and experimental outputs before including them.", { run: { size: 17 } }));

const doc = new Document({
  creator: "Team 11",
  lastModifiedBy: "Team 11",
  title: "Team 11 Progress Report",
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 300, hanging: 200 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 720, bottom: 720, left: 720, right: 720, footer: 360 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: MUTED })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT, buf.length, "bytes"); });

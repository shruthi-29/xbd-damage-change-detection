// Builds the single-column Word version of the Team 11 final report.
// The text is a trimmed version of reports/final_report/final_report.tex (IEEE version);
// numbers must stay identical between the two.
//
// Usage (from the repository root):
//   npm install docx@9.5.1
//   node scripts/build_final_report_docx.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  BorderStyle, LevelFormat, Footer, PageNumber, HeadingLevel, ExternalHyperlink,
} = require("docx");

const DIR = path.join(__dirname, "..", "reports", "final_report");
const FIG = path.join(DIR, "figures");
const OUT = process.argv[2] || path.join(DIR, "DATA255_Team11_Final_Report.docx");

const FONT = "Calibri";
const BODY = 22;   // 11 pt
const SMALL = 17;  // 8.5 pt for tables
const CAP = 19;    // 9.5 pt captions
const W = 9360;    // 6.5 in text width (DXA)

// ---------- inline markup: **bold**, *italic*
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*.+?\*\*|\*[^*\s][^*]*?\*)/g;
  let last = 0, m;
  const push = (t, extra = {}) => t && out.push(new TextRun({ text: t, font: FONT, size: BODY, ...base, ...extra }));
  while ((m = re.exec(text))) {
    push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith("**")) push(tok.slice(2, -2), { bold: true });
    else push(tok.slice(1, -1), { italics: true });
    last = m.index + tok.length;
  }
  push(text.slice(last));
  return out;
}
const P = (text, o = {}) => new Paragraph({ children: runs(text, o.run), alignment: AlignmentType.JUSTIFIED,
  spacing: { before: 0, after: 100, line: 252 }, ...o.para });
const B = (text) => new Paragraph({ children: runs(text), numbering: { reference: "bul", level: 0 },
  alignment: AlignmentType.JUSTIFIED, spacing: { before: 0, after: 40, line: 252 } });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const caption = (text, keepNext = false) => new Paragraph({ children: runs(text, { size: CAP }), keepNext,
  alignment: AlignmentType.JUSTIFIED, spacing: { before: 40, after: 160, line: 240 } });

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figure(name, frac, cap) {
  const file = path.join(FIG, name);
  const { w, h } = pngSize(file);
  const width = Math.round(624 * frac); // 6.5 in at 96 px/in
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 80, after: 0 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width, height: Math.round(width * h / w) },
        altText: { title: name, description: cap.replace(/\*\*/g, "").slice(0, 150), name } })] }),
    caption(cap),
  ];
}

// ---------- tables (booktabs-like: rules above/below header and at the bottom)
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const RULE = (sz) => ({ style: BorderStyle.SINGLE, size: sz, color: "000000" });
function table(widths, rows, { right = new Set(), sepBefore = -1, italicFrom = 99 } = {}) {
  const n = rows.length;
  return new Table({
    width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
    alignment: AlignmentType.CENTER,
    rows: rows.map((r, i) => new TableRow({
      tableHeader: i === 0, cantSplit: true,
      children: r.map((t, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA },
        borders: {
          left: NONE, right: NONE,
          top: i === 0 ? RULE(10) : i === 1 ? RULE(5) : i === sepBefore ? RULE(4) : NONE,
          bottom: i === n - 1 ? RULE(10) : NONE,
        },
        margins: { top: 30, bottom: 30, left: 70, right: 70 },
        children: [new Paragraph({ alignment: right.has(j) ? AlignmentType.RIGHT : AlignmentType.LEFT,
          spacing: { before: 0, after: 0, line: 240 }, keepNext: i < n - 1,  // keep each table on one page
          children: runs(t, { size: SMALL, bold: i === 0 || undefined, italics: (i >= italicFrom && j === 0) || undefined }) })],
      })),
    })),
  });
}
const tableCaption = (text) => new Paragraph({ children: runs(text, { size: CAP }), keepNext: true,
  spacing: { before: 120, after: 60, line: 240 } });
const tableNote = (text) => new Paragraph({ children: runs(text, { size: 16 }), spacing: { before: 40, after: 160, line: 228 } });

// ---------- references (IEEE numbering, same order as the LaTeX version)
const REFS = [
  ["R. Gupta et al., ", "xBD: A dataset for assessing building damage from satellite imagery", ", arXiv:1911.09296, 2019.", "https://arxiv.org/abs/1911.09296"],
  ["DIUx-xView, ", "xView2 dataset and challenge resources", ". [Online]. Available: https://xview2.org/dataset", "https://xview2.org/dataset"],
  ["IBM, ", "The xView2 AI challenge", ". [Online]. Available: https://www.ibm.com/think/insights/the-xview2-ai-challenge", "https://www.ibm.com/think/insights/the-xview2-ai-challenge"],
  ["R. Caye Daudt, B. Le Saux, and A. Boulch, ", "Fully convolutional Siamese networks for change detection", ", in Proc. IEEE ICIP, 2018, pp. 4063–4067.", "https://arxiv.org/abs/1810.08462"],
  ["E. Weber and H. Kané, ", "Building disaster damage assessment in satellite imagery with multi-temporal fusion", ", arXiv:2004.05525, 2020.", "https://arxiv.org/abs/2004.05525"],
  ["N. Kaur, C.-C. Lee, A. Mostafavi, and A. Mahdavi-Amiri, ", "Large-scale building damage assessment using a novel hierarchical transformer architecture on satellite images", ", arXiv:2208.02205, 2022.", "https://arxiv.org/abs/2208.02205"],
  ["M. Żarski and J. A. Miszczak, ", "Multi-step feature fusion for natural disaster damage assessment on satellite images", ", arXiv:2410.21901, 2024.", "https://arxiv.org/abs/2410.21901"],
  ["S. Gerard, P. Borne-Pons, and J. Sullivan, ", "A simple, strong baseline for building damage detection on the xBD dataset", ", arXiv:2401.17271, 2024.", "https://arxiv.org/abs/2401.17271"],
  ["K. He, X. Zhang, S. Ren, and J. Sun, ", "Deep residual learning for image recognition", ", in Proc. IEEE CVPR, 2016, pp. 770–778.", "https://arxiv.org/abs/1512.03385"],
  ["J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, ", "ImageNet: A large-scale hierarchical image database", ", in Proc. IEEE CVPR, 2009, pp. 248–255.", "https://doi.org/10.1109/CVPR.2009.5206848"],
  ["Y. Gal and Z. Ghahramani, ", "Dropout as a Bayesian approximation: Representing model uncertainty in deep learning", ", in Proc. ICML, 2016, pp. 1050–1059.", "https://arxiv.org/abs/1506.02142"],
  ["C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, ", "On calibration of modern neural networks", ", in Proc. ICML, 2017, pp. 1321–1330.", "https://arxiv.org/abs/1706.04599"],
  ["Y. Ovadia et al., ", "Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift", ", in Proc. NeurIPS, 2019.", "https://arxiv.org/abs/1906.02530"],
  ["Y. Geifman and R. El-Yaniv, ", "Selective classification for deep neural networks", ", in Proc. NeurIPS, 2017.", "https://arxiv.org/abs/1705.08500"],
  ["D. Hendrycks and T. Dietterich, ", "Benchmarking neural network robustness to common corruptions and perturbations", ", in Proc. ICLR, 2019.", "https://arxiv.org/abs/1903.12261"],
  ["B. Lakshminarayanan, A. Pritzel, and C. Blundell, ", "Simple and scalable predictive uncertainty estimation using deep ensembles", ", in Proc. NeurIPS, 2017.", "https://arxiv.org/abs/1612.01474"],
  ["A. Paszke et al., ", "PyTorch: An imperative style, high-performance deep learning library", ", in Proc. NeurIPS, 2019.", "https://arxiv.org/abs/1912.01703"],
  ["F. Pedregosa et al., ", "Scikit-learn: Machine learning in Python", ", J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.", "https://jmlr.org/papers/v12/pedregosa11a.html"],
];
const refPara = ([authors, title, rest, url], i) => new Paragraph({
  indent: { left: 440, hanging: 440 }, spacing: { before: 0, after: 50, line: 240 },
  children: [
    new TextRun({ text: `[${i + 1}]\t${authors}“`, font: FONT, size: 19 }),
    new ExternalHyperlink({ link: url, children: [new TextRun({ text: title, font: FONT, size: 19, color: "1F4E79", underline: {} })] }),
    new TextRun({ text: `”${rest}`, font: FONT, size: 19 }),
  ],
  tabStops: [{ type: "left", position: 440 }],
});

// ---------- content
const D = "|post − pre|";
const body = [];
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 },
  children: [new TextRun({ text: "Does Change Modelling Help Building-Damage Classification on Unseen Disasters? A Controlled Study on xBD", font: FONT, size: 32, bold: true })] }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 0 },
  children: runs("Akashkumar Senthilkumar, Denisha Tank, Kavan Siddesh, Shruthi Thirukumaran") }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 240 },
  children: runs("DATA 255 Deep Learning Vision, Team 11 · San José State University", { size: 20, italics: true }) }));

body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("Abstract")] }));
body.push(P(`We ask whether explicitly modelling visual change between pre- and post-disaster building crops improves four-class damage classification on disaster events unseen in training, and whether Monte Carlo (MC) dropout identifies the predictions a model gets wrong. On the xBD dataset we compare a scratch CNN, a post-only ResNet-18, pre/post concatenation, a Siamese model using [post, ${D}] features and an ablation adding both, each over three seeds with an event-disjoint split frozen before training. On the held-out test events all models reach only 0.22–0.24 macro-F1; the change model beats post-only (+0.009) but not concatenation (−0.006). Leave-one-event-out evaluation over eight further events shows the same small advantage on six of eight events (+0.011, 95% CI −0.004 to +0.025), absent on floods. MC dropout barely differs from softmax confidence, and post-hoc calibration and a retrained recipe leave held-out macro-F1 unchanged. A blind audit by three team members found no visible damage on any of 100 randomly sampled flood-hurricane buildings labelled minor or major, so much of the test error reflects labels the imagery cannot show rather than a fixable model failure.`));

// 1
body.push(H1("1. Introduction and Research Question"));
body.push(P("Satellite imagery is often the first complete view of a disaster area, and building-level damage estimates help responders prioritise search, shelter and repair. A model is only useful if it works on the *next* disaster, not the ones it was trained on. Damage is defined by change, so a model that sees only the post-disaster image must infer damage from appearance, which may transfer poorly to a new event."));
body.push(P("**Research question.** Does explicitly modelling visual change between pre- and post-disaster building crops improve damage classification and prediction reliability on disaster events unseen during training?"));
body.push(B("**H1:** a Siamese change-aware model achieves higher macro-F1 and lower ordinal severity error than a post-only model and a simple pre/post fusion model on held-out events."));
body.push(B("**H2:** predictive uncertainty identifies difficult or corrupted cases, so abstaining on the least certain predictions improves accepted accuracy and exposes calibration differences between events."));
body.push(P("**Success criteria.** H1 is supported if the change model's macro-F1 gain over both baselines has a paired 95% bootstrap CI above zero in at least two of three seeds. H2 is supported if MC dropout improves error-detection AUROC or the area under the risk–coverage curve (AURC) over softmax confidence, and the validation-chosen abstention threshold carries over to the test events.", { para: { spacing: { before: 60, after: 100, line: 252 } } }));
body.push(P("**Contributions.** A controlled five-model comparison under one protocol; evaluation on held-out events only, including leave-one-event-out after the test events were frozen; a diagnosis of the main test failure with a blind visibility audit; and a reproducibility package checked by a team member who did not write the models."));

// 2
body.push(H1("2. Related Work"));
body.push(P("xBD [1] provides pre- and post-disaster satellite image pairs from 19 disasters with over 850,000 building polygons labelled on a four-level damage scale, and underlies the xView2 challenge [2], [3]. Fully convolutional Siamese networks for change detection [4] encode both images with shared weights and combine features by concatenation or by their absolute difference; we adapt the difference variant to building-level classification. On xBD, multi-temporal fusion combines pre- and post-disaster features from a shared backbone [5], and later work fuses the two views at several scales with a hierarchical transformer [6] or multi-step feature fusion [7]. These models are larger than ours and are mostly tested on images from the training disasters; we fix the backbone (ResNet-18 [9] with ImageNet weights [10]) and vary only the fusion, so differences are attributable to it."));
body.push(P("Gerard et al. [8] show that a simple, strong xBD baseline loses much of its performance when the test location or disaster is absent from training, which motivates our event-held-out evaluation and per-event reporting. MC dropout [11] approximates model uncertainty; temperature scaling corrects over-confidence on in-distribution data [12], but uncertainty quality degrades under dataset shift [13]. We evaluate abstention with risk–coverage curves [14] and robustness with image corruptions [15]."));

// 3
body.push(H1("3. Dataset and Evaluation Protocol"));
body.push(P("**Data.** We use the xView2 Challenge training set (SHA1 b37a4ef4…714b; CC BY-NC-SA 4.0) [1], [2]: 2,799 pre/post 1024 px RGB image pairs from 10 events. Of 162,787 post-disaster building polygons we exclude 2,993 marked un-classified, leaving **159,794** buildings; a dataset card in the repository documents the audit."));
body.push(P("**Event-disjoint split.** All buildings and scenes of an event go to one split. Events were assigned by a deterministic rule that uses labels only (every class has at least 100 buildings per split; building shares closest to 70/15/15), and the split was frozen before any training. No event, scene or building ID is shared between splits, and class weights use training data only (Table 1)."));
body.push(tableCaption("**Table 1.** Event-disjoint split and class distribution."));
body.push(table([900, 3660, 1200, 900, 900, 900, 900], [
  ["Split", "Events", "Buildings", "None", "Minor", "Major", "Destr."],
  ["Train", "florence, michael, mexico-eq., midwest-flooding, palu-tsunami, santa-rosa-fire", "113,131", "83.3%", "5.0%", "3.5%", "8.2%"],
  ["Val.", "hurricane-matthew, socal-fire", "23,256", "48.0%", "28.5%", "8.6%", "14.9%"],
  ["Test", "hurricane-harvey (22,725), guatemala-volcano (682)", "23,407", "51.5%", "11.4%", "35.2%", "1.8%"],
], { right: new Set([2, 3, 4, 5, 6]) }));
body.push(new Paragraph({ children: [], spacing: { before: 0, after: 80, line: 240 } }));
body.push(P("**Data-quality findings.** (i) No-damage is 83% of training buildings. (ii) Major damage is 3.5% of training but 35.2% of test buildings, almost all from Harvey. (iii) 20.6% of buildings hit the 32 px minimum crop and 15.4% of crops extend past the image border and are black-padded. (iv) Guatemala has only 9 minor and 9 major buildings. (v) Pre and post annotation centres agree within 1 px for 97.9% of buildings, but image registration was not measured."));
body.push(P("**Metrics.** The primary metric, fixed before the main runs, is **macro-F1** over the four classes, because no-damage dominates. Secondary metrics are per-class recall, ordinal severity MAE (labels 0–3), expected calibration error (ECE, 15 bins), AURC and error-detection AUROC, plus parameters, training time and latency. Trained comparisons use seeds 42, 123 and 2026 (mean ± SD); within a run, 95% CIs come from 1,000 bootstrap resamples of *scenes*, shared across models so that differences are paired."));
body.push(P("**Validation and test.** Validation alone selected checkpoints, the abstention threshold and all post-hoc parameters; other hyperparameters are fixed defaults. The test events were scored once for the main run after every choice was fixed. Follow-ups A and B were decided afterwards and are labelled post-hoc. The test events were then frozen: later experiments use leave-one-event-out (LOEO) on the eight development events, with 15% of each remaining event's scenes as inner validation. ImageNet contains no xBD imagery."));

// 4
body.push(H1("4. Methods"));
body.push(...figure("pipeline.png", 1.0, "**Figure 1.** Pipeline. The split is frozen before training, validation drives every selection, and the test events are scored once for the main run; post-hoc follow-ups and later analyses are labelled as such."));
body.push(P("**Input.** Pre and post crops are centred on the building's annotation centre with a common side of 1.5× the longer side of the post-polygon bounding box, clamped to [32, 384] px, then resized to 128 × 128 and ImageNet-normalised. The margin keeps nearby debris, water or burn scars, and the common side aligns the two views for differencing. Crops are cached once (14.6 GB)."));
body.push(P("**Models** (Figure 2):", { para: { keepNext: true, spacing: { before: 0, after: 40, line: 252 } } }));
body.push(B("*Reference baseline:* a small CNN trained from scratch on the post crop (three conv blocks with 32/64/128 channels, global pooling, dropout 0.3; 94 k parameters)."));
body.push(B("*Strong baseline:* ImageNet-pretrained ResNet-18 on the post crop, with a 512→256→4 head and dropout 0.3."));
body.push(B("*Fusion baseline:* a shared-weight ResNet-18 on both crops; head input [pre, post]."));
body.push(B(`*Team model:* the same backbone with head input [post, ${D}], following the difference design of [4].`));
body.push(B(`*Feature-difference ablation:* [pre, post, ${D}], adding only the difference term (+0.13 M parameters).`));
body.push(P("The fusion baseline and the team model have identical parameter counts, so comparing them isolates how the two views are represented.", { para: { spacing: { before: 60, after: 100, line: 252 } } }));
body.push(...figure("architecture.png", 0.72, "**Figure 2.** Paired models. A shared ImageNet-pretrained ResNet-18 encodes both crops; the variants differ only in the fused feature vector, where |Δ| = |f_post − f_pre|. Post-only models use f_post alone."));
body.push(P("**Uncertainty and robustness.** MC dropout [11] samples the head's dropout 50 times; ResNet-18 has no internal dropout, so backbone features are computed once. We compare softmax maximum probability with the MC mean probability, predictive entropy and mutual information. The abstention threshold keeps 80% of *validation* buildings and is applied unchanged to the test events. Robustness uses five corruptions (blur, brightness, contrast, haze, masked patch) on a fixed 2,048-building test subset."));
body.push(P("**Implementation.** The team wrote the annotation parser, split rule and leakage checks, crop cache, paired dataset and augmentation, model heads, training loop, metric code, scene bootstrap, MC dropout and risk–coverage analysis, and corruption suite. We reuse torchvision's ResNet-18 and ImageNet weights, PyTorch [17] and scikit-learn [18] for reference metric implementations."));

// 5
body.push(H1("5. Experimental Setup"));
body.push(P("All models train with AdamW (learning rate 1e-4, weight decay 1e-4), batch size 64, 12 epochs, fp16 mixed precision and class-weighted cross-entropy; the checkpoint with the best validation macro-F1 is kept. The learning rate is constant, with no schedule or warm-up. These are common fine-tuning settings for an ImageNet-pretrained ResNet and were not tuned; batch 64 and 12 epochs keep a run under 30 minutes, so the 15 main runs take 6.4 GPU-hours. Validation macro-F1 stops improving after about epoch 2, so we did not train longer. Augmentation (flips, 90° rotations, brightness × U(0.85, 1.15)) is identical for both views, so it cannot create a spurious change. All models share budget, resolution, split and checkpoint rule; only the scratch CNN lacks pretraining."));
body.push(P("**Pipeline checks.** Initial losses are 1.36–1.46 against ln 4 = 1.386; the team model overfits a 64-building batch (loss 1.36 → 0.0008 in 150 steps); our macro-F1 and MAE equal scikit-learn's on all 30 run/split pairs; and reloading the 15 checkpoints reproduces the logged metrics."));
body.push(P("**Experiments.** E1–E3: main comparison and two ablations (five models × three seeds). E4: uncertainty scores. E5–E7: per-event results, corruptions and cost. E8/E9: post-hoc follow-ups A and B. E10: size and padding strata. E11: visibility audit. E12: LOEO (post-only vs team model, one seed per fold). E13: fresh-environment reproduction."));
body.push(P("**Hardware and software.** One NVIDIA RTX 4090 (24 GB), AMD Ryzen 9 7950X, 128 GB RAM; Python 3.13.3, PyTorch 2.11.0 with CUDA 12.8, torchvision 0.26.0. A run takes 22–27 minutes; all experiments used about 21 GPU-hours."));

// 6
body.push(H1("6. Results and Controlled Comparisons or Ablations"));
body.push(tableCaption("**Table 2.** Main comparison (mean over 3 seeds; ± SD for macro-F1). Validation numbers come from validation-selected checkpoints and are optimistic."));
body.push(table([2300, 1180, 620, 600, 600, 1180, 620, 800, 600, 860], [
  ["Model", "Val. macro-F1", "Val. MAE↓", "Val. ECE↓", "Val. bal. acc.", "Test macro-F1", "Test MAE↓", "Params", "Train min", "ms / bldg"],
  ["Small CNN, post (reference)", "0.322 ± 0.030", "1.020", "0.091", "0.329", "0.216 ± 0.021", "1.023", "94 k", "22.5", "0.21"],
  ["ResNet-18, post (strong baseline)", "0.435 ± 0.006", "0.636", "0.187", "0.448", "0.221 ± 0.014", "0.908", "11.31 M", "24.7", "0.035"],
  ["ResNet-18 pair, [pre, post] (fusion)", "0.446 ± 0.009", "0.653", "0.113", "0.473", "0.236 ± 0.008", "0.883", "11.44 M", "27.0", "0.047"],
  ["**Team: Siamese [post, |Δ|]**", "**0.459 ± 0.004**", "**0.589**", "0.160", "0.467", "0.230 ± 0.005", "0.877", "11.44 M", "27.0", "0.046"],
  ["Ablation: [pre, post, |Δ|]", "0.449 ± 0.013", "0.596", "0.154", "0.463", "0.240 ± 0.005", "0.866", "11.57 M", "27.1", "0.044"],
  ["Always “no damage”", "0.162", "0.905", "–", "0.250", "0.170", "0.873", "–", "–", "–"],
  ["Random, training class mix", "0.216", "1.009", "–", "–", "0.200", "0.985", "–", "–", "–"],
], { right: new Set([1, 2, 3, 4, 5, 6, 7, 8, 9]), sepBefore: 6, italicFrom: 6 }));
body.push(tableNote("Inference timing (seed-42 checkpoints): one batch of 64 test buildings already on the GPU, fp16, 5 warm-up passes, CUDA synchronisation before and after the timed loop, mean of 20 forward passes divided by 64; data loading, preprocessing and host-to-device transfer are excluded (the small CNN's time is dominated by fixed overhead). All models share budget, resolution, split and checkpoint rule."));
body.push(P("**Main comparison.** On validation the team model has the best macro-F1 and MAE. On the test events every model collapses to 0.22–0.24 macro-F1, barely above guessing in training proportions (0.200), and concatenation and the ablation score highest. The scratch CNN and the post-only ResNet-18 differ by only 0.005 macro-F1 on test, although the ResNet's MAE is 0.11 lower. Paired inputs cost about 10% more training time. Per-seed test macro-F1 (seeds 42/123/2026) is 0.204/0.203/0.241 for the scratch CNN, 0.209/0.236/0.216 for post-only, 0.238/0.227/0.243 for concatenation, 0.227/0.226/0.235 for the team model and 0.244/0.240/0.235 for the ablation; the spread across seeds is comparable to the gaps between models, which is why Table 3 reports paired comparisons seed by seed."));
body.push(tableCaption("**Table 3.** Controlled comparisons on the test events (paired scene bootstrap per seed)."));
body.push(table([3960, 1100, 1100, 1100, 1100], [
  ["Comparison", "Δ macro-F1", "Seeds CI > 0", "Δ MAE", "Seeds CI < 0"],
  ["H1: post-only → team", "+0.009", "2/3", "−0.031", "2/3"],
  ["E2: [pre, post] → [post, |Δ|]", "−0.006", "0/3", "−0.006", "0/3"],
  ["E3: [pre, post] → [pre, post, |Δ|]", "+0.004", "0/3", "−0.017", "3/3"],
  ["Pairing: post-only → [pre, post]", "+0.016", "2/3", "−0.025", "2/3"],
  ["Scratch CNN → ResNet-18", "+0.005", "1/3", "−0.115", "2/3"],
], { right: new Set([1, 2, 3, 4]) }));
body.push(tableNote("Δ = mean over seeds of (second − first). Seeds CI > 0: seeds whose 95% CI lies above zero (below zero for MAE)."));
body.push(P("**H1 is not supported as stated.** The team model beats post-only (CI above zero in two of three seeds) but not concatenation, which itself beats post-only. Adding |Δ| to concatenation lowers severity MAE in every seed but leaves macro-F1 unchanged. Pairing the views helps a little; the difference representation adds nothing over plain concatenation on these events."));
body.push(P("**H1 beyond the test events (E12).** Because Harvey is 97% of the test buildings, we held out each development event in turn (Figure 3). The team model is better on six of eight events, with a CI above zero on three (hurricane-michael +0.049, socal-fire +0.021, mexico-earthquake +0.008) and below zero on none. The equal-event mean rises from 0.306 to 0.317 (Δ = +0.011, 95% CI over folds −0.004 to +0.025; sign test p = 0.29). The advantage is consistent in direction but small and not established at 95%; the only folds where the team model is worse are the two floods."));
body.push(...figure("loeo_macro_f1.png", 1.0, "**Figure 3.** Leave-one-event-out over the eight development events (E12; one seed per fold). Left: held-out macro-F1. Right: paired difference (team − post-only) with 95% scene-bootstrap CI. The team model is worse only on the two flood events."));
body.push(P("**H2 has limited support.** For the team model, MC dropout and softmax are nearly identical on the test events: ECE 0.391 vs 0.397, AURC 0.441 vs 0.442, and error-detection AUROC 0.565 for both. The threshold that keeps 80% of validation buildings keeps 95% of test buildings and raises accepted accuracy only from 0.498 to 0.507. Calibration differs sharply by event (ECE 0.07 on Guatemala vs 0.41 on Harvey), but neither score explains it."));
body.push(P("**Robustness.** On the corruption subset, team-model macro-F1 is 0.243 clean, 0.229 with blur, 0.247 with brightness change, 0.224 with reduced contrast, 0.213 with haze and 0.188 with a masked patch: all small next to the gap between validation and test."));
body.push(P("**Post-hoc follow-ups (exploratory).** *A*, without retraining: validation-fitted temperature scaling [12] roughly halves test ECE (0.397 → 0.231) without changing predictions; class offsets and three-seed ensembles [16] move macro-F1 by at most 0.006. *B* retrains with per-view photometric augmentation, random erasing and an ordinal loss term: validation macro-F1 rises by 0.02–0.03, but test stays at 0.226–0.232 and the post-only → team advantage disappears (Δ −0.001, 0/3 seeds). B changes several components at once, so it does not isolate any of them. Training curves (Appendix, Figure A1) show training loss falling while validation macro-F1 stops improving after epoch 2, consistent with overfitting to the training events."));

// 7
body.push(H1("7. Error Analysis and Limitations"));
body.push(...figure("confusion.png", 0.92, "**Figure 4.** Row-normalised confusion matrices for the team model (seed 42; counts in brackets). On Harvey, 95% of minor and 94% of major buildings are predicted “none”; on validation the model recovers 65% of destroyed buildings."));
body.push(P("**Where the model fails.** On Harvey the model predicts major damage for 1.4% of buildings (seed 42) while 36% are labelled major (Figure 4). Most errors are major → none, and errors are almost as confident as correct predictions (0.88 vs 0.91), which explains the weak error detection. Weighting the two test events equally reverses the ranking (post-only 0.289 vs team 0.271), but only through Guatemala, whose minor and major classes have nine buildings each. We tested four candidate failure modes."));
body.push(...figure("examples.png", 1.0, "**Figure 5.** Pre/post pairs sampled at random from each outcome group (team model, seed 42; confidence in brackets). Failures (e)–(g) are Harvey buildings labelled damaged but predicted “none” at 0.97–1.00, two with intact-looking roofs; (h) is a black-padded edge crop."));
body.push(P("**F1: damage not visible from overhead (E11).** Figure 5(e)–(f) suggested intact-looking roofs on Harvey buildings labelled damaged, consistent with flood damage that imagery from above cannot show. Three members independently rated 100 random Harvey buildings labelled minor or major (seed 11; 71 major, 29 minor), shown as before/after pairs with the building outlined and blind to labels and predictions. *No rater marked any building as visibly damaged.* A majority said “not visible” for 73 buildings and there was no majority for 27, which bounds the share of Harvey minor/major buildings with visible damage at 3.6% (95% upper limit). Agreement was fair (Fleiss' κ = 0.30), and all disagreement was between “not visible” and “unsure”. Water or flood debris was visible by majority for 36 buildings, 31 of them labelled major. The models flag damage for 6–10% of this sample, close to their rate on all 10,901 Harvey minor/major buildings (4–6%), so the sample is representative. The planned comparison of recall on visible vs not-visible damage was impossible because no building was rated visible. **F1 is supported:** on Harvey, much of the labelled damage is not visible in the imagery. The audit uses a test event only descriptively. It was planned with two raters; a third, not shown the first results, was added after they had been analysed."));
body.push(P("**F2: label-prior shift.** Across the LOEO folds, major-damage recall does not track the gap between an event's major share and training's (Spearman ρ = −0.43, p = 0.29 post-only; ρ = −0.14, p = 0.74 team), and validation-fitted class offsets did not transfer. *Not supported.*"));
body.push(P("**F3: event appearance instead of change cues.** The team model loses its advantage only on the flood folds, and hurricane-florence repeats the Harvey pattern (major recall 0.04–0.08); but midwest-flooding does not (about 0.70), and major recall is also low on hurricane-matthew (0.07–0.11). *Partly supported:* change features do not help on floods, and major damage is poorly recognised on hurricanes in general."));
body.push(P("**F4: tiny and padded crops (E10).** Pooled over validation, the smallest buildings score lower in 12 of 12 ResNet runs, but higher within hurricane-matthew; padding lowers macro-F1 within matthew but barely within socal-fire. The pooled gaps reflect event and class mix. *Not a general effect.*"));
body.push(P("**Limitations.** The test set is essentially one flood event; LOEO mitigates this but uses one seed per fold and only two models. Seeds measure training variability and bootstrap CIs measure sampling within an event; neither measures variation across disasters or supports significance claims across them. MC dropout covers only the head. Follow-ups A and B are exploratory. E11 has three non-expert raters, blurry and sometimes misaligned post images, and only fair agreement. We did not test higher input resolution."));

// 8
body.push(H1("8. Computational and Responsible-Use Considerations"));
body.push(P("**Cost.** The ResNet models have 11.3–11.6 M trainable parameters, train in 25–27 minutes per run and classify a building in about 0.04 ms; pairing the views adds about 10%. The whole study, including LOEO and the reproductions, used about 21 GPU-hours on one consumer GPU."));
body.push(P("**Responsible use.** These models are research artefacts and are not suitable for operational damage assessment: held-out macro-F1 is close to a class-prior guess, and they miss almost all minor and major damage on the main flood event while remaining confident, which could direct help away from damaged homes. The imagery shows private homes at high resolution, so we use it only under its non-commercial licence and publish aggregate results and small crops. Six of the ten events are in the United States and most are hurricanes or wildfires, so performance elsewhere is unknown. Labels come from visual interpretation, and E11 shows they can encode damage the imagery does not show."));
body.push(P("**Reproducibility.** The repository contains the notebooks, configurations for every reported experiment, the frozen split, saved metrics and figures, checkpoint checksums and a dataset card; it is public at https://github.com/shruthi-29/xbd-damage-change-detection. Rerunning seed 42 for all five models from a fresh clone and environment (E13) reproduced every metric exactly with identical weights, and a team member who did not write the models re-evaluated the post-only checkpoints from the README, with all four results matching."));

// 9
body.push(H1("9. Conclusion"));
body.push(P(`Explicitly modelling change gives a small, consistent but unestablished benefit on unseen disasters: the Siamese [post, |Δ|] model beats post-only on the test events and on six of eight held-out development events, but it does not beat simple concatenation, and its advantage disappears on floods. MC dropout adds almost nothing under event shift, and calibration, class offsets and a stronger recipe do not lift held-out macro-F1 above 0.24. The main test event is dominated by flood-damage labels that three blind raters could not see, which limits any image model there. Evaluation on held-out events, per-event reporting and checks of label visibility matter more here than the fusion design; future work should test higher-resolution inputs, multi-scale fusion [6], [7] under the same protocol, and data that capture flood damage.`));

// References and disclosures (outside the page limit)
body.push(H1("References"));
REFS.forEach((r, i) => body.push(refPara(r, i)));
body.push(H1("Contribution Statement"));
body.push(P("All four members contributed code, analysis and writing, reviewed another member's work, and can explain the full system."));
[
  "**Denisha Tank:** dataset audit and dataset card, annotation parsing and building index, polygon crop cache, label-count event split and leakage checks; E11 rater. Reviewed by Kavan Siddesh.",
  "**Shruthi Thirukumaran:** post-only and fusion baselines, training pipeline (class weights, mixed precision, config-checked checkpoints and resume), main 15-run training, follow-up B retraining, E10 and E12 runs, E13 reproduction, results tables and figures. Reviewed by Akashkumar Senthilkumar.",
  "**Kavan Siddesh:** Siamese change model and feature-difference ablation, comparison and ablation analysis, ordinal loss term (B), experiment configuration files, cross-member reproduction; E11 rater. Reviewed by Denisha Tank.",
  "**Akashkumar Senthilkumar:** dataset access check, MC dropout, calibration and risk–coverage analysis, corruption suite, metrics and scene bootstrap, follow-up A; E11 rater. Reviewed by Shruthi Thirukumaran.",
].forEach((t) => body.push(B(t)));
body.push(H1("Assistance Disclosure"));
body.push(P("We used ChatGPT/Codex for coding assistance, debugging, organizing the repository and report, and editing for clarity. AI assistance included suggestions for code and report structure. Our team reviewed and tested the suggested code and checked technical claims against the implementation and experimental outputs before including them."));
body.push(H1("Appendix: Supplementary Material"));
body.push(...figure("curves.png", 0.95, "**Figure A1.** Training loss falls smoothly for all seeds, while validation macro-F1 oscillates by about ±0.03 with no clear trend after epoch 2 (selected epochs 2–11). Falling loss without better validation F1 suggests overfitting to the training events; checkpoint selection is noisy, hence three seeds."));

const doc = new Document({
  creator: "DATA 255 Team 11",
  title: "Does Change Modelling Help Building-Damage Classification on Unseen Disasters?",
  styles: {
    default: { document: { run: { font: FONT, size: BODY } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, keepLines: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22, bold: true },
        paragraph: { spacing: { before: 0, after: 60 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });

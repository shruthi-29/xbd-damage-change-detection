# Uncertainty-Aware Change Detection for Building-Damage Assessment Across Unseen Disasters

DATA 255 (Deep Learning), Team 11: Akashkumar Senthilkumar, Denisha Tank, Kavan Siddesh, Shruthi Thirukumaran.

**Research question.** Does explicitly modelling visual change between pre- and post-disaster building crops improve damage classification and prediction reliability on disaster events unseen during training?

- **H1:** a Siamese change-aware ResNet-18 with `[post, |post − pre|]` features beats a post-only model and a simple `[pre, post]` fusion model on macro-F1 and ordinal severity error.
- **H2:** MC-dropout uncertainty flags difficult or corrupted cases and reveals calibration differences across events.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── configs/                                    settings of each reported experiment (one JSON per experiment)
│   └── README.md                               what each configuration file records
├── docs/
│   ├── DATA255_Team11_Project_Proposal.pdf     approved proposal
│   └── dataset_card.md                         dataset source, licence, counts, split, preprocessing, data audit, limits
├── notebooks/
│   ├── 00a_dataset_access_check.ipynb          dataset access check from the proposal stage
│   ├── 00_pipeline.ipynb                       full pipeline, unexecuted (SMOKE_TEST = True by default)
│   ├── 01_smoke_test.ipynb                     end-to-end smoke test on capped subsets
│   ├── 02_main_experiment.ipynb                main experiment, executed: 5 models × 3 seeds, main-run test evaluation
│   ├── 03_followup_A_posthoc.ipynb             follow-up A (post-hoc): temperature scaling, class offsets, seed ensembles
│   ├── 04_followup_B_recipe_v2.ipynb           follow-up B (post-hoc): combined training-recipe comparison
│   ├── 05_e10_size_padding.ipynb               E10: validation results by building size and crop padding
│   └── 06_e12_loeo.ipynb                       E12: leave-one-event-out over the 8 development events
├── scripts/                                    notebook generators, report builders, E11 scripts
│   ├── build_notebook.py                       generates 00_pipeline.ipynb
│   ├── build_followup_A.py                     generates 03_followup_A_posthoc.ipynb
│   ├── build_followup_B.py                     generates 04_followup_B_recipe_v2.ipynb
│   ├── build_e10_size_padding.py               generates 05_e10_size_padding.ipynb (conclusions from e10_conclusions.md)
│   ├── build_e12_loeo.py                       generates 06_e12_loeo.ipynb (conclusions from e12_conclusions.md)
│   ├── e11_make_audit_kit.py                   E11: draws the audit sample and builds the blind rating kit
│   ├── e11_analyze.py                          E11: rater agreement and model recall by visibility
│   ├── make_evidence.py                        sanity checks and figures for the progress report
│   ├── make_prediction_gallery.py              builds reports/gallery/prediction_gallery.html
│   ├── prediction_gallery_template.html        page template for the prediction gallery
│   ├── build_report_docx.js                    Word version of the progress report
│   └── build_final_report_docx.js              Word version of the final report
├── xbd_results/                                results: split, metric tables (CSV), figures, run configuration
│   ├── posthoc_A/                              follow-up A outputs
│   ├── recipe_v2/                              follow-up B outputs
│   ├── e10_size_padding/                       E10 outputs
│   └── loeo/                                   E12 outputs
├── reports/
│   ├── final_report/                           final report (IEEE LaTeX source and PDF, Word version, figures)
│   ├── progress_report/                        progress report (PDF, HTML source, figures, evidence)
│   ├── e11_audit/                              E11 ratings (one file per rater), sample key and results
│   ├── gallery/                                interactive prediction gallery (one self-contained HTML page)
│   ├── presentation/                           final presentation slides with speaker notes (PowerPoint)
│   └── reproducibility/                        E13 fresh-environment rerun; cross-member reproduction check
└── data/                                       dataset, not in the repository (see below)
```

`xbd_results/` is the project's results folder (the course package's `results/`); the notebooks write there, so it keeps that name.

Follow-ups A and B were decided **after** the main test evaluation. They are reported separately as post-hoc, exploratory analyses, and the test events are not used to choose any future method. Follow-up B changes per-view photometric augmentation, random erasing and the loss together, so its results describe the combined recipe, not any single component.

## Reproducing

1. Download the **xView2 Challenge training set** (`train_images_labels_targets.tar`, ~7.8 GB, SHA1 `b37a4ef4ee9c909e2b19d046e49d42ee3965714b`) from https://xview2.org/download-links and place it at `data/train_images_labels_targets.tar`.
2. Create the environment with Python 3.13: install PyTorch with CUDA (`pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128`), then `pip install -r requirements.txt`.
3. From `notebooks/`, run `00_pipeline.ipynb` with `SMOKE_TEST = True` to check the pipeline, then with `SMOKE_TEST = False` for the full run (about 7 GPU-hours on an RTX 4090; the crop cache needs about 15 GB of disk). The archive is extracted to `data/xbd_extracted/`. Smoke-test outputs go to `xbd_results_smoke/` and full-run outputs to `xbd_results/`, so a smoke test cannot overwrite the main results. To keep the committed results untouched while reproducing, point the full run elsewhere with the `XBD_OUTPUT_DIR` environment variable.
4. Follow-ups: run `03_followup_A_posthoc.ipynb` (minutes; uses the main-run checkpoints) and `04_followup_B_recipe_v2.ipynb` (about 7 GPU-hours), also from `notebooks/`.
5. Development-event analyses: `05_e10_size_padding.ipynb` (about 5 minutes; uses the main-run checkpoints on the validation events) and `06_e12_loeo.ipynb` (about 6 GPU-hours; 8 folds × 2 models, resumable). Neither uses the test events.
6. E11 visibility audit (no GPU): `python scripts/e11_make_audit_kit.py` draws the fixed sample (seed 11) and writes the rating kit to `e11_audit_kit/` and the answer key to `reports/e11_audit/sample_key.csv`. Each rater opens `e11_audit_kit/rate.html`, rates all 100 pairs blind and downloads `e11_ratings_<name>.csv` into `reports/e11_audit/`. Then `python scripts/e11_analyze.py` writes `e11_agreement.csv`, `e11_items.csv` and `e11_model_recall.csv` there. E11 only describes errors on a test event; it does not select or change any model.

Checkpoints (`*.pt`, about 1.3 GB) are not in the repository. Their SHA-256 checksums are listed in `xbd_results/checkpoint_sha256.csv`, so retrained or shared checkpoints can be verified. A retrained checkpoint can have identical weights but a different hash, because each file also stores its wall-clock training time. Compare tensors, as `reports/reproducibility/compare_e13.py` does.

**Reproducibility check (E13).** We cloned the repository into a new folder, created a new environment, and retrained seed 42 for all five models. The test and validation metrics matched the logged run exactly (Δ = 0) and the weights were identical. The record is in `reports/reproducibility/`.

**Re-evaluating checkpoints without retraining.** Copy the main-run checkpoints into `xbd_results/` and run `python reports/reproducibility/evaluate_checkpoints.py` from the repository root. It evaluates every checkpoint it finds on the validation and test events and compares macro-F1 and severity MAE with the logged values, writing `reports/reproducibility/cross_member_check.csv`.

**Cross-member reproduction.** Kavan Siddesh, who did not write the post-only models or the training pipeline, re-evaluated the shared post-only seed-42 checkpoints from a fresh clone and environment using the steps above. All four validation and test results matched the logged values. The commands, setup, result and limits are in `reports/reproducibility/cross_member_check.md`.

## Rebuilding the reports

### Final report

The IEEE version is LaTeX (`reports/final_report/final_report.tex`, figures in `reports/final_report/figures/`). Compile it from `reports/final_report/` with any LaTeX distribution, for example `tectonic final_report.tex` or `pdflatex final_report.tex`; Overleaf also works if the `.tex` file and `figures/` are uploaded together. Fig. 2 is drawn in the `.tex` file; `figures/architecture.png`, used by the Word version, is rendered from `figures_src/architecture.tex`.

The Word version is a trimmed single-column edition with the same numbers: `npm install docx@9.5.1`, then `node scripts/build_final_report_docx.js` from the repository root.

The figures are copies of `reports/progress_report/figures/` (regenerated by `scripts/make_evidence.py`) and `xbd_results/loeo/loeo_macro_f1.png` (regenerated by notebook 06).

### Progress report

From the repository root:

1. Evidence and figures (needs the main-run checkpoints and crop cache): `python scripts/make_evidence.py`
2. PDF, from the HTML source, with Chrome or Edge:
   `msedge --headless=new --no-pdf-header-footer --print-to-pdf=reports/progress_report/DATA255_Team11_Progress_Report.pdf reports/progress_report/progress_report.html`
3. Word version: `npm install docx@9.5.1`, then `node scripts/build_report_docx.js`. Its text mirrors the HTML, so edit both together. Figure 1 is `reports/progress_report/figures/pipeline.png`, a rendering of the HTML's SVG diagram.

### Prediction gallery

`reports/gallery/prediction_gallery.html` opens in any browser. It shows before/after crops of 56 test buildings (8 per class from Harvey, 6 per class from Guatemala, seed 255) with the seed-42 prediction and class probabilities of all five models, filterable by event, true class, model and outcome. The sample is balanced by class, so the share correct on the page is not test accuracy; the page shows the test macro-F1 from `xbd_results/summary_across_seeds.csv`. To rebuild it (needs the extracted images in `data/xbd_extracted/`): `python scripts/make_prediction_gallery.py`.

The interpretation of the main-run results (H1, H2, robustness, cost) is in §14 of `notebooks/02_main_experiment.ipynb` and in the progress report.

The event split is frozen in `xbd_results/event_split.json`:

| Split | Events |
|---|---|
| Train | hurricane-florence, hurricane-michael, mexico-earthquake, midwest-flooding, palu-tsunami, santa-rosa-wildfire |
| Validation | hurricane-matthew, socal-fire |
| Test | guatemala-volcano, hurricane-harvey |

Not in the repository: the dataset, crop caches (`*.npy`), model checkpoints (`*.pt`) and the virtual environment. All of them are regenerated by the notebooks.

## Headline results (test events, mean ± SD over 3 seeds)

| Model | Macro-F1 | Severity MAE |
|---|---|---|
| Small CNN, post only | 0.216 ± 0.021 | 1.023 |
| ResNet-18, post only | 0.221 ± 0.014 | 0.908 |
| ResNet-18, [pre, post] | 0.236 ± 0.008 | 0.883 |
| ResNet-18, [post, \|post − pre\|] (team model) | 0.230 ± 0.005 | 0.877 |
| ResNet-18, [pre, post, \|post − pre\|] | 0.240 ± 0.005 | 0.866 |
| Always "no damage" (trivial) | 0.170 | 0.873 |

Validation macro-F1 is about 0.43–0.46. Hurricane-harvey contributes 97.1% of the test buildings, so pooled test results are essentially Harvey's, and every model predicts "no damage" for 84–97% of Harvey's minor and major buildings. The E11 audit supports a label–image mismatch: three team members rated 100 random Harvey buildings labelled minor or major, blind to labels and predictions, and none rated any building as visibly damaged.

**What the results support.** H1 is mixed and, as stated, not supported: the team model beats post-only ResNet-18 but not simple [pre, post] concatenation on macro-F1. Adding the difference term to concatenation lowers severity MAE in all three seeds but does not change macro-F1. H2 has limited support: uncertainty flags errors only weakly, MC dropout adds nothing over softmax, and the validation abstention threshold did not transfer to the test events. Three seeds measure training variability, not generalisation across disasters.

**Beyond the test events.** In leave-one-event-out over the 8 development events (E12), the team model beats post-only ResNet-18 on 6 of 8 held-out events: mean Δ macro-F1 +0.011, 95% CI −0.004 to +0.025, and lower severity MAE in 6 of 8. By the rule fixed in advance this is mixed evidence: the direction is consistent, but the gain is not established. The gain disappears on the two held-out flood events, and major damage is poorly recognised on most hurricanes, not only on Harvey. Building size and crop padding (E10) do not explain the failures; the pooled gaps reverse or shrink within each validation event. Details are in notebooks 05 and 06. Per-event and equal-event results are in §14 of `notebooks/02_main_experiment.ipynb`; the full analysis is in the final report, `reports/final_report/`.

## Contributions

The team worked on a shared machine, so many commits were made from one account. Each member's work:

| Member | Contributions |
|---|---|
| Akashkumar Senthilkumar | Dataset access check; MC dropout, calibration and risk–coverage analysis; corruption suite; metrics and scene bootstrap; follow-up A; E11 rater |
| Denisha Tank | Dataset audit, annotation parsing and building index; polygon crop cache; label-count event split and leakage checks; dataset card; E11 rater |
| Kavan Siddesh | Siamese change model and feature-difference ablation model; comparison and ablation analysis; ordinal loss term (follow-up B); experiment configurations; cross-member reproduction; E11 rater |
| Shruthi Thirukumaran | Post-only and fusion baselines; training pipeline (class weights, AMP, config-checked checkpoints and resume); full 15-run training; follow-up B retraining; E10 and E12 runs; E13 reproducibility rerun; results tables and figures |

Cross-reviews: Kavan reviewed Denisha's work, Akashkumar reviewed Shruthi's, Denisha reviewed Kavan's, and Shruthi reviewed Akashkumar's.

## Reused code, models and data

- **Data:** xBD / xView2 (Gupta et al., 2019), see below and `docs/dataset_card.md`.
- **Pretrained model:** ResNet-18 (He et al., 2016) with torchvision's ImageNet weights (`ResNet18_Weights.DEFAULT`). The small CNN is trained from scratch.
- **Libraries:** PyTorch and torchvision (model definitions, AdamW, mixed precision, cross-entropy), scikit-learn (precision/recall, QWK, AUROC), NumPy, pandas, SciPy, Pillow and matplotlib.
- **Methods from the literature:** Monte Carlo dropout (Gal and Ghahramani, 2016) and temperature scaling (Guo et al., 2017); full references are in the final report.
- **Written by the team:** annotation parser and building index, event-split rule and leakage checks, crop cache, paired dataset and augmentation, small CNN, Siamese fusion heads, training loop, metrics (macro-F1, severity MAE, ECE), scene bootstrap, MC-dropout and risk–coverage analysis, corruption suite, and all follow-up and E10/E12 analyses.

## Data licence

The xBD / xView2 data is released under CC BY-NC-SA 4.0 (Gupta et al., 2019, arXiv:1911.09296). The dataset itself is not included. The example building crops in `reports/progress_report/figures/examples.png` and `reports/final_report/figures/`, the progress and final reports, the presentation slides, the prediction gallery, and the E11 rating kit produced by `scripts/e11_make_audit_kit.py` are derived from xBD imagery and are shared under the same CC BY-NC-SA 4.0 licence, for non-commercial use with attribution to the xBD authors.

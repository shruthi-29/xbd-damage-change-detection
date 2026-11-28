"""Generates 04_followup_B_recipe_v2.ipynb: follow-up B (retraining with training recipe v2).

The notebook loads the frozen pipeline from the main full-run notebook, swaps in
the v2 training recipe (photometric augmentation + ordinal loss term), then runs
copies of the main notebook's own training and evaluation cells (sections 8-13)
unchanged, writing to xbd_results/recipe_v2/. A final section compares v2 with
the main run (v1).

Usage (from the repository root): python scripts/build_followup_B.py notebooks/04_followup_B_recipe_v2.ipynb
Quick pipeline check (tiny subsets, 1 epoch, 1 seed): set XBD_B_QUICK_CHECK=1
before executing the notebook; outputs then go to xbd_results/recipe_v2_check/.
"""
import json
import sys
import uuid
from pathlib import Path

MAIN_NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "02_main_experiment.ipynb"
CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Follow-up B: combined training-recipe comparison (recipe v2)

### Team 11 | DATA 255 | companion to `02_main_experiment.ipynb`

**Status of this analysis (state it in the report).** The team decided on this
follow-up **after** seeing the main test results (main run = recipe v1). It is
reported **in addition to** the main results, never instead of them.

**Controls against leakage.**
- The recipe below was fixed **before** any v2 model was trained. Its values
  are standard defaults and were not tuned on validation or test.
- Everything else is unchanged from v1: event split, crops, architectures,
  optimiser, learning rate, epochs, batch size, class weights, seeds,
  checkpoint rule (best **validation** macro-F1) and all evaluation code.
- The test events are evaluated for v2. Because this follow-up was prompted by
  the main test results, these numbers are exploratory, not a fresh
  confirmatory test.
- Several components change together (per-view photometric augmentation,
  random erasing and the ordinal loss term), so any difference is attributable
  to the combined recipe, not to one component such as the loss.

**What changes (identically for all five models).**

| Component | Recipe v1 (main run) | Recipe v2 (this notebook) |
|---|---|---|
| Geometric augmentation | flips, 90° rotations (same for both views) | unchanged |
| Photometric augmentation | one brightness factor 0.85–1.15 (same for both views) | **independent per view**: brightness 0.75–1.25, contrast 0.7–1.3, per-channel colour gain 0.9–1.1, Gaussian noise SD 0–0.03 |
| Occlusion | none | random erasing (p = 0.3, 10–25% of the crop, filled with random noise, same rectangle in both views) |
| Loss | class-weighted cross-entropy | class-weighted cross-entropy **+ 0.5 × class-weighted expected severity distance** E_p[\|k − y\|] |

**Why these choices.** Pre- and post-disaster images are taken on different
days, so photometric jitter is applied to each view independently: a change
model should not treat illumination differences as damage. The ordinal term
penalises predictions in proportion to how far they are from the true damage
level, targeting the collapse of major/destroyed buildings into no-damage.

**Robustness stays an honest test.** Haze and blur are **not** used in
training, so they remain unseen corruption types. Brightness and contrast
corruptions in §12 (0.7 and 0.6) are at or beyond the edge of the training
jitter range. Random erasing uses noise at random positions, while the
masked-region corruption is a black centre square; these are related, so a
gain on masked_region should be interpreted with that in mind.
''')

md(r'''
## 1. Load the frozen pipeline and switch to recipe v2

Runs the main notebook's code cells up to the definition of the training
function (configuration, index, frozen split, crop cache, models), then
redirects all outputs and checkpoints to `xbd_results/recipe_v2/` so the main
run's files are never overwritten.
''')

code(r'''
import json
import os
from pathlib import Path

from IPython.utils.capture import capture_output

MAIN_NOTEBOOK = Path.cwd() / "02_main_experiment.ipynb"  # run from notebooks/
main_cells = [
    "".join(cell["source"])
    for cell in json.loads(MAIN_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    if cell["cell_type"] == "code"
]
last = next(i for i, source in enumerate(main_cells) if "def train_model(" in source)
with capture_output() as main_output:  # the main notebook's own setup outputs are not repeated here
    for source in main_cells[: last + 1]:
        exec(source, globals())
plt.close("all")
assert SMOKE_TEST is False, "Follow-up B must start from the full-run configuration."

QUICK_CHECK = os.environ.get("XBD_B_QUICK_CHECK") == "1"
V1_DIR = OUTPUT_DIR
OUTPUT_DIR = V1_DIR / ("recipe_v2_check" if QUICK_CHECK else "recipe_v2")
OUTPUT_DIR.mkdir(exist_ok=True)

if QUICK_CHECK:  # pipeline check only: never report these numbers
    SEEDS = (42,)
    train_df, val_df, test_df = cap_rows(train_df, 2000), cap_rows(val_df, 500), cap_rows(test_df, 500)
    MC_DROPOUT_PASSES, BOOTSTRAP_RESAMPLES, MAX_ROBUSTNESS_ROWS = 5, 50, 128
    train_model.__defaults__ = (1, None, None)  # 1 epoch
    print("QUICK CHECK MODE: tiny subsets, 1 epoch, 1 seed. Do not report.")

print(f"Recipe v1 results: {V1_DIR}")
print(f"Recipe v2 outputs: {OUTPUT_DIR}")
print(f"Train {len(train_df):,} | validation {len(val_df):,} | test {len(test_df):,} | seeds {SEEDS} | device {DEVICE}")
''')

md(r'''
## 2. Recipe v2: photometric augmentation and ordinal loss

Photometric augmentation and random erasing run on the GPU, per batch, during
training only (geometric augmentation stays in the dataset, as in v1).
Validation and test inputs are never augmented. The v1 brightness factor in
the dataset is kept, so v2 adds to v1 rather than replacing part of it.

`train_one_epoch` below replaces the main notebook's version; `train_model`
calls it unchanged. The recipe is added to the checkpoint configuration, so v2
checkpoints can never be confused with v1 checkpoints.
''')

code(r'''
RECIPE_V2 = {
    "name": "v2",
    "photometric_per_view": {"brightness": [0.75, 1.25], "contrast": [0.7, 1.3],
                             "channel_gain": [0.9, 1.1], "noise_sd": [0.0, 0.03]},
    "random_erasing": {"p": 0.3, "area": [0.10, 0.25], "aspect": [0.5, 2.0], "fill": "uniform noise", "same_for_both_views": True},
    "loss": "class-weighted CE + 0.5 * class-weighted expected |k - y|",
    "ordinal_weight": 0.5,
}
RUN_CONFIG = {**RUN_CONFIG, "recipe": RECIPE_V2}
(OUTPUT_DIR / "run_config.json").write_text(json.dumps(RUN_CONFIG, indent=2), encoding="utf-8")

MEAN_T = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
STD_T = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)
CLASS_LEVELS = torch.arange(NUM_CLASSES, device=DEVICE, dtype=torch.float32)


def _uniform(low, high, shape):
    return torch.empty(shape, device=DEVICE).uniform_(low, high)


def photometric(x):
    """Random brightness, contrast, colour gain and noise; one draw per image."""
    p = RECIPE_V2["photometric_per_view"]
    b = x.size(0)
    image = x * STD_T + MEAN_T
    image = image * _uniform(*p["brightness"], (b, 1, 1, 1))
    mean = image.mean(dim=(1, 2, 3), keepdim=True)
    image = (image - mean) * _uniform(*p["contrast"], (b, 1, 1, 1)) + mean
    image = image * _uniform(*p["channel_gain"], (b, 3, 1, 1))
    image = image + torch.randn_like(image) * _uniform(*p["noise_sd"], (b, 1, 1, 1))
    return (image.clamp(0.0, 1.0) - MEAN_T) / STD_T


def random_erase(pre, post):
    """Erase the same random rectangle in both views (with independent noise fills)."""
    e = RECIPE_V2["random_erasing"]
    b, _, h, w = pre.shape
    apply = torch.rand(b, device=DEVICE) < e["p"]
    area = _uniform(*e["area"], (b,))
    aspect = torch.exp(_uniform(np.log(e["aspect"][0]), np.log(e["aspect"][1]), (b,)))
    eh = (torch.sqrt(area * aspect) * h).clamp(4, h)
    ew = (torch.sqrt(area / aspect) * w).clamp(4, w)
    y0 = torch.rand(b, device=DEVICE) * (h - eh)
    x0 = torch.rand(b, device=DEVICE) * (w - ew)
    ys = torch.arange(h, device=DEVICE).view(1, h, 1)
    xs = torch.arange(w, device=DEVICE).view(1, 1, w)
    mask = (
        (ys >= y0.view(b, 1, 1)) & (ys < (y0 + eh).view(b, 1, 1))
        & (xs >= x0.view(b, 1, 1)) & (xs < (x0 + ew).view(b, 1, 1))
        & apply.view(b, 1, 1)
    ).unsqueeze(1)
    out = []
    for view in (pre, post):
        noise = (torch.rand_like(view) - MEAN_T) / STD_T
        out.append(torch.where(mask, noise, view))
    return out


def recipe_v2_loss(logits, labels, weighted_ce):
    probabilities = torch.softmax(logits, dim=1)
    distance = (CLASS_LEVELS.view(1, -1) - labels.view(-1, 1).float()).abs()
    expected_distance = (probabilities * distance).sum(dim=1)
    weights = weighted_ce.weight[labels]
    ordinal = (weights * expected_distance).sum() / weights.sum()
    return weighted_ce(logits, labels) + RECIPE_V2["ordinal_weight"] * ordinal


def train_one_epoch(model, loader, optimizer, scaler, criterion):
    """Recipe v2 version of the main notebook's training epoch."""
    model.train()
    total_loss, total_seen = 0.0, 0
    use_amp = DEVICE.type == "cuda"
    for pre, post, labels, _, _ in tqdm(loader, leave=False, desc="train v2"):
        pre = pre.to(DEVICE, non_blocking=True)
        post = post.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        with torch.no_grad():
            pre, post = photometric(pre), photometric(post)
            pre, post = random_erase(pre, post)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
            logits = model(pre, post)
        loss = recipe_v2_loss(logits.float(), labels, criterion)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * labels.size(0)
        total_seen += labels.size(0)
    return total_loss / max(total_seen, 1)


# Show what the augmentation does to a few training pairs (pre top, post bottom).
sample_loader = make_loader(train_df.sample(6, random_state=RANDOM_SEED), shuffle=True, seed=RANDOM_SEED)
pre, post, _, _, _ = next(iter(sample_loader))
torch.manual_seed(RANDOM_SEED)
pre_aug, post_aug = random_erase(photometric(pre.to(DEVICE)), photometric(post.to(DEVICE)))
to_image = lambda t: (t * STD_T[0] + MEAN_T[0]).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
fig, axes = plt.subplots(4, 6, figsize=(12, 8))
for j in range(pre.size(0)):
    for i, (tensor, name) in enumerate(((pre, "pre"), (post, "post"), (pre_aug, "pre v2"), (post_aug, "post v2"))):
        axes[i, j].imshow(to_image(tensor[j].to(DEVICE)))
        axes[i, j].set_title(name, fontsize=8)
        axes[i, j].axis("off")
plt.suptitle("Training inputs before and after recipe-v2 augmentation")
plt.tight_layout()
plt.show()
''')

md(r'''
## 3. Main-notebook sections 8–13, run unchanged with recipe v2

The cells below are copies of the main notebook's cells (training loop,
test metrics, H1 comparisons and ablations, figures, H2 uncertainty ablation,
robustness, variability and cost, error analysis). Outputs are written to
`xbd_results/recipe_v2/` with the same file names as the main run.
''')

main_nb = json.loads(MAIN_NOTEBOOK.read_text(encoding="utf-8"))
started = stopped = False
for cell in main_nb["cells"]:
    source = "".join(cell["source"])
    if not started:
        started = cell["cell_type"] == "code" and "trained_models, histories, checkpoints, train_seconds" in source
        if not started:
            continue
    if cell["cell_type"] == "markdown" and source.lstrip().startswith("## 14"):
        stopped = True
        break
    CELLS.append((cell["cell_type"], source.strip("\n")))
assert started and stopped, "Could not locate main-notebook sections 8-13."

md(r'''
## 4. Recipe v2 vs recipe v1 (main run)

Same models, same seeds, same test buildings; only the training recipe
differs. Per model and seed: paired scene-level bootstrap of Δ = v2 − v1
(positive Δ macro-F1 and negative Δ MAE favour v2). Also compared: per-class
recall, calibration, the H1 comparisons, the uncertainty ablation and
robustness under each corruption.
''')

code(r'''
def load_both(name):
    return pd.read_csv(V1_DIR / name), pd.read_csv(OUTPUT_DIR / name)


# ---- Headline metrics ----
v1_summary, v2_summary = load_both("summary_across_seeds.csv")
cols = ["macro_f1_mean", "macro_f1_sd", "severity_mae_mean", "balanced_accuracy_mean", "qwk_mean", "ece_mean"]
headline = v1_summary.set_index("model")[cols].join(v2_summary.set_index("model")[cols], lsuffix="_v1", rsuffix="_v2")
headline = headline[[c + s for c in cols for s in ("_v1", "_v2")]]
headline.to_csv(OUTPUT_DIR / "v1_vs_v2_summary.csv")
print("Mean over seeds, v1 vs v2:")
display(headline.round(4))

# ---- Per-class recall ----
v1_metrics, v2_metrics = load_both("test_metrics_by_class_and_event.csv")
recall = []
for tag, frame in (("v1", v1_metrics), ("v2", v2_metrics)):
    per_class = frame[(frame["event"] == "ALL") & (frame["class"] != "ALL")]
    table = per_class.groupby(["model", "class"])["recall"].mean().unstack()[list(CLASS_NAMES)]
    recall.append(table.add_suffix(f" ({tag})"))
recall_df = pd.concat(recall, axis=1)
recall_df = recall_df[[f"{c} ({t})" for c in CLASS_NAMES for t in ("v1", "v2")]]
recall_df.to_csv(OUTPUT_DIR / "v1_vs_v2_recall.csv")
print("Per-class test recall, mean over seeds:")
display(recall_df.round(3))

# ---- Per-event macro-F1 and ECE ----
events = []
for tag, frame in (("v1", v1_metrics), ("v2", v2_metrics)):
    per_event = frame[(frame["event"] != "ALL") & (frame["class"] == "ALL")]
    events.append(per_event.groupby(["model", "event"])[["macro_f1", "ece"]].mean().add_suffix(f"_{tag}"))
event_df = pd.concat(events, axis=1)
event_df.to_csv(OUTPUT_DIR / "v1_vs_v2_by_event.csv")
print("Per held-out event, mean over seeds:")
display(event_df.round(4))
''')

code(r'''
# ---- Paired bootstrap: v2 - v1 for each model and seed ----
v1_pred, v2_pred = load_both("test_predictions.csv")
keys = ["scene", "uid", "model", "seed"]
paired = v1_pred[keys + ["label", "predicted"]].merge(
    v2_pred[keys + ["predicted"]], on=keys, suffixes=("_v1", "_v2"), validate="one_to_one"
)
for column in ("label", "predicted_v1", "predicted_v2"):
    paired[column] = paired[column].map(CLASS_TO_ID)

recipe_rows = []
for (model_name, seed), group in paired.groupby(["model", "seed"], sort=False):
    group = group.reset_index(drop=True)
    y, a, b = (group[c].to_numpy() for c in ("label", "predicted_v1", "predicted_v2"))
    _, ids = np.unique(group["scene"].to_numpy(), return_inverse=True)
    groups = [np.flatnonzero(ids == k) for k in range(ids.max() + 1)]
    rng = np.random.default_rng(RANDOM_SEED)
    d_f1, d_mae = [], []
    for _ in range(BOOTSTRAP_RESAMPLES):
        s = np.concatenate([groups[k] for k in rng.integers(0, len(groups), size=len(groups))])
        d_f1.append(macro_f1(y[s], b[s]) - macro_f1(y[s], a[s]))
        d_mae.append(np.abs(y[s] - b[s]).mean() - np.abs(y[s] - a[s]).mean())
    recipe_rows.append(
        {
            "model": model_name, "seed": seed, "n": len(group),
            "macro_f1_v1": macro_f1(y, a), "macro_f1_v2": macro_f1(y, b),
            "delta_macro_f1": macro_f1(y, b) - macro_f1(y, a),
            "delta_f1_ci_low": np.percentile(d_f1, 2.5), "delta_f1_ci_high": np.percentile(d_f1, 97.5),
            "delta_severity_mae": np.abs(y - b).mean() - np.abs(y - a).mean(),
            "delta_mae_ci_low": np.percentile(d_mae, 2.5), "delta_mae_ci_high": np.percentile(d_mae, 97.5),
        }
    )
recipe_df = pd.DataFrame(recipe_rows)
recipe_df.to_csv(OUTPUT_DIR / "v1_vs_v2_paired_bootstrap.csv", index=False)
print("Recipe ablation: paired differences v2 - v1 per model and seed:")
display(recipe_df.round(4))
display(
    recipe_df.groupby("model", sort=False).agg(
        delta_macro_f1_mean=("delta_macro_f1", "mean"),
        seeds_f1_ci_above_zero=("delta_f1_ci_low", lambda s: int((s > 0).sum())),
        seeds_f1_ci_below_zero=("delta_f1_ci_high", lambda s: int((s < 0).sum())),
        delta_mae_mean=("delta_severity_mae", "mean"),
        seeds_mae_ci_below_zero=("delta_mae_ci_high", lambda s: int((s < 0).sum())),
    ).round(4)
)

# ---- H1 comparisons: do the conclusions hold under v2? ----
v1_cmp, v2_cmp = load_both("comparisons_summary.csv")
h1 = v1_cmp.set_index("comparison").join(v2_cmp.set_index("comparison"), lsuffix="_v1", rsuffix="_v2")
h1.to_csv(OUTPUT_DIR / "v1_vs_v2_comparisons.csv")
print("H1 comparisons and ablations, v1 vs v2 (counts are seeds whose 95% CI excludes zero):")
display(h1.round(4))

# ---- H2 uncertainty ablation ----
v1_unc, v2_unc = load_both("uncertainty_ablation.csv")
unc_cols = ["ece", "aurc", "error_detection_auroc", "full_accuracy", "test_coverage_at_threshold", "accepted_accuracy"]
unc = v1_unc.groupby("method", sort=False)[unc_cols].mean().join(
    v2_unc.groupby("method", sort=False)[unc_cols].mean(), lsuffix="_v1", rsuffix="_v2")
unc = unc[[c + s for c in unc_cols for s in ("_v1", "_v2")]]
unc.to_csv(OUTPUT_DIR / "v1_vs_v2_uncertainty.csv")
print(f"Uncertainty ablation on {SELECTED_MODEL}, mean over seeds:")
display(unc.round(4))

# ---- Robustness ----
v1_rob, v2_rob = load_both("robustness_metrics.csv")
rob = v1_rob.groupby(["corruption", "model"])[["macro_f1", "ece"]].mean().join(
    v2_rob.groupby(["corruption", "model"])[["macro_f1", "ece"]].mean(), lsuffix="_v1", rsuffix="_v2")
rob["delta_macro_f1"] = rob["macro_f1_v2"] - rob["macro_f1_v1"]
rob.to_csv(OUTPUT_DIR / "v1_vs_v2_robustness.csv")
print("Robustness subset, mean over seeds (haze and blur were not used in v2 training):")
display(rob.round(4))
''')

md(r'''
## 5. Questions for the team's write-up (to be answered by the team)

1. **Recipe ablation:** did v2 change macro-F1, severity MAE and
   major/destroyed recall for each model? Is the change consistent across
   seeds, and do the paired CIs exclude zero?
2. **Which held-out event changed?** Harvey (flooding) and Guatemala react
   differently; check the per-event table.
3. **H1 under v2:** do the pairing comparison, the representation ablation and
   the feature-difference ablation reach the same conclusions as in v1?
4. **Robustness:** did v2 help on brightness and contrast (related to the
   training jitter) and on haze and blur (unseen corruption types)? Gains only
   on related corruptions show robustness to what was trained, not
   generalisation.
5. **H2:** did calibration or error detection change for MC dropout?
6. **Report framing:** label v2 as a post-hoc follow-up decided after the main
   test evaluation; the main (v1) results remain the primary evidence.
''')


def to_lines(text):
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for kind, text in CELLS:
    cell = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": to_lines(text)}
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    notebook["cells"].append(cell)

with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump(notebook, handle, indent=1, ensure_ascii=False)
    handle.write("\n")
print(f"Wrote {len(CELLS)} cells to {sys.argv[1]}")

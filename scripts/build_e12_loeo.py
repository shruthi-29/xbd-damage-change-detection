"""Generates 06_e12_loeo.ipynb: E12 leave-one-event-out (LOEO) over the 8 development events.

The notebook loads the frozen pipeline from the main full-run notebook (configuration,
index, split, crop cache, models, training function) and retrains the post-only
baseline and the team model once per held-out development event. The frozen test
events (hurricane-harvey, guatemala-volcano) are never used. Outputs go to
xbd_results/loeo/.

Usage (from the repository root): python scripts/build_e12_loeo.py notebooks/06_e12_loeo.ipynb
Quick pipeline check (2 folds, tiny subsets, 1 epoch): set XBD_E12_QUICK_CHECK=1 before
executing the notebook; outputs then go to xbd_results/loeo_check/.
"""
import json
import sys
import uuid
from pathlib import Path

CELLS = []
CONCLUSIONS = Path(__file__).with_name("e12_conclusions.md")


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# E12: leave-one-event-out over the development events

### Team 11 | DATA 255 | companion to `02_main_experiment.ipynb`

**Question.** Does the team model ([post, |post − pre|]) beat the post-only
ResNet-18 on disasters it has not seen, beyond the single frozen test event
that dominates the main result (hurricane-harvey is 97.1% of the test
buildings)? This also tests two failure hypotheses from the progress report:

- **F2 (label-prior shift):** a held-out event's major-damage recall falls as its
  class mix moves away from the training mix.
- **F3 (event-specific appearance):** if held-out flood events
  (hurricane-florence, midwest-flooding) collapse while fire and wind events do
  not, the disaster type, not Harvey itself, drives the failure.

**Design (fixed before any LOEO model was trained).**

| Item | Choice |
|---|---|
| Events | the 8 development events (main-run train + validation). The frozen test events are never loaded for training, selection or evaluation. |
| Folds | 8: each development event is held out once; the model trains on the other 7 |
| Models | `resnet18_post` (post-only baseline) and `resnet18_pair_absdiff` (team model) |
| Seed | 42, one seed per fold (16 training runs) |
| Training recipe | main run (v1), unchanged: 12 epochs, AdamW, lr 1e-4, batch 64, class weights from the fold's training rows, same augmentation and crops |
| Checkpoint selection | best macro-F1 on an **inner validation set**: 15% of the scenes of every development event, drawn once (seed 42) and excluded from training in every fold. The held-out event is never used for selection. |
| Primary metric | per-fold Δ macro-F1 = team − post-only on the held-out event, with a 95% paired scene-level bootstrap CI (1,000 resamples) |
| Summary over folds | equal-event mean Δ with a t-based 95% CI over the 8 folds; number of folds with Δ > 0 and with a CI excluding zero; two-sided sign test |
| Secondary | severity MAE, per-class recall with class counts, building-weighted pooled results |

**Reading rule (fixed in advance).** H1 generalises beyond the test event if
the equal-event mean Δ macro-F1 is positive and its 95% CI excludes zero. If
the mean is positive but the CI includes zero, the evidence is mixed. If the
mean is zero or negative, H1 is not supported on the development events.

**Caveats known in advance.**
- Macro-F1 averages over the classes present in the held-out event (§9 of the
  main notebook). Some events have very few buildings in a class
  (palu-tsunami: 1 minor; mexico-earthquake: 18 major, 2 destroyed), so their
  per-class F1, and hence macro-F1, is noisy. Classes with fewer than 50
  buildings are flagged, and a sensitivity analysis recomputes macro-F1 over
  classes with at least 50 buildings.
- One seed per fold: per-fold Δ includes training noise. In the main run, the
  SD of the team-model macro-F1 over three seeds was 0.005.
- Inner validation comes from the same events as training, so checkpoint
  selection is less conservative than the main run's event-held-out
  validation. This applies to both models equally.
''')

md(r'''
## 1. Load the frozen pipeline

Runs the main notebook's code cells up to the definition of the training
function. The cached building index stores absolute image paths from the
machine that built it; they are mapped onto `EXTRACT_DIR` in memory, so the
index is neither rebuilt nor rewritten. The crop cache is reused unchanged.
''')

code(r'''
import ast
import json
import os
import re
from pathlib import Path

from IPython.utils.capture import capture_output

MAIN_NOTEBOOK = Path.cwd() / "02_main_experiment.ipynb"  # run from notebooks/
main_cells = [
    "".join(cell["source"])
    for cell in json.loads(MAIN_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    if cell["cell_type"] == "code"
]
last = next(i for i, source in enumerate(main_cells) if "def train_model(" in source)
INDEX_ANCHOR = 'index_df = pd.read_csv(INDEX_PATH, dtype={"uid": str, "scene": str, "event": str})'
assert sum(INDEX_ANCHOR in source for source in main_cells[: last + 1]) == 1


def relocate_images(frame):
    """Map the index's absolute image paths onto this machine's EXTRACT_DIR."""
    for column in ("pre_image", "post_image"):
        frame[column] = [
            str(EXTRACT_DIR / re.split(r"[\\/]xbd_extracted[\\/]", path)[-1].replace("\\", "/"))
            for path in frame[column]
        ]
    return frame


with capture_output() as main_output:  # the main notebook's own setup outputs are not repeated here
    for source in main_cells[: last + 1]:
        exec(source.replace(INDEX_ANCHOR, INDEX_ANCHOR + "\n    index_df = relocate_images(index_df)"), globals())
    # Metric helpers from §9 (function definitions only; the main test evaluation is not rerun).
    tree = ast.parse(next(source for source in main_cells if "def expected_calibration_error(" in source))
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(ast.Module(body=helpers, type_ignores=[]), "<main-notebook metric helpers>", "exec"), globals())
plt.close("all")
assert SMOKE_TEST is False, "E12 must start from the full-run configuration."
assert "rebuilding index" not in main_output.stdout, "Image paths could not be relocated."
print("Indexed buildings:", f"{len(index_df):,}", "| crop cache:", CACHE_PATH.name, "| device:", DEVICE)
''')

md(r'''
## 2. Development events, inner validation set and folds
''')

code(r'''
from scipy import stats

QUICK_CHECK = os.environ.get("XBD_E12_QUICK_CHECK") == "1"
MAIN_DIR = OUTPUT_DIR
LOEO_DIR = MAIN_DIR / ("loeo_check" if QUICK_CHECK else "loeo")
LOEO_DIR.mkdir(exist_ok=True)

LOEO_MODELS = ("resnet18_post", "resnet18_pair_absdiff")
BASELINE, TEAM = LOEO_MODELS
LOEO_SEED = 42
INNER_VAL_SHARE = 0.15
MIN_CLASS_FOR_SENSITIVITY = 50
FLOOD_EVENTS = ("hurricane-florence", "midwest-flooding")

DEV_EVENTS = sorted(split["train"] + split["validation"])
dev_df = pd.concat([train_df, val_df], ignore_index=True)
assert sorted(dev_df["event"].unique()) == DEV_EVENTS
assert not set(dev_df["event"]) & set(split["test"]), "Test events must not enter E12."
del test_df  # E12 never touches the frozen test events

# Inner validation: 15% of the scenes of every development event, drawn once.
rng = np.random.default_rng(RANDOM_SEED)
inner_scenes = set()
for event in DEV_EVENTS:
    scenes = np.array(sorted(dev_df.loc[dev_df["event"] == event, "scene"].unique()))
    inner_scenes.update(rng.choice(scenes, size=max(1, int(round(INNER_VAL_SHARE * len(scenes)))), replace=False))
dev_df["inner_val"] = dev_df["scene"].isin(inner_scenes)

FOLD_EVENTS = DEV_EVENTS[:2] if QUICK_CHECK else DEV_EVENTS
EPOCHS_E12 = 1 if QUICK_CHECK else EPOCHS


def fold_frames(held_out):
    rest = dev_df[dev_df["event"] != held_out]
    frames = rest[~rest["inner_val"]], rest[rest["inner_val"]], dev_df[dev_df["event"] == held_out]
    if QUICK_CHECK:  # pipeline check only: never report these numbers
        frames = cap_rows(frames[0], 2000), cap_rows(frames[1], 500), cap_rows(frames[2], 500)
    return frames


composition = []
for held_out in DEV_EVENTS:
    fold_train, fold_val, fold_test = fold_frames(held_out)
    row = {"held_out": held_out, "train": len(fold_train), "inner_validation": len(fold_val), "held_out_buildings": len(fold_test)}
    for frame_name, frame in (("held_out", fold_test), ("train", fold_train)):
        counts = frame["label"].value_counts().reindex(list(CLASS_NAMES), fill_value=0)
        for class_name in CLASS_NAMES:
            row[f"{frame_name}_{class_name}"] = int(counts[class_name])
    composition.append(row)
composition_df = pd.DataFrame(composition)
composition_df.to_csv(LOEO_DIR / "fold_composition.csv", index=False)
if QUICK_CHECK:
    print("QUICK CHECK MODE: 2 folds, tiny subsets, 1 epoch. Do not report.")
print(f"Development buildings: {len(dev_df):,} | inner validation: {int(dev_df['inner_val'].sum()):,} "
      f"({len(inner_scenes):,} scenes) | folds run: {len(FOLD_EVENTS)} | outputs: {LOEO_DIR.relative_to(PROJECT_DIR)}")
display(composition_df[["held_out", "train", "inner_validation", "held_out_buildings"]
                       + [f"held_out_{c}" for c in CLASS_NAMES]])
''')

md(r'''
## 3. Train and evaluate one fold at a time

`train_model` is the main notebook's function, unchanged. Each fold writes its
checkpoints to its own folder, and the fold is part of the checkpoint
configuration, so an interrupted run resumes without retraining finished
folds and a checkpoint can never be reused for the wrong fold.
''')

code(r'''
BASE_CONFIG = json.loads(json.dumps(RUN_CONFIG))
histories_e12, prediction_frames_e12, timing_rows = [], [], []
for held_out in FOLD_EVENTS:
    fold_train, fold_val, fold_test = fold_frames(held_out)
    OUTPUT_DIR = LOEO_DIR / held_out  # train_model saves checkpoints in OUTPUT_DIR
    OUTPUT_DIR.mkdir(exist_ok=True)
    RUN_CONFIG = {
        **BASE_CONFIG,
        "quick_check": QUICK_CHECK,
        "split": {
            "design": "leave-one-event-out over the development events",
            "held_out": held_out,
            "train_events": sorted(set(DEV_EVENTS) - {held_out}),
            "inner_validation": f"{INNER_VAL_SHARE:.0%} of scenes per development event, seed {RANDOM_SEED}",
        },
    }
    test_loader_fold = make_loader(fold_test)
    for model_name in LOEO_MODELS:
        print(f"\n[{held_out}] training {model_name}: {len(fold_train):,} train, {len(fold_val):,} inner validation")
        model, history, checkpoint, seconds = train_model(
            model_name, LOEO_SEED, epochs=EPOCHS_E12, train_frame=fold_train, valid_frame=fold_val
        )
        histories_e12.extend({"held_out": held_out, "model": model_name, **row} for row in history)
        timing_rows.append({"held_out": held_out, "model": model_name, "train_minutes": seconds / 60})
        logits, labels, events, positions = predict(model, test_loader_fold)
        probabilities = softmax_np(logits)
        rows = fold_test.iloc[positions][["event", "scene", "uid", "label"]].reset_index(drop=True)
        rows = rows.assign(held_out=held_out, model=model_name, seed=LOEO_SEED,
                           predicted=[ID_TO_CLASS[int(i)] for i in probabilities.argmax(axis=1)])
        for class_id, class_name in enumerate(CLASS_NAMES):
            rows[f"p_{class_name}"] = probabilities[:, class_id]
        prediction_frames_e12.append(rows)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
OUTPUT_DIR = LOEO_DIR

loeo_predictions = pd.concat(prediction_frames_e12, ignore_index=True)
loeo_predictions.to_csv(LOEO_DIR / "loeo_predictions.csv", index=False)
loeo_history = pd.DataFrame(histories_e12)
loeo_history.to_csv(LOEO_DIR / "loeo_training_history.csv", index=False)
timing_df = pd.DataFrame(timing_rows)
best = loeo_history.loc[loeo_history.groupby(["held_out", "model"])["validation_macro_f1"].idxmax()]
display(best.rename(columns={"epoch": "best_epoch", "validation_macro_f1": "inner_val_macro_f1"})
        [["held_out", "model", "best_epoch", "inner_val_macro_f1"]].merge(timing_df, on=["held_out", "model"]).round(4))
''')

md(r'''
## 4. Held-out-event metrics and paired comparison

Per fold and model: macro-F1 (classes present in the held-out event), macro-F1
over classes with at least 50 buildings (sensitivity), severity MAE, accuracy,
ECE and per-class recall. Then the paired scene-level bootstrap of
Δ = team − post-only on the same held-out buildings.
''')

code(r'''
def frame_arrays(frame):
    labels = frame["label"].map(CLASS_TO_ID).to_numpy()
    probabilities = frame[[f"p_{c}" for c in CLASS_NAMES]].to_numpy()
    return labels, probabilities


def macro_f1_min_count(labels, predictions, min_count=MIN_CLASS_FOR_SENSITIVITY):
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    _, _, f1, _ = precision_recall_fscore_support(labels, predictions, labels=np.arange(NUM_CLASSES), zero_division=0)
    keep = counts >= min_count
    return float(f1[keep].mean()) if keep.any() else float("nan")


metric_rows_e12, class_rows_e12 = [], []
for (held_out, model_name), frame in loeo_predictions.groupby(["held_out", "model"], sort=False):
    labels, probabilities = frame_arrays(frame)
    predictions = probabilities.argmax(axis=1)
    metric_rows_e12.append({"held_out": held_out, "model": model_name, **summarize(labels, probabilities),
                            f"macro_f1_classes_ge{MIN_CLASS_FOR_SENSITIVITY}": macro_f1_min_count(labels, predictions)})
    _, recall, f1, support = precision_recall_fscore_support(labels, predictions, labels=np.arange(NUM_CLASSES), zero_division=0)
    for class_id, class_name in enumerate(CLASS_NAMES):
        class_rows_e12.append({"held_out": held_out, "model": model_name, "class": class_name, "n": int(support[class_id]),
                               "recall": recall[class_id] if support[class_id] else np.nan, "class_f1": f1[class_id],
                               "flag_lt50": bool(0 < support[class_id] < MIN_CLASS_FOR_SENSITIVITY)})
loeo_metrics = pd.DataFrame(metric_rows_e12)
loeo_metrics.to_csv(LOEO_DIR / "loeo_metrics.csv", index=False)
loeo_per_class = pd.DataFrame(class_rows_e12)
loeo_per_class.to_csv(LOEO_DIR / "loeo_per_class.csv", index=False)

wide = loeo_metrics.pivot(index="held_out", columns="model",
                          values=["macro_f1", f"macro_f1_classes_ge{MIN_CLASS_FOR_SENSITIVITY}", "severity_mae", "accuracy"])
print("Held-out-event metrics per fold:")
display(wide.round(4))
recall_wide = loeo_per_class.pivot_table(index=["held_out", "class"], columns="model", values=["n", "recall"]).round(3)
print("Per-class recall on each held-out event (n = buildings of that class in the event):")
display(recall_wide)
''')

code(r'''
# ---- Paired scene-level bootstrap: team - post-only, per fold ----
keys = ["held_out", "scene", "uid"]
paired = loeo_predictions[loeo_predictions["model"] == BASELINE][keys + ["label", "predicted"]].merge(
    loeo_predictions[loeo_predictions["model"] == TEAM][keys + ["predicted"]],
    on=keys, suffixes=("_post", "_team"), validate="one_to_one",
)
for column in ("label", "predicted_post", "predicted_team"):
    paired[column] = paired[column].map(CLASS_TO_ID)

delta_rows = []
for held_out, group in paired.groupby("held_out", sort=True):
    group = group.reset_index(drop=True)
    y, a, b = (group[c].to_numpy() for c in ("label", "predicted_post", "predicted_team"))
    _, ids = np.unique(group["scene"].to_numpy(), return_inverse=True)
    groups = [np.flatnonzero(ids == k) for k in range(ids.max() + 1)]
    rng = np.random.default_rng(RANDOM_SEED)
    d_f1, d_mae = [], []
    for _ in range(BOOTSTRAP_RESAMPLES):
        s = np.concatenate([groups[k] for k in rng.integers(0, len(groups), size=len(groups))])
        d_f1.append(macro_f1(y[s], b[s]) - macro_f1(y[s], a[s]))
        d_mae.append(np.abs(y[s] - b[s]).mean() - np.abs(y[s] - a[s]).mean())
    delta_rows.append({
        "held_out": held_out, "n": len(group), "scenes": len(groups),
        "macro_f1_post": macro_f1(y, a), "macro_f1_team": macro_f1(y, b),
        "delta_macro_f1": macro_f1(y, b) - macro_f1(y, a),
        "delta_f1_ci_low": np.percentile(d_f1, 2.5), "delta_f1_ci_high": np.percentile(d_f1, 97.5),
        "delta_severity_mae": np.abs(y - b).mean() - np.abs(y - a).mean(),
        "delta_mae_ci_low": np.percentile(d_mae, 2.5), "delta_mae_ci_high": np.percentile(d_mae, 97.5),
    })
loeo_deltas = pd.DataFrame(delta_rows)
loeo_deltas.to_csv(LOEO_DIR / "loeo_paired_deltas.csv", index=False)
print("Team model - post-only on each held-out event (positive delta macro-F1 / negative delta MAE favour the team model):")
display(loeo_deltas.round(4))

# ---- Summary over folds ----
d = loeo_deltas["delta_macro_f1"].to_numpy()
n_folds = len(d)
t_half = stats.t.ppf(0.975, n_folds - 1) * d.std(ddof=1) / np.sqrt(n_folds) if n_folds > 1 else np.nan
wins = int((d > 0).sum())
sign_p = stats.binomtest(wins, int((d != 0).sum()), 0.5).pvalue if (d != 0).any() else np.nan
pooled = {}
for model_name in LOEO_MODELS:
    labels, probabilities = frame_arrays(loeo_predictions[loeo_predictions["model"] == model_name])
    pooled[model_name] = summarize(labels, probabilities)
summary_e12 = pd.Series({
    "folds": n_folds,
    "equal_event_mean_macro_f1_post": loeo_deltas["macro_f1_post"].mean(),
    "equal_event_mean_macro_f1_team": loeo_deltas["macro_f1_team"].mean(),
    "equal_event_mean_delta_macro_f1": d.mean(),
    "delta_ci_low (t, over folds)": d.mean() - t_half,
    "delta_ci_high (t, over folds)": d.mean() + t_half,
    "folds_team_better": wins,
    "folds_ci_above_zero": int((loeo_deltas["delta_f1_ci_low"] > 0).sum()),
    "folds_ci_below_zero": int((loeo_deltas["delta_f1_ci_high"] < 0).sum()),
    "sign_test_p_two_sided": sign_p,
    "equal_event_mean_delta_severity_mae": loeo_deltas["delta_severity_mae"].mean(),
    "pooled_macro_f1_post (building-weighted)": pooled[BASELINE]["macro_f1"],
    "pooled_macro_f1_team (building-weighted)": pooled[TEAM]["macro_f1"],
    "pooled_severity_mae_post": pooled[BASELINE]["severity_mae"],
    "pooled_severity_mae_team": pooled[TEAM]["severity_mae"],
})
summary_e12.to_frame("value").to_csv(LOEO_DIR / "loeo_summary.csv")
print("Summary over folds:")
display(summary_e12.to_frame("value").round(4))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
order = loeo_deltas.sort_values("delta_macro_f1")["held_out"].tolist()
plot = loeo_deltas.set_index("held_out").loc[order]
x = np.arange(len(order))
axes[0].bar(x - 0.2, plot["macro_f1_post"], 0.4, label="post-only")
axes[0].bar(x + 0.2, plot["macro_f1_team"], 0.4, label="team model")
axes[0].set_xticks(x, [e.replace("-", "\n", 1) for e in order], fontsize=8)
axes[0].set_ylabel("Held-out macro-F1")
axes[0].legend()
axes[0].set_title("Macro-F1 on each held-out development event")
axes[1].errorbar(x, plot["delta_macro_f1"],
                 yerr=[plot["delta_macro_f1"] - plot["delta_f1_ci_low"], plot["delta_f1_ci_high"] - plot["delta_macro_f1"]],
                 fmt="o", capsize=4)
axes[1].axhline(0, color="grey", lw=1)
axes[1].set_xticks(x, [e.replace("-", "\n", 1) for e in order], fontsize=8)
axes[1].set_ylabel("Δ macro-F1 (team − post-only)")
axes[1].set_title("Paired difference with 95% scene-bootstrap CI")
plt.tight_layout()
plt.savefig(LOEO_DIR / "loeo_macro_f1.png", dpi=150)
plt.show()
''')

md(r'''
## 5. Failure hypotheses F2 and F3

**F3 (event-specific appearance).** Held-out flood events (hurricane-florence,
midwest-flooding) vs the other six: macro-F1 and recall of minor and major
damage, the classes the main-run models miss on Harvey.

**F2 (label-prior shift).** For each fold: the difference between the
held-out event's major-damage share and the fold's training major-damage
share, the total-variation distance between the two class mixes, and
major-damage recall. Spearman correlations over 8 folds are descriptive only.
''')

code(r'''
# ---- F3 ----
f3 = loeo_per_class[loeo_per_class["class"].isin(["minor-damage", "major-damage"])].pivot_table(
    index="held_out", columns=["model", "class"], values="recall")
f3.columns = [f"{m}_{c.split('-')[0]}_recall" for m, c in f3.columns]
f3 = loeo_metrics.pivot(index="held_out", columns="model", values="macro_f1").add_suffix("_macro_f1").join(f3)
f3["flood"] = f3.index.isin(FLOOD_EVENTS)
f3.to_csv(LOEO_DIR / "loeo_f3_flood_vs_other.csv")
print("F3: flood vs other held-out events:")
display(f3.round(3))
display(f3.groupby("flood").mean().round(3))

# ---- F2 ----
f2_rows = []
for held_out in FOLD_EVENTS:
    row = composition_df.set_index("held_out").loc[held_out]
    held = np.array([row[f"held_out_{c}"] for c in CLASS_NAMES], dtype=float)
    train = np.array([row[f"train_{c}"] for c in CLASS_NAMES], dtype=float)
    held_share, train_share = held / held.sum(), train / train.sum()
    entry = {"held_out": held_out,
             "major_share_held_out": held_share[2], "major_share_train": train_share[2],
             "major_share_gap": held_share[2] - train_share[2],
             "class_mix_tv_distance": 0.5 * np.abs(held_share - train_share).sum()}
    for model_name in LOEO_MODELS:
        r = loeo_per_class[(loeo_per_class["held_out"] == held_out) & (loeo_per_class["model"] == model_name)
                           & (loeo_per_class["class"] == "major-damage")]
        entry[f"{model_name}_major_recall"] = float(r["recall"].iloc[0])
        entry[f"{model_name}_major_n"] = int(r["n"].iloc[0])
    f2_rows.append(entry)
f2 = pd.DataFrame(f2_rows)
f2.to_csv(LOEO_DIR / "loeo_f2_prior_shift.csv", index=False)
print("F2: class-mix gap vs major-damage recall:")
display(f2.round(3))
for model_name in LOEO_MODELS:
    for gap in ("major_share_gap", "class_mix_tv_distance"):
        ok = f2[f"{model_name}_major_recall"].notna()
        if ok.sum() >= 3:
            rho, p = stats.spearmanr(f2.loc[ok, gap], f2.loc[ok, f"{model_name}_major_recall"])
            print(f"{model_name}: Spearman(major recall, {gap}) = {rho:.2f} (p = {p:.2f}, n = {int(ok.sum())})")
''')

if CONCLUSIONS.is_file():
    md(CONCLUSIONS.read_text(encoding="utf-8"))
else:
    md(r'''
## 6. How to read these results

1. **H1 beyond the test event:** apply the reading rule above to the summary
   over folds (equal-event mean Δ macro-F1 and its CI).
2. **Consistency:** count the folds in which the team model wins and the folds
   whose paired CI excludes zero; check whether the result depends on
   events with very small classes (sensitivity column).
3. **F3:** compare minor- and major-damage recall on the flood folds with the
   other folds.
4. **F2:** check whether major-damage recall falls as the held-out class mix
   moves away from the training mix.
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

"""Generates 05_e10_size_padding.ipynb: E10, validation results by building size and crop padding.

The notebook loads the frozen pipeline from the main full-run notebook, predicts the
validation events with the 15 main-run checkpoints (no training), and stratifies
validation macro-F1 by building-size quartile and by padded vs unpadded crops.
The frozen test events are not used. Outputs go to xbd_results/e10_size_padding/.

Usage (from the repository root): python scripts/build_e10_size_padding.py notebooks/05_e10_size_padding.ipynb
"""
import json
import sys
import uuid
from pathlib import Path

CELLS = []
CONCLUSIONS = Path(__file__).with_name("e10_conclusions.md")


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# E10: validation results by building size and crop padding

### Team 11 | DATA 255 | companion to `02_main_experiment.ipynb`

**Question (failure hypothesis F4 in the progress report).** Are tiny
buildings and crops padded at the image border harder to classify? In the
main run, 20.6% of buildings sit at the minimum crop side (32 px before
resizing to 128 px) and 15.4% of crops extend past the image edge and are
padded with black.

**Design (fixed before any stratified result was computed).**

| Item | Choice |
|---|---|
| Data | the main-run **validation** events (hurricane-matthew, socal-fire). The frozen test events are not used. |
| Models | all 5 main-run models × 3 seeds, loaded from the main-run checkpoints; no training |
| Size strata | quartiles of the longer side of the post-disaster polygon's bounding box, computed on the validation buildings |
| Padding strata | padded = the post-disaster crop square extends past the 1024 × 1024 image, the definition used in the progress report |
| Metric | macro-F1 over the classes present in the stratum (§9 policy), with per-class recall and class counts; mean ± SD over 3 seeds |
| Confounding checks | class mix and event mix of each stratum; size quartiles within each validation event separately |

**Reading rule (fixed in advance).** F4 is supported if macro-F1 in the
smallest size quartile (or the padded stratum) is lower than in the largest
quartile (or the unpadded stratum) for every ResNet-18 model and seed, and
the gap persists within each validation event, so it is not explained by
event mix alone.

**Caveat.** The checkpoints were selected on these validation events, so
absolute scores are slightly optimistic. The comparison between strata is
what E10 tests.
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
assert SMOKE_TEST is False, "E10 must start from the full-run configuration."
assert "rebuilding index" not in main_output.stdout, "Image paths could not be relocated."
print("Indexed buildings:", f"{len(index_df):,}", "| crop cache:", CACHE_PATH.name, "| device:", DEVICE)
''')

md(r'''
## 2. Strata on the validation buildings
''')

code(r'''
MAIN_DIR = OUTPUT_DIR
E10_DIR = MAIN_DIR / "e10_size_padding"
E10_DIR.mkdir(exist_ok=True)
IMAGE_SIDE = 1024
with Image.open(val_df["post_image"].iloc[0]) as image:
    assert image.size == (IMAGE_SIDE, IMAGE_SIDE), image.size

strata_df = val_df.reset_index(drop=True).copy()
strata_df["longest_side_px"] = np.maximum(strata_df["post_bbox_w"], strata_df["post_bbox_h"])
strata_df["size_quartile"] = pd.qcut(strata_df["longest_side_px"], 4, labels=["Q1 (smallest)", "Q2", "Q3", "Q4 (largest)"])
half = strata_df["crop_side"] / 2
strata_df["padded"] = (
    (strata_df["post_center_x"] - half < 0) | (strata_df["post_center_y"] - half < 0)
    | (strata_df["post_center_x"] + half > IMAGE_SIDE) | (strata_df["post_center_y"] + half > IMAGE_SIDE)
)
strata_df["min_crop"] = strata_df["crop_side"] == MIN_CROP

edges = strata_df.groupby("size_quartile", observed=True)["longest_side_px"].agg(["min", "max", "median"])
print("Longest polygon side (source pixels) per size quartile:")
display(edges.round(1))


def stratum_profile(column):
    counts = pd.crosstab(strata_df[column], strata_df["label"]).reindex(columns=list(CLASS_NAMES), fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0).add_suffix(" share")
    events = pd.crosstab(strata_df[column], strata_df["event"], normalize="index").add_suffix(" share")
    return pd.concat([counts.sum(axis=1).rename("buildings"), counts, shares, events], axis=1)


profiles = {column: stratum_profile(column) for column in ("size_quartile", "padded", "min_crop")}
for column, profile in profiles.items():
    profile.to_csv(E10_DIR / f"profile_{column}.csv")
    print(f"Class and event mix by {column}:")
    display(profile.round(3))
print("Padded crops by size quartile (share):")
display(pd.crosstab(strata_df["size_quartile"], strata_df["padded"], normalize="index").round(3))
''')

md(r'''
## 3. Validation predictions from the main-run checkpoints

Each checkpoint is loaded only if its saved configuration matches the
main run's, so these are exactly the models reported in the main notebook.
''')

code(r'''
val_loader = make_loader(strata_df)
prediction_frames = []
for seed in SEEDS:
    for model_name in MODEL_SPECS:
        checkpoint = MAIN_DIR / f"{model_name}_seed{seed}.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["config"] == {**RUN_CONFIG, "model": model_name, "seed": seed}, checkpoint.name
        model = make_model(model_name).to(DEVICE)
        model.load_state_dict(saved["state_dict"])
        logits, labels, _, positions = predict(model, val_loader)
        assert (positions == np.arange(len(strata_df))).all()
        best = max(row["validation_macro_f1"] for row in saved["history"])
        score = macro_f1(labels, logits.argmax(axis=1))
        assert abs(score - best) < 1e-3, f"{checkpoint.name}: validation macro-F1 {score:.4f} vs logged {best:.4f}"
        prediction_frames.append(pd.DataFrame({
            "row": positions, "model": model_name, "seed": seed, "label_id": labels,
            "predicted_id": logits.argmax(axis=1),
        }))
        del model
val_predictions = pd.concat(prediction_frames, ignore_index=True)
val_predictions = val_predictions.merge(
    strata_df[["event", "scene", "uid", "label", "longest_side_px", "size_quartile", "padded", "min_crop"]]
    .rename_axis("row").reset_index(), on="row")
val_predictions["predicted"] = val_predictions["predicted_id"].map(ID_TO_CLASS)
val_predictions.drop(columns=["row", "label_id", "predicted_id"]).to_csv(E10_DIR / "validation_predictions.csv", index=False)
print(f"{val_predictions.groupby(['model', 'seed']).ngroups} model-seed runs; every checkpoint reproduces its logged validation macro-F1.")
''')

md(r'''
## 4. Macro-F1 by stratum
''')

code(r'''
def stratum_metrics(frame, column):
    rows = []
    for (model_name, seed, value), group in frame.groupby(["model", "seed", column], observed=True, sort=False):
        y = group["label"].map(CLASS_TO_ID).to_numpy()
        p = group["predicted"].map(CLASS_TO_ID).to_numpy()
        _, recall, _, support = precision_recall_fscore_support(y, p, labels=np.arange(NUM_CLASSES), zero_division=0)
        rows.append({"model": model_name, "seed": seed, "stratum": str(value), "n": len(group),
                     "macro_f1": macro_f1(y, p), "accuracy": float((y == p).mean()),
                     **{f"recall_{s}": (recall[i] if support[i] else np.nan) for i, s in enumerate(SHORT_NAMES)}})
    return pd.DataFrame(rows)


def mean_sd(table):
    summary = table.groupby(["model", "stratum"], sort=False).agg(
        n=("n", "first"), macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        **{f"recall_{s}": (f"recall_{s}", "mean") for s in SHORT_NAMES})
    return summary.reindex(list(MODEL_SPECS), level="model")


results = {}
for column in ("size_quartile", "padded", "min_crop"):
    table = stratum_metrics(val_predictions, column)
    table.to_csv(E10_DIR / f"metrics_by_{column}_per_seed.csv", index=False)
    results[column] = table
    summary = mean_sd(table)
    summary.to_csv(E10_DIR / f"metrics_by_{column}.csv")
    print(f"Validation macro-F1 by {column} (mean ± SD over 3 seeds; recall is the seed mean):")
    display(summary.round(3))

# Size quartiles and padding within each validation event (event-mix check).
within_event = {}
for column in ("size_quartile", "padded"):
    tables = [stratum_metrics(frame, column).assign(event=event) for event, frame in val_predictions.groupby("event")]
    within_event[column] = pd.concat(tables, ignore_index=True)
    within_event[column].to_csv(E10_DIR / f"metrics_by_{column}_within_event_per_seed.csv", index=False)
    within_summary = within_event[column].groupby(["event", "model", "stratum"], sort=False)["macro_f1"].agg(["mean", "std"]).unstack("stratum")
    print(f"Macro-F1 by {column} within each validation event (mean, SD over seeds):")
    display(within_summary.round(3))

fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
for ax, column in zip(axes, ("size_quartile", "padded")):
    summary = results[column].groupby(["model", "stratum"], sort=False)["macro_f1"].agg(["mean", "std"]).reset_index()
    strata = list(dict.fromkeys(summary["stratum"]))
    x = np.arange(len(strata))
    width = 0.8 / len(MODEL_SPECS)
    for k, model_name in enumerate(MODEL_SPECS):
        part = summary[summary["model"] == model_name].set_index("stratum").loc[strata]
        ax.bar(x + (k - 2) * width, part["mean"], width, yerr=part["std"], capsize=2, label=model_name)
    ax.set_xticks(x, strata if column == "size_quartile" else ["unpadded" if s == "False" else "padded" for s in strata])
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("By building-size quartile" if column == "size_quartile" else "By crop padding")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(E10_DIR / "e10_macro_f1_by_stratum.png", dpi=150)
plt.show()

# Reading-rule check: is the smallest/padded stratum worse for every ResNet-18 model and seed?
def rule_row(table, low, high):
    t = table[table["model"].str.startswith("resnet18")].pivot_table(index=["model", "seed"], columns="stratum", values="macro_f1")
    return {"runs": len(t), "runs_low_stratum_worse": int((t[low] < t[high]).sum()),
            "mean_gap_high_minus_low": float((t[high] - t[low]).mean())}


checks = {}
for column, low, high in (("size_quartile", "Q1 (smallest)", "Q4 (largest)"), ("padded", "True", "False")):
    checks[f"{column} (pooled)"] = rule_row(results[column], low, high)
    for event, frame in within_event[column].groupby("event"):
        checks[f"{column} within {event}"] = rule_row(frame, low, high)
checks_df = pd.DataFrame(checks).T
checks_df.to_csv(E10_DIR / "e10_reading_rule.csv")
print("Reading rule (ResNet-18 models x seeds):")
display(checks_df)
''')

if CONCLUSIONS.is_file():
    md(CONCLUSIONS.read_text(encoding="utf-8"))
else:
    md(r'''
## 5. How to read these results

1. **Size:** compare macro-F1 in the smallest and largest quartiles for every
   model and seed, and check the class mix of each quartile.
2. **Padding:** compare padded with unpadded crops in the same way.
3. **Event mix:** check that the size gap appears within each validation
   event, not only when the events are pooled.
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

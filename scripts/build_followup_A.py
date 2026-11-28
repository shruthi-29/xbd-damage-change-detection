"""Generates 03_followup_A_posthoc.ipynb: post-hoc follow-up A (no retraining).

Usage (from the repository root): python scripts/build_followup_A.py notebooks/03_followup_A_posthoc.ipynb
"""
import json
import sys
import uuid

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Follow-up A: post-hoc calibration, class-score adjustment and seed ensembles

### Team 11 | DATA 255 | companion to `02_main_experiment.ipynb`

**Status of this analysis (state it in the report).** The team decided on this
follow-up **after** seeing the main test results. It is therefore reported
**in addition to** the main results, never instead of them. To limit leakage:

- No model is retrained. The 15 frozen checkpoints from the main run
  (5 models x 3 seeds) and the frozen event split are reused unchanged.
- Every parameter introduced here (temperatures, per-class score offsets,
  abstention thresholds) is fitted on the **validation events only**
  (hurricane-matthew, socal-fire).
- The test events (guatemala-volcano, hurricane-harvey) are evaluated with the
  validation-fitted parameters. Because this follow-up was prompted by the main
  test results, these numbers are exploratory, not a fresh confirmatory test.

**What is tested.**

| Method | What it changes | Fitted on validation |
|---|---|---|
| Temperature scaling | Confidence only. Predictions (argmax) are unchanged, so macro-F1 and MAE cannot move | One scalar `T` per model and seed, minimising validation negative log-likelihood |
| Per-class score adjustment | Decision rule: `argmax(log p_T + b)` | Offsets `b` for minor, major and destroyed (no-damage fixed at 0), maximising validation macro-F1 |
| Seed ensemble | Averages the probabilities of the three seeds of a model | Nothing (ensemble members are the existing checkpoints) |

The ensemble also gives a second uncertainty estimate for H2: disagreement
between independently trained networks (deep-ensemble uncertainty), compared
with head-only MC dropout from §11 of the main notebook.
''')

md(r'''
## 1. Load the frozen pipeline from the main notebook

This executes the main notebook's code cells **up to the definition of the
training function** (configuration, index, frozen split, crop cache, model
definitions, prediction helpers). Nothing is trained: checkpoints are loaded
directly below, and loading fails if a checkpoint's saved configuration does
not match the main run exactly.
''')

code(r'''
import json
from pathlib import Path

from IPython.utils.capture import capture_output

MAIN_NOTEBOOK = Path.cwd() / "02_main_experiment.ipynb"  # run from notebooks/
main_cells = [
    "".join(cell["source"])
    for cell in json.loads(MAIN_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    if cell["cell_type"] == "code"
]
last = next(i for i, source in enumerate(main_cells) if "def train_model(" in source)
with capture_output() as main_output:  # the main notebook's own outputs are not repeated here
    for source in main_cells[: last + 1]:
        exec(source, globals())
plt.close("all")

# Metric and uncertainty helpers from §9 and §11: import only their function
# definitions (not the evaluation code in those cells), so the definitions are
# identical to the main run.
import ast

for marker in ("def expected_calibration_error(", "def mc_dropout_predict("):
    tree = ast.parse(next(source for source in main_cells if marker in source))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<main-notebook helpers>", "exec"), globals())

assert SMOKE_TEST is False, "Follow-up A must use the full-run configuration."
print(f"Loaded main pipeline ({last + 1} code cells). Device: {DEVICE}")
print(f"Validation events: {sorted(val_df['event'].unique())} | {len(val_df):,} buildings")
print(f"Test events:       {sorted(test_df['event'].unique())} | {len(test_df):,} buildings")
''')

md(r'''
## 2. Validation and test logits from the frozen checkpoints

Logits are computed once and cached to `xbd_results/posthoc_A/`. The raw test
metrics are checked against `summary_across_seeds.csv` from the main run, to
confirm that the checkpoints and data are exactly those of the main results.
''')

code(r'''
POSTHOC_DIR = OUTPUT_DIR / "posthoc_A"
POSTHOC_DIR.mkdir(exist_ok=True)
LOGITS_PATH = POSTHOC_DIR / "val_test_logits.npz"

if LOGITS_PATH.is_file():
    cached = np.load(LOGITS_PATH)
    LOGITS = {
        (split_name, model_name, int(seed)): cached[f"{split_name}|{model_name}|{seed}"]
        for split_name in ("val", "test") for model_name in MODEL_SPECS for seed in SEEDS
    }
    val_labels, test_labels = cached["val_labels"], cached["test_labels"]
    print(f"Loaded cached logits from {LOGITS_PATH.name}")
else:
    val_loader, test_loader = make_loader(val_df), make_loader(test_df)
    LOGITS = {}
    for seed in SEEDS:
        for model_name in MODEL_SPECS:
            checkpoint = OUTPUT_DIR / f"{model_name}_seed{seed}.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved.get("config") != {**RUN_CONFIG, "model": model_name, "seed": seed}:
                raise RuntimeError(f"{checkpoint.name} does not match the main-run configuration.")
            model = make_model(model_name, pretrained=False)
            model.load_state_dict(saved["state_dict"])
            for split_name, loader in (("val", val_loader), ("test", test_loader)):
                logits, labels, _, positions = predict(model, loader)
                assert np.array_equal(positions, np.arange(len(positions)))  # unshuffled, frame order
                LOGITS[(split_name, model_name, seed)] = logits
                if split_name == "val":
                    val_labels = labels
                else:
                    test_labels = labels
            del model
            torch.cuda.empty_cache()
            print(f"Logits computed: {model_name}, seed {seed}")
    np.savez_compressed(
        LOGITS_PATH,
        val_labels=val_labels,
        test_labels=test_labels,
        **{f"{s}|{m}|{seed}": v for (s, m, seed), v in LOGITS.items()},
    )

test_events = test_df["event"].to_numpy()
val_events = val_df["event"].to_numpy()

main_summary = pd.read_csv(OUTPUT_DIR / "summary_across_seeds.csv").set_index("model")
for model_name in MODEL_SPECS:
    f1s = [macro_f1(test_labels, LOGITS[("test", model_name, s)].argmax(1)) for s in SEEDS]
    reported = main_summary.loc[model_name, "macro_f1_mean"]
    assert abs(np.mean(f1s) - reported) < 2e-3, (model_name, np.mean(f1s), reported)
print("Raw test macro-F1 reproduces the main run for every model.")
''')

md(r'''
## 3. Fitting rules (validation only)

- **Temperature:** `T` minimises validation negative log-likelihood over
  `0.05 <= T <= 20` (bounded scalar search).
- **Class-score offsets:** coordinate ascent over a grid
  (-4 to +4 in steps of 0.05) for minor, major and destroyed, 6 rounds,
  maximising validation macro-F1. No-damage stays at 0 because only
  differences between offsets matter.
- **Ensemble:** mean of the three seeds' probabilities. For the
  temperature-scaled ensemble, each member is scaled with its own
  validation-fitted `T` before averaging.
''')

code(r'''
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax


def probs_from(logits, temperature=1.0, offsets=None):
    scores = np.asarray(logits, dtype=np.float64) / temperature
    if offsets is not None:
        scores = scores + offsets
    return np.exp(log_softmax(scores, axis=1))


def nll(probabilities, labels):
    return float(-np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, None)).mean())


def fit_temperature(logits, labels):
    logits = np.asarray(logits, dtype=np.float64)
    objective = lambda t: -log_softmax(logits / t, axis=1)[np.arange(len(labels)), labels].mean()
    return float(minimize_scalar(objective, bounds=(0.05, 20.0), method="bounded").x)


OFFSET_GRID = np.round(np.arange(-4.0, 4.0001, 0.05), 2)


def fit_offsets(log_probs, labels, rounds=6):
    """Per-class additive offsets on log-probabilities, maximising macro-F1 (no-damage fixed at 0)."""
    offsets = np.zeros(NUM_CLASSES)
    best = macro_f1(labels, log_probs.argmax(1))
    for _ in range(rounds):
        improved = False
        for class_id in range(1, NUM_CLASSES):
            for value in OFFSET_GRID:
                trial = offsets.copy()
                trial[class_id] = value
                score = macro_f1(labels, (log_probs + trial).argmax(1))
                if score > best + 1e-9:
                    best, offsets, improved = score, trial, True
        if not improved:
            break
    return offsets, best


def evaluate(probabilities, labels):
    predictions = probabilities.argmax(1)
    recall = precision_recall_fscore_support(
        labels, predictions, labels=np.arange(NUM_CLASSES), zero_division=0
    )[1]
    return {
        "macro_f1": macro_f1(labels, predictions),
        "severity_mae": float(np.abs(labels - predictions).mean()),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "qwk": safe_qwk(labels, predictions),
        "accuracy": accuracy_score(labels, predictions),
        "ece": expected_calibration_error(probabilities, labels),
        "nll": nll(probabilities, labels),
        **{f"recall_{short}": float(r) for short, r in zip(SHORT_NAMES, recall)},
    }
''')

md(r'''
## 4. Per-seed results: raw vs temperature-scaled vs score-adjusted

Each model and seed gets its own validation-fitted `T` and offsets. The
`validation_macro_f1` column shows the fit on validation; the test columns are
the single evaluation on held-out events.
''')

code(r'''
METHODS = ("raw", "temperature", "temperature + class offsets")
FITTED = {}
seed_records = []
for model_name in MODEL_SPECS:
    for seed in SEEDS:
        val_logits, test_logits = LOGITS[("val", model_name, seed)], LOGITS[("test", model_name, seed)]
        temperature = fit_temperature(val_logits, val_labels)
        offsets, val_f1_adjusted = fit_offsets(np.log(probs_from(val_logits, temperature)), val_labels)
        FITTED[(model_name, seed)] = {"temperature": temperature, "offsets": offsets}
        variants = {
            "raw": (probs_from(val_logits), probs_from(test_logits)),
            "temperature": (probs_from(val_logits, temperature), probs_from(test_logits, temperature)),
            "temperature + class offsets": (
                probs_from(val_logits, temperature, offsets), probs_from(test_logits, temperature, offsets)
            ),
        }
        for method, (val_probs, test_probs) in variants.items():
            seed_records.append(
                {
                    "model": model_name, "seed": seed, "method": method,
                    "temperature": temperature if method != "raw" else 1.0,
                    "offset_minor": offsets[1] if method.endswith("offsets") else 0.0,
                    "offset_major": offsets[2] if method.endswith("offsets") else 0.0,
                    "offset_destroyed": offsets[3] if method.endswith("offsets") else 0.0,
                    "validation_macro_f1": macro_f1(val_labels, val_probs.argmax(1)),
                    "validation_ece": expected_calibration_error(val_probs, val_labels),
                    **evaluate(test_probs, test_labels),
                }
            )

seed_results_df = pd.DataFrame(seed_records)
seed_results_df.to_csv(POSTHOC_DIR / "posthoc_per_seed.csv", index=False)

fitted_df = pd.DataFrame(
    [{"model": m, "seed": s, "temperature": v["temperature"],
      **{f"offset_{short}": v["offsets"][i] for i, short in enumerate(SHORT_NAMES)}}
     for (m, s), v in FITTED.items()]
)
fitted_df.to_csv(POSTHOC_DIR / "posthoc_fitted_parameters.csv", index=False)
print("Validation-fitted parameters:")
display(fitted_df.round(3))

summary_cols = ["validation_macro_f1", "macro_f1", "severity_mae", "balanced_accuracy", "ece", "nll",
                "recall_none", "recall_minor", "recall_major", "recall_destroyed"]
seed_summary = seed_results_df.groupby(["model", "method"], sort=False)[summary_cols].agg(["mean", "std"])
seed_summary.to_csv(POSTHOC_DIR / "posthoc_per_seed_summary.csv")
print("Test results, mean and SD over 3 seeds (validation macro-F1 shown for comparison):")
display(seed_summary.round(4))
''')

md(r'''
## 5. Seed ensembles

One ensemble per model (3 members each), so there is no across-seed variance
for these rows. Uncertainty for comparisons comes from the scene-level paired
bootstrap below.
''')

code(r'''
def ensemble(split_name, model_name, scaled):
    members = []
    for seed in SEEDS:
        temperature = FITTED[(model_name, seed)]["temperature"] if scaled else 1.0
        members.append(probs_from(LOGITS[(split_name, model_name, seed)], temperature))
    members = np.stack(members)  # (seeds, rows, classes)
    return members.mean(0), members


ENSEMBLES = {}
ensemble_records = []
for model_name in MODEL_SPECS:
    for scaled in (False, True):
        val_mean, val_members = ensemble("val", model_name, scaled)
        test_mean, test_members = ensemble("test", model_name, scaled)
        label = "ensemble (temperature-scaled members)" if scaled else "ensemble (raw members)"
        ENSEMBLES[(model_name, label)] = (val_mean, test_mean, val_members, test_members)
        ensemble_records.append(
            {"model": model_name, "method": label,
             "validation_macro_f1": macro_f1(val_labels, val_mean.argmax(1)),
             **evaluate(test_mean, test_labels)}
        )
    # Class offsets on the temperature-scaled ensemble, fitted on validation.
    val_mean, test_mean, _, _ = ENSEMBLES[(model_name, "ensemble (temperature-scaled members)")]
    offsets, _ = fit_offsets(np.log(np.clip(val_mean, 1e-12, None)), val_labels)
    adjust = lambda p: np.exp(log_softmax(np.log(np.clip(p, 1e-12, None)) + offsets, axis=1))
    label = "ensemble (temperature-scaled) + class offsets"
    ENSEMBLES[(model_name, label)] = (adjust(val_mean), adjust(test_mean), None, None)
    ensemble_records.append(
        {"model": model_name, "method": label,
         "offset_minor": offsets[1], "offset_major": offsets[2], "offset_destroyed": offsets[3],
         "validation_macro_f1": macro_f1(val_labels, adjust(val_mean).argmax(1)),
         **evaluate(adjust(test_mean), test_labels)}
    )

ensemble_df = pd.DataFrame(ensemble_records)
ensemble_df.to_csv(POSTHOC_DIR / "posthoc_ensembles.csv", index=False)
print("Seed-ensemble test results:")
display(ensemble_df.round(4))
''')

md(r'''
## 6. Do the H1 comparisons and ablations change?

The same scene-level paired bootstrap as §9 of the main notebook (1,000
resamples of test scenes, identical resamples for every model). Computed for
(a) each seed after its own validation-fitted class offsets, and (b) the
temperature-scaled ensembles with and without offsets. Temperature alone
cannot change predictions, so it is not repeated here.
''')

code(r'''
test_scenes = test_df["scene"].to_numpy()
_, scene_ids = np.unique(test_scenes, return_inverse=True)
scene_groups = [np.flatnonzero(scene_ids == k) for k in range(scene_ids.max() + 1)]
rng = np.random.default_rng(RANDOM_SEED)
BOOT = [
    np.concatenate([scene_groups[k] for k in rng.integers(0, len(scene_groups), size=len(scene_groups))])
    for _ in range(BOOTSTRAP_RESAMPLES)
]


def paired_delta(pred_baseline, pred_variant):
    d_f1 = [macro_f1(test_labels[s], pred_variant[s]) - macro_f1(test_labels[s], pred_baseline[s]) for s in BOOT]
    d_mae = [np.abs(test_labels[s] - pred_variant[s]).mean() - np.abs(test_labels[s] - pred_baseline[s]).mean()
             for s in BOOT]
    return {
        "delta_macro_f1": macro_f1(test_labels, pred_variant) - macro_f1(test_labels, pred_baseline),
        "delta_f1_ci_low": np.percentile(d_f1, 2.5), "delta_f1_ci_high": np.percentile(d_f1, 97.5),
        "delta_severity_mae": np.abs(test_labels - pred_variant).mean() - np.abs(test_labels - pred_baseline).mean(),
        "delta_mae_ci_low": np.percentile(d_mae, 2.5), "delta_mae_ci_high": np.percentile(d_mae, 97.5),
    }


def adjusted_test_preds(model_name, seed):
    fit = FITTED[(model_name, seed)]
    return probs_from(LOGITS[("test", model_name, seed)], fit["temperature"], fit["offsets"]).argmax(1)


comparison_records = []
for comparison, (baseline, variant) in COMPARISONS.items():
    for seed in SEEDS:
        comparison_records.append(
            {"comparison": comparison, "setting": f"per seed + class offsets", "seed": seed,
             **paired_delta(adjusted_test_preds(baseline, seed), adjusted_test_preds(variant, seed))}
        )
    for label in ("ensemble (temperature-scaled members)", "ensemble (temperature-scaled) + class offsets"):
        comparison_records.append(
            {"comparison": comparison, "setting": label, "seed": "all",
             **paired_delta(ENSEMBLES[(baseline, label)][1].argmax(1), ENSEMBLES[(variant, label)][1].argmax(1))}
        )

posthoc_comparisons_df = pd.DataFrame(comparison_records)
posthoc_comparisons_df["f1_ci_excludes_zero"] = (
    (posthoc_comparisons_df["delta_f1_ci_low"] > 0) | (posthoc_comparisons_df["delta_f1_ci_high"] < 0)
)
posthoc_comparisons_df["mae_ci_excludes_zero"] = (
    (posthoc_comparisons_df["delta_mae_ci_low"] > 0) | (posthoc_comparisons_df["delta_mae_ci_high"] < 0)
)
posthoc_comparisons_df.to_csv(POSTHOC_DIR / "posthoc_comparisons.csv", index=False)
print("Paired differences (variant - baseline); positive delta F1 and negative delta MAE favour the variant:")
display(posthoc_comparisons_df.round(4))
''')

md(r'''
## 7. H2 follow-up: deep-ensemble uncertainty vs MC dropout

Team model (`SELECTED_MODEL`). The MC-dropout and deterministic rows are read
from the main run's `uncertainty_ablation.csv` (means over seeds). The
abstention threshold for each new method is again chosen on validation for
`TARGET_COVERAGE` and applied unchanged to test.

Ensemble uncertainty scores: mean max-probability, predictive entropy of the
mean, and mutual information (entropy of the mean minus mean member entropy,
i.e. disagreement between seeds).
''')

code(r'''
def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(-1)


def uncertainty_row(method, val_probs, val_certainty, test_probs, test_certainty, seeds="all"):
    test_pred = test_probs.argmax(1)
    correct = (test_pred == test_labels).astype(float)
    _, risk = risk_coverage(test_certainty, correct)
    threshold = np.quantile(val_certainty, 1 - TARGET_COVERAGE)
    accepted = test_certainty >= threshold
    return {
        "method": method, "seeds": seeds,
        "ece": expected_calibration_error(test_probs, test_labels),
        "aurc": float(risk.mean()),
        "error_detection_auroc": error_auroc(test_certainty, correct),
        "full_accuracy": correct.mean(),
        "test_coverage_at_threshold": accepted.mean(),
        "accepted_accuracy": correct[accepted].mean() if accepted.any() else float("nan"),
    }


h2_rows = []
main_uncertainty = pd.read_csv(OUTPUT_DIR / "uncertainty_ablation.csv")
for method, group in main_uncertainty.groupby("method", sort=False):
    h2_rows.append({"method": f"[main run] {method}", "seeds": "mean of 3",
                    **group[["ece", "aurc", "error_detection_auroc", "full_accuracy",
                             "test_coverage_at_threshold", "accepted_accuracy"]].mean().to_dict()})

per_seed_temp = []
for seed in SEEDS:
    T = FITTED[(SELECTED_MODEL, seed)]["temperature"]
    vp, tp = probs_from(LOGITS[("val", SELECTED_MODEL, seed)], T), probs_from(LOGITS[("test", SELECTED_MODEL, seed)], T)
    per_seed_temp.append(uncertainty_row("temperature-scaled max-prob", vp, vp.max(1), tp, tp.max(1), seeds=seed))
row = pd.DataFrame(per_seed_temp).drop(columns=["method", "seeds"]).mean().to_dict()
h2_rows.append({"method": "[follow-up] temperature-scaled max-prob", "seeds": "mean of 3", **row})

for label in ("ensemble (raw members)", "ensemble (temperature-scaled members)"):
    val_mean, test_mean, val_members, test_members = ENSEMBLES[(SELECTED_MODEL, label)]
    val_mi = entropy(val_mean) - entropy(val_members).mean(0)
    test_mi = entropy(test_mean) - entropy(test_members).mean(0)
    for score, vc, tc in (
        ("mean max-prob", val_mean.max(1), test_mean.max(1)),
        ("predictive entropy", -entropy(val_mean), -entropy(test_mean)),
        ("mutual information (seed disagreement)", -val_mi, -test_mi),
    ):
        h2_rows.append(uncertainty_row(f"[follow-up] {label}: {score}", val_mean, vc, test_mean, tc))

h2_df = pd.DataFrame(h2_rows)
h2_df.to_csv(POSTHOC_DIR / "posthoc_uncertainty.csv", index=False)
print(f"H2 follow-up on {SELECTED_MODEL} (threshold chosen on validation for {TARGET_COVERAGE:.0%} coverage):")
display(h2_df.round(4))
''')

md(r'''
## 8. Calibration by held-out event

Does post-hoc calibration fitted on the validation events transfer to each
test event? Team model; per-seed rows are averaged over seeds.
''')

code(r'''
event_rows = []
for event in sorted(set(test_events)):
    mask = test_events == event
    settings = {}
    for seed in SEEDS:
        logits = LOGITS[("test", SELECTED_MODEL, seed)][mask]
        settings.setdefault("raw (per seed)", []).append(probs_from(logits))
        settings.setdefault("temperature (per seed)", []).append(
            probs_from(logits, FITTED[(SELECTED_MODEL, seed)]["temperature"]))
    for label in ("ensemble (raw members)", "ensemble (temperature-scaled members)"):
        settings[label] = [ENSEMBLES[(SELECTED_MODEL, label)][1][mask]]
    for label, prob_list in settings.items():
        stats_rows = [
            {"accuracy": (p.argmax(1) == test_labels[mask]).mean(), "mean_confidence": p.max(1).mean(),
             "ece": expected_calibration_error(p, test_labels[mask])}
            for p in prob_list
        ]
        event_rows.append({"event": event, "n": int(mask.sum()), "setting": label,
                           **pd.DataFrame(stats_rows).mean().to_dict()})

event_df = pd.DataFrame(event_rows)
event_df.to_csv(POSTHOC_DIR / "posthoc_calibration_by_event.csv", index=False)
display(event_df.round(4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, event in zip(axes, sorted(set(test_events))):
    mask = test_events == event
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    seed = SEEDS[0]
    for name, probs in (
        ("raw", probs_from(LOGITS[("test", SELECTED_MODEL, seed)][mask])),
        ("temperature", probs_from(LOGITS[("test", SELECTED_MODEL, seed)][mask], FITTED[(SELECTED_MODEL, seed)]["temperature"])),
        ("ensemble (T-scaled)", ENSEMBLES[(SELECTED_MODEL, "ensemble (temperature-scaled members)")][1][mask]),
    ):
        xs, ys = reliability_points(probs, test_labels[mask])
        ax.plot(xs, ys, "o-", label=name)
    ax.set_title(f"{event} (n={mask.sum():,}); per-seed curves use seed {seed}")
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(POSTHOC_DIR / "posthoc_reliability_by_event.png", dpi=150)
plt.show()
''')

md(r'''
## 9. Questions for the team's write-up (to be answered by the team)

1. Did temperature scaling fitted on validation reduce test ECE, and did the
   reduction transfer to **both** held-out events?
2. Did validation-fitted class offsets raise test macro-F1 and major/destroyed
   recall? How much of the validation gain survived on test, and what does the
   gap say about the shift between validation and test events?
3. Do the H1 conclusions (pairing, representation ablation, feature-difference
   ablation) change once each model gets its own decision offsets, or when
   seeds are ensembled?
4. Is ensemble (seed-disagreement) uncertainty better than head-only MC
   dropout at calibration, error detection and selective prediction?
5. In the report, label all of this as a post-hoc follow-up decided after the
   main test evaluation, and keep the main results as the primary evidence.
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

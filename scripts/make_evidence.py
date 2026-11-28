"""Progress-report evidence: sanity checks, validation metrics, data checks and figures.

Loads the frozen pipeline from the main full-run notebook (no retraining of the
main models), runs the pipeline sanity checks, and writes:
  reports/progress_report/evidence.json   numbers quoted in the report
  reports/progress_report/figures/*.png   figures used in the report
Run from the repository root:  python scripts/make_evidence.py
"""
import ast
import contextlib
import io
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
DL = Path(__file__).resolve().parents[1]
OUT = DL / "reports" / "progress_report"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- pipeline
main_cells = [
    "".join(c["source"])
    for c in json.loads((DL / "notebooks" / "02_main_experiment.ipynb").read_text(encoding="utf-8"))["cells"]
    if c["cell_type"] == "code"
]
last = next(i for i, s in enumerate(main_cells) if "def train_model(" in s)
G = {"__name__": "pipeline"}
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    for source in main_cells[: last + 1]:
        exec(source, G)
    for marker in ("def expected_calibration_error(", "def mc_dropout_predict("):
        tree = ast.parse(next(s for s in main_cells if marker in s))
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        exec(compile(ast.Module(body=funcs, type_ignores=[]), "<helpers>", "exec"), G)
assert G["SMOKE_TEST"] is False

np, pd, torch, nn, plt = G["np"], G["pd"], G["torch"], G["nn"], G["plt"]
from sklearn.metrics import f1_score, mean_absolute_error

train_df, val_df, test_df = G["train_df"], G["val_df"], G["test_df"]
CLASS_NAMES, SHORT = G["CLASS_NAMES"], G["SHORT_NAMES"]
macro_f1, ece_fn = G["macro_f1"], G["expected_calibration_error"]
RES = G["OUTPUT_DIR"]
E = {}

# ---------------------------------------------------------------- data checks
def dist(frame):
    counts = frame["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    return {"n": int(len(frame)), "events": sorted(frame["event"].unique()),
            "scenes": int(frame["scene"].nunique()),
            "counts": {k: int(v) for k, v in counts.items()},
            "share": {k: round(float(v) / len(frame), 4) for k, v in counts.items()}}

E["splits"] = {name: dist(f) for name, f in (("train", train_df), ("validation", val_df), ("test", test_df))}
E["test_by_event"] = {ev: dist(g) for ev, g in test_df.groupby("event")}

sets = {n: f for n, f in (("train", train_df), ("validation", val_df), ("test", test_df))}
overlap = {}
for a in sets:
    for b in sets:
        if a < b:
            overlap[f"{a}-{b}"] = {
                "events": len(set(sets[a]["event"]) & set(sets[b]["event"])),
                "scenes": len(set(sets[a]["scene"]) & set(sets[b]["scene"])),
                "buildings": len(set(sets[a]["uid"]) & set(sets[b]["uid"])),
            }
E["leakage_overlap"] = overlap

index_df = G["index_df"]
cache_frame = G["cache_frame"]
longest = np.maximum(index_df["post_bbox_w"], index_df["post_bbox_h"])
E["data_quality"] = {
    "indexed_buildings": int(len(index_df)),
    "duplicate_scene_uid": int(index_df.duplicated(["scene", "uid"]).sum()),
    "uid_in_multiple_scenes": int((index_df.groupby("uid")["scene"].nunique() > 1).sum()),
    "crop_side_at_min": int((cache_frame["crop_side"] == G["MIN_CROP"]).sum()),
    "crop_side_at_max": int((cache_frame["crop_side"] == G["MAX_CROP"]).sum()),
    "min_crop": int(G["MIN_CROP"]), "max_crop": int(G["MAX_CROP"]),
    "tiny_buildings_lt10px": int((longest < 10).sum()),
    "median_longest_side_px": float(np.median(longest)),
    "crops_touching_image_edge": int(
        (
            (cache_frame["post_center_x"] - cache_frame["crop_side"] / 2 < 0)
            | (cache_frame["post_center_y"] - cache_frame["crop_side"] / 2 < 0)
            | (cache_frame["post_center_x"] + cache_frame["crop_side"] / 2 > 1024)
            | (cache_frame["post_center_y"] + cache_frame["crop_side"] / 2 > 1024)
        ).sum()
    ),
}
counts_by_event = pd.read_csv(RES / "event_class_counts.csv", index_col=0)
E["event_class_counts"] = counts_by_event.to_dict(orient="index")

# ---------------------------------------------------------------- tensor checks
DEVICE = G["DEVICE"]
loader = G["make_loader"](train_df.sample(256, random_state=0), shuffle=True, seed=0)
pre, post, labels, events, positions = next(iter(loader))
raw = np.asarray(G["CROPS"][train_df["cache_idx"].iloc[:64].to_numpy()])
E["tensor_check"] = {
    "pre_shape": list(pre.shape), "post_shape": list(post.shape), "dtype": str(pre.dtype),
    "labels_unique": sorted(int(x) for x in labels.unique()),
    "cache_dtype": str(raw.dtype), "cache_shape_per_building": list(raw.shape[1:]),
    "cache_min": int(raw.min()), "cache_max": int(raw.max()),
    "normalised_channel_mean": [round(float(v), 3) for v in post.mean(dim=(0, 2, 3))],
    "normalised_channel_std": [round(float(v), 3) for v in post.std(dim=(0, 2, 3))],
    "pre_post_mean_abs_diff": round(float((pre - post).abs().mean()), 3),
}

# ---------------------------------------------------------------- initial loss
weights = G["class_weights"](train_df)
criterion = nn.CrossEntropyLoss(weight=weights)
val_loader = G["make_loader"](val_df.sample(512, random_state=0))
E["initial_loss"] = {"expected_ln4": round(float(np.log(4)), 4)}
for name in G["MODEL_SPECS"]:
    G["seed_everything"](0)
    model = G["make_model"](name)
    model.eval()
    losses = []
    with torch.no_grad():
        for p, q, y, _, _ in val_loader:
            losses.append(float(criterion(model(p.to(DEVICE), q.to(DEVICE)).float(), y.to(DEVICE))))
    E["initial_loss"][name] = round(float(np.mean(losses)), 4)
    del model

# ---------------------------------------------------------------- overfit tiny batch
G["seed_everything"](0)
tiny = pd.concat([g.sample(16, random_state=0) for _, g in train_df.groupby("label_id")])
p, q, y, _, _ = next(iter(G["make_loader"](tiny)))
p, q, y = p.to(DEVICE), q.to(DEVICE), y.to(DEVICE)
model = G["make_model"]("resnet18_pair_absdiff")
opt = torch.optim.AdamW(model.parameters(), lr=G["LEARNING_RATE"], weight_decay=G["WEIGHT_DECAY"])
ce = nn.CrossEntropyLoss()
curve = []
for step in range(150):
    model.train()
    opt.zero_grad()
    loss = ce(model(p, q), y)
    loss.backward()
    opt.step()
    curve.append(float(loss))
model.eval()
with torch.no_grad():
    acc = float((model(p, q).argmax(1) == y).float().mean())
E["overfit_tiny_batch"] = {"n": int(len(y)), "steps": 150, "lr": G["LEARNING_RATE"],
                           "loss_first": round(curve[0], 4), "loss_last": round(curve[-1], 4),
                           "train_accuracy_eval_mode": round(acc, 4)}
del model
torch.cuda.empty_cache()

# ---------------------------------------------------------------- validation + test metrics
npz = np.load(RES / "posthoc_A" / "val_test_logits.npz")
val_labels, test_labels = npz["val_labels"], npz["test_labels"]
assert np.array_equal(val_labels, val_df["label_id"].to_numpy())
assert np.array_equal(test_labels, test_df["label_id"].to_numpy())
softmax = G["softmax_np"]
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

rows, metric_check = [], []
for model_name in G["MODEL_SPECS"]:
    for seed in G["SEEDS"]:
        for split, labels_ in (("validation", val_labels), ("test", test_labels)):
            probs = softmax(npz[f"{'val' if split == 'validation' else 'test'}|{model_name}|{seed}"])
            pred = probs.argmax(1)
            rec = precision_recall_fscore_support(labels_, pred, labels=np.arange(4), zero_division=0)[1]
            rows.append({"model": model_name, "seed": seed, "split": split,
                         "macro_f1": macro_f1(labels_, pred),
                         "severity_mae": float(np.abs(labels_ - pred).mean()),
                         "ece": ece_fn(probs, labels_),
                         "balanced_accuracy": balanced_accuracy_score(labels_, pred),
                         "accuracy": float((pred == labels_).mean()),
                         **{f"recall_{s}": float(r) for s, r in zip(SHORT, rec)}})
            present = np.unique(labels_)
            metric_check.append(abs(macro_f1(labels_, pred) - f1_score(labels_, pred, labels=present, average="macro")))
            metric_check.append(abs(float(np.abs(labels_ - pred).mean()) - mean_absolute_error(labels_, pred)))
metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "val_test_metrics_per_seed.csv", index=False)


def ece_reference(probs, labels, bins=15):
    """Independent ECE implementation (histogram binning) to cross-check the notebook's ECE."""
    conf = probs.max(1)
    correct = probs.argmax(1) == labels
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


ece_diffs = []
for model_name in G["MODEL_SPECS"]:
    for seed in G["SEEDS"]:
        probs = softmax(npz[f"val|{model_name}|{seed}"])
        ece_diffs.append(abs(ece_fn(probs, val_labels) - ece_reference(probs, val_labels)))
E["metric_check"] = {"max_abs_diff_macro_f1_and_mae_vs_sklearn": float(max(metric_check)),
                     "max_abs_diff_ece_vs_independent": float(max(ece_diffs)),
                     "comparisons": len(metric_check) + len(ece_diffs)}

summary = metrics.groupby(["split", "model"], sort=False).agg(["mean", "std"])
E["metrics_mean_sd"] = {
    f"{split}|{model}": {f"{m}_{s}": round(float(summary.loc[(split, model), (m, s)]), 4)
                         for m in ["macro_f1", "severity_mae", "ece", "balanced_accuracy", "accuracy",
                                   "recall_none", "recall_minor", "recall_major", "recall_destroyed"]
                         for s in ("mean", "std")}
    for split, model in summary.index
}

# trivial baselines
def trivial(labels_, train_share, rng):
    always = np.zeros_like(labels_)
    prior = rng.choice(4, size=len(labels_), p=train_share)
    return {"always_no_damage_macro_f1": macro_f1(labels_, always),
            "always_no_damage_accuracy": float((always == labels_).mean()),
            "always_no_damage_mae": float(np.abs(labels_ - always).mean()),
            "prior_random_macro_f1": macro_f1(labels_, prior),
            "prior_random_mae": float(np.abs(labels_ - prior).mean())}


train_share = train_df["label_id"].value_counts(normalize=True).sort_index().to_numpy()
rng = np.random.default_rng(0)
E["trivial"] = {"validation": trivial(val_labels, train_share, rng), "test": trivial(test_labels, train_share, rng)}
E["trivial"]["test_harvey_always_no_damage_accuracy"] = float(
    (test_labels[test_df["event"].to_numpy() == "hurricane-harvey"] == 0).mean())

# costs and time
costs = pd.read_csv(RES / "model_costs.csv")
E["model_costs"] = costs.to_dict(orient="records")
hist = pd.read_csv(RES / "training_history.csv")
hist_v2 = pd.read_csv(RES / "recipe_v2" / "training_history.csv")
E["train_minutes_per_run"] = (hist.groupby(["model", "seed"])["seconds"].sum() / 60).groupby("model").mean().round(1).to_dict()
E["train_gpu_hours_total_v1"] = round(float(hist["seconds"].sum() / 3600), 2)
E["train_gpu_hours_total_v2"] = round(float(hist_v2["seconds"].sum() / 3600), 2)
best = hist.loc[hist.groupby(["model", "seed"])["validation_macro_f1"].idxmax()]
E["best_epochs"] = {f"{r.model}|{r.seed}": int(r.epoch) for r in best.itertuples()}

# error structure (team model, test, all seeds)
team = "resnet18_pair_absdiff"
adj, far, conf_err, conf_ok = [], [], [], []
for seed in G["SEEDS"]:
    probs = softmax(npz[f"test|{team}|{seed}"])
    pred = probs.argmax(1)
    err = pred != test_labels
    dist_ = np.abs(pred - test_labels)
    adj.append(float((dist_[err] == 1).mean()))
    conf_err.append(float(probs.max(1)[err].mean()))
    conf_ok.append(float(probs.max(1)[~err].mean()))
E["team_error_structure"] = {"adjacent_share_of_errors": round(float(np.mean(adj)), 3),
                             "mean_conf_errors": round(float(np.mean(conf_err)), 3),
                             "mean_conf_correct": round(float(np.mean(conf_ok)), 3)}

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7})

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
colors = {"resnet18_post": "#4C78A8", "resnet18_pair_absdiff": "#E45756"}
labels_map = {"resnet18_post": "ResNet-18 post-only", "resnet18_pair_absdiff": "Team model [post, |post-pre|]"}
for name, color in colors.items():
    for i, seed in enumerate(G["SEEDS"]):
        h = hist[(hist.model == name) & (hist.seed == seed)]
        lab = labels_map[name] if i == 0 else None
        axes[0].plot(h.epoch, h.train_loss, color=color, alpha=0.8, lw=1.2, label=lab)
        axes[1].plot(h.epoch, h.validation_macro_f1, color=color, alpha=0.8, lw=1.2, label=lab)
        b = h.loc[h.validation_macro_f1.idxmax()]
        axes[1].scatter(b.epoch, b.validation_macro_f1, color=color, s=14, zorder=3)
axes[0].set(xlabel="epoch", ylabel="training loss (weighted CE)", title="Training loss (3 seeds each)")
axes[1].set(xlabel="epoch", ylabel="validation macro-F1", title="Validation macro-F1 (dot = selected checkpoint)")
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(FIG / "curves.png", dpi=200)
plt.close()

# Confusion matrices (team model, seed 42)
seed = G["SEEDS"][0]
val_pred = softmax(npz[f"val|{team}|{seed}"]).argmax(1)
test_pred = softmax(npz[f"test|{team}|{seed}"]).argmax(1)
test_ev = test_df["event"].to_numpy()
panels = [("Validation (matthew + socal-fire)", val_labels, val_pred)]
for ev, title in (("guatemala-volcano", "Test: guatemala-volcano"), ("hurricane-harvey", "Test: hurricane-harvey")):
    m = test_ev == ev
    panels.append((title, test_labels[m], test_pred[m]))
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
for ax, (title, yt, yp) in zip(axes, panels):
    cm = np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=6,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(4), SHORT, fontsize=7)
    ax.set_yticks(range(4), SHORT, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_title(f"{title}\nmacro-F1 {macro_f1(yt, yp):.3f}, n={len(yt):,}", fontsize=7.5)
axes[0].set_ylabel("true")
plt.tight_layout()
plt.savefig(FIG / "confusion.png", dpi=200)
plt.close()

# Annotated examples: randomly sampled (seed 0) from outcome groups
groups = [
    ("validation", "socal-fire", 3, 3, "Success"),
    ("test", "hurricane-harvey", 0, 0, "Success"),
    ("test", "guatemala-volcano", 3, 3, "Success"),
    ("test", "hurricane-harvey", 3, 3, "Success"),
    ("test", "hurricane-harvey", 2, 0, "Failure"),
    ("test", "hurricane-harvey", 1, 0, "Failure"),
    ("test", "hurricane-harvey", 3, 0, "Failure"),
    ("test", "guatemala-volcano", 1, 2, "Failure"),
]
rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, 8, figsize=(7.2, 2.55))
picked = []
for k, (split, event, true_c, pred_c, kind) in enumerate(groups):
    frame = val_df if split == "validation" else test_df
    probs = softmax(npz[f"{'val' if split == 'validation' else 'test'}|{team}|{seed}"])
    pred = probs.argmax(1)
    cand = np.flatnonzero((frame["event"].to_numpy() == event) & (frame["label_id"].to_numpy() == true_c) & (pred == pred_c))
    i = int(rng.choice(cand))
    pair = np.asarray(G["CROPS"][frame["cache_idx"].iloc[i]])
    r, c = divmod(k, 4)
    for v, view in enumerate(("pre", "post")):
        ax = axes[r, c * 2 + v]
        ax.imshow(pair[v])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#2E7D32" if kind == "Success" else "#C62828")
            spine.set_linewidth(2)
        ax.set_title(view, fontsize=6.5, pad=1.5)
    axes[r, c * 2].text(
        1.0, -0.08,
        f"({chr(97 + k)}) {kind}: {event.split('-')[1] if '-' in event else event}\n"
        f"true {SHORT[true_c]} | pred {SHORT[pred_c]} ({probs[i].max():.2f})",
        transform=axes[r, c * 2].transAxes, ha="center", va="top", fontsize=6.2)
    picked.append({"panel": chr(97 + k), "split": split, "event": event, "true": SHORT[true_c],
                   "pred": SHORT[pred_c], "confidence": round(float(probs[i].max()), 3),
                   "scene": frame["scene"].iloc[i], "candidates": int(len(cand))})
plt.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.12, wspace=0.05, hspace=0.62)
plt.savefig(FIG / "examples.png", dpi=220)
plt.close()
E["examples"] = picked

(OUT / "evidence.json").write_text(json.dumps(E, indent=2, default=str), encoding="utf-8")
print(json.dumps(E, indent=1, default=str))

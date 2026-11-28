"""Generate the revised Team 11 xBD notebook as valid .ipynb JSON."""
import json
import sys
import uuid

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


# ---------------------------------------------------------------------------
md(r'''
# Uncertainty-Aware Change Detection for Building-Damage Assessment
### Team 11 | DATA 255 | xBD paired satellite imagery

**Research question.** Does explicitly modelling visual change between pre- and
post-disaster building crops improve four-class damage classification and
prediction reliability on disaster events held out during training?

**Hypotheses.**
- **H1:** A shared-weight (Siamese) paired model with an absolute feature
  difference achieves higher macro-F1 and lower ordinal severity MAE than a
  post-disaster-only model and a simple pre/post concatenation model.
- **H2:** Uncertainty estimates identify difficult or corrupted cases;
  abstaining on the least certain predictions improves accuracy among
  accepted predictions and reveals calibration differences across disaster
  events.

**Evidence.** Event-disjoint test results; macro-F1 with scene-level bootstrap
confidence intervals; per-class precision/recall; ordinal severity MAE;
expected calibration error; risk–coverage curves with a validation-chosen
abstention threshold; per-event results; robustness under corruptions;
qualitative error analysis. Mixed or negative results still answer the
research question.

This notebook contains **no fabricated results**: every table and figure is
produced by running the cells on the local xBD archive.

> The xBD dataset is for research use under CC BY-NC-SA 4.0. This system is a
> triage aid for human review, **not** a structural-safety determination.
''')

md(r'''
### Map from course requirements to notebook sections

| Requirement (course guideline / Team 11 proposal) | Where it is addressed |
|---|---|
| Focused question and testable hypotheses | Top of notebook; tested in §9 (H1) and §11 (H2) |
| Dataset audit, inputs, labels, licensing | §3–§4 |
| Event-disjoint train/validation/test split, leakage prevention | §5 (split frozen to `event_split.json` before training) |
| Validation for model selection and thresholds; test kept for final evaluation | §7 (checkpoint by validation macro-F1), §11 (abstention threshold from validation) |
| Reference baseline / strong baseline / team investigation | §7 model table |
| Main comparison | §8–§9: post-only vs concatenation vs absolute-difference |
| ≥ 2 controlled ablations | §9: representation ablation, feature-difference ablation; §11: uncertainty ablation |
| Robustness / generalization analysis | §10 per-event results, §12 corruptions |
| Variability (three seeds) | `SEEDS`; §9 mean ± SD and 95% CI across seeds; §13 per-class variation |
| Conditions held constant | §7–§8 (same crops, optimiser, budget, split, checkpoint rule, evaluation code) |
| Metrics promised in proposal | Macro-F1, per-class P/R, severity MAE, ECE, risk–coverage, balanced accuracy, QWK, per-event, parameters, latency |
| Qualitative error analysis | §13 |
| Compute budget update after pilot run | §8 prints measured time and a full-run projection |
| Limitations, citations, team roles | §15 |

### Revision notes (changes from the first draft)
1. **Event split:** replaced the random event shuffle (which left one random
   event as the whole test set) with a deterministic, label-count-only rule:
   every damage class must have at least `MIN_EVAL_CLASS_COUNT` buildings in
   train, validation and test, with building shares closest to 70/15/15. No
   model output is used, so the rule cannot leak test performance. The split
   is saved and reused.
2. **Crops:** building crops are now sized from the polygon (with context)
   and **resized** to a fixed resolution, as stated in the proposal. Crops
   are cached once to a memory-mapped file, so training batches are shuffled
   across the whole training set instead of coming from a single scene.
3. **Row alignment:** every batch carries its row index, so error examples,
   prediction files and bootstrap resamples refer to the correct building.
4. **Feature-difference ablation:** added `resnet18_pair_concat_absdiff`
   (`[pre, post, |post − pre|]`). Compared with `resnet18_pair_concat`
   (`[pre, post]`), only the explicit difference term changes.
5. **Uncertainty analysis** now uses the team model (`SELECTED_MODEL`), all
   seeds, entropy and mutual-information scores, AURC, error-detection AUROC,
   an abstention threshold chosen on validation, per-event calibration, and
   uncertainty under corruption.
6. **Metrics:** added balanced accuracy, quadratic weighted kappa, scene-level
   bootstrap CIs, paired bootstrap differences for every comparison, mean ±
   SD and t-based 95% CIs across seeds, and latency with warm-up.
7. **Environment:** on machines with an NVIDIA driver, PyTorch is installed
   from the CUDA wheel index (the default Windows wheel is CPU-only).
''')

md(r'''
## 1. Reproducibility and environment

Run top to bottom. The dependency cell installs only missing packages into
the active kernel's Python. If PyTorch is missing and an NVIDIA driver is
present, it installs the CUDA 12.8 build. If a GPU is present but PyTorch has
no CUDA support, the cell stops instead of silently training on the CPU.
''')

code(r'''
import importlib.util
import os
import platform
import shutil
import subprocess
import sys

LIGHTWEIGHT_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "PIL": "Pillow",
    "matplotlib": "matplotlib",
    "sklearn": "scikit-learn",
    "scipy": "scipy",
    "tqdm": "tqdm",
}
missing = [
    package
    for module, package in LIGHTWEIGHT_PACKAGES.items()
    if importlib.util.find_spec(module) is None
]
if missing:
    print("Installing missing packages:", missing)
    subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)

if any(importlib.util.find_spec(module) is None for module in ("torch", "torchvision")):
    # The default PyPI wheel on Windows is CPU-only. Use the CUDA build when an
    # NVIDIA driver is installed so training runs on the GPU.
    command = [sys.executable, "-m", "pip", "install", "torch", "torchvision"]
    if shutil.which("nvidia-smi"):
        command += ["--index-url", "https://download.pytorch.org/whl/cu128"]
    print("Installing PyTorch:", " ".join(command[4:]))
    subprocess.run(command, check=True)

try:
    import numpy as np
    import pandas as pd
    import torch
    import torchvision
    import matplotlib.pyplot as plt
    from IPython.display import display
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
    from scipy import stats
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        precision_recall_fscore_support,
        roc_auc_score,
    )
    from tqdm.auto import tqdm
except Exception as exc:
    raise RuntimeError(
        "A required package failed to import. Restart the kernel after resolving "
        "the active-runtime PyTorch/torchvision compatibility issue."
    ) from exc

print("Python:", sys.version.split()[0], "| OS:", platform.platform())
print("PyTorch:", torch.__version__, "| torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
elif shutil.which("nvidia-smi"):
    raise RuntimeError(
        "An NVIDIA GPU is present but this PyTorch build has no CUDA support "
        "(probably the CPU-only wheel). Reinstall with:\n"
        "  pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128"
    )
else:
    print("CPU mode. Use a CUDA-enabled runtime for full training.")
''')

md(r'''
## 2. Experiment configuration and paths

The archive is expected at `data/train_images_labels_targets.tar` (or set
`XBD_ARCHIVE`). `SMOKE_TEST=True` runs a small end-to-end check with one seed
and capped, class-balanced subsets; switch it off for the real experiment
(three seeds, all buildings, 12 epochs). Smoke-test outputs go to
`xbd_results_smoke/` and the full run writes to `xbd_results/`, so a smoke test
cannot overwrite the main results. Every setting below is shared by all
models, which keeps the comparisons controlled.
''')

code(r'''
import hashlib
import itertools
import json
import math
import random
import re
import tarfile
import time
import warnings
from collections import Counter
from pathlib import Path

_CWD = Path.cwd().resolve()  # notebooks live in <repo>/notebooks
PROJECT_DIR = Path(os.environ.get("XBD_PROJECT_DIR", _CWD.parent if _CWD.name == "notebooks" else _CWD))
DATA_ARCHIVE = Path(os.environ.get("XBD_ARCHIVE", str(PROJECT_DIR / "data" / "train_images_labels_targets.tar")))
EXTRACT_DIR = Path(os.environ.get("XBD_EXTRACT_DIR", str(PROJECT_DIR / "data" / "xbd_extracted")))
# ---- Run mode ----
SMOKE_TEST = True
# Smoke tests write to their own folder, so they can never overwrite the main results.
OUTPUT_DIR = Path(os.environ.get(
    "XBD_OUTPUT_DIR", str(PROJECT_DIR / ("xbd_results_smoke" if SMOKE_TEST else "xbd_results"))
))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = (42,) if SMOKE_TEST else (42, 123, 2026)
MAX_TRAIN_ROWS = 1600 if SMOKE_TEST else None
MAX_VAL_ROWS = 400 if SMOKE_TEST else None
MAX_TEST_ROWS = 400 if SMOKE_TEST else None
EPOCHS = 2 if SMOKE_TEST else 12
RESUME_FROM_CHECKPOINTS = True  # reuse a checkpoint only if its saved config matches exactly

# ---- Building crops ----
IMAGE_SIZE = 128          # network input size after resizing
CROP_SCALE = 1.5          # crop side = CROP_SCALE x longer side of the post-polygon bounding box (adds context)
MIN_CROP, MAX_CROP = 32, 384  # limits on the square crop in source pixels, before resizing

# ---- Event-disjoint split ----
TARGET_SPLIT = (0.70, 0.15, 0.15)  # target building shares for train / validation / test
MIN_EVAL_CLASS_COUNT = 100         # every class needs at least this many buildings in each split
FIXED_SPLIT = None                 # optional manual override: {"validation": [...], "test": [...]}

# ---- Optimisation (identical for every model) ----
BATCH_SIZE = 64 if torch.cuda.is_available() else 16
NUM_WORKERS = 0  # notebook-defined datasets cannot be pickled by Windows worker processes
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
USE_IMAGENET_WEIGHTS = True

# ---- Uncertainty, robustness and statistics ----
SELECTED_MODEL = "resnet18_pair_absdiff"  # team investigation model used for H2
MC_DROPOUT_PASSES = 20 if SMOKE_TEST else 50
TARGET_COVERAGE = 0.80   # abstention operating point; its threshold is chosen on validation
MAX_ROBUSTNESS_ROWS = 256 if SMOKE_TEST else 2048
BOOTSTRAP_RESAMPLES = 200 if SMOKE_TEST else 1000

RANDOM_SEED = 42
CLASS_NAMES = ("no-damage", "minor-damage", "major-damage", "destroyed")
SHORT_NAMES = ("none", "minor", "major", "destroyed")
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = dict(enumerate(CLASS_NAMES))
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

if not DATA_ARCHIVE.is_file() and not (EXTRACT_DIR / "train" / "labels").is_dir():
    raise FileNotFoundError(
        f"Dataset archive not found: {DATA_ARCHIVE}. Edit DATA_ARCHIVE or set XBD_ARCHIVE."
    )
if DATA_ARCHIVE.is_file():
    print(f"Archive: {DATA_ARCHIVE} ({DATA_ARCHIVE.stat().st_size / 2**30:.2f} GiB)")
print("Extracted data:", EXTRACT_DIR)
print("Results:", OUTPUT_DIR)
print("Device:", DEVICE, "| Smoke test:", SMOKE_TEST, "| Seeds:", SEEDS, "| Epochs:", EPOCHS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
''')

md(r'''
## 3. Safe archive extraction and data audit

The TAR is treated as untrusted input. Extraction rejects absolute paths,
path traversal, links and special files. Existing extracted
`train/images`, `train/labels` and `train/targets` folders are reused.
''')

code(r'''
TRAIN_DIR = EXTRACT_DIR / "train"
required_dirs = [TRAIN_DIR / name for name in ("images", "labels", "targets")]


def safe_extract_tar(archive_path, destination):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    # "r:*" auto-detects compression: the supplied .tar is actually gzip-compressed.
    with tarfile.open(archive_path, mode="r:*") as archive:
        for member in tqdm(archive, desc="Extracting xBD archive"):
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe TAR member path: {member.name!r}")
            if not (member.isdir() or member.isfile()):
                raise ValueError(f"Links/special TAR members are not allowed: {member.name!r}")
            target = (destination / name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"TAR member escapes extraction directory: {member.name!r}")
            if member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise OSError(f"Could not read TAR member: {member.name!r}")
                with source, target.open("wb") as output:
                    while block := source.read(1024 * 1024):
                        output.write(block)
            else:
                target.mkdir(parents=True, exist_ok=True)


if not all(path.is_dir() for path in required_dirs):
    free_gib = shutil.disk_usage(PROJECT_DIR).free / 2**30
    print(f"Extracting archive ({free_gib:.0f} GiB free; about 9 GiB needed). This can take several minutes.")
    safe_extract_tar(DATA_ARCHIVE, EXTRACT_DIR)
else:
    print("Found extracted images, labels and targets; skipping extraction.")

for path in required_dirs:
    if not path.is_dir():
        raise FileNotFoundError(f"Expected xBD directory missing after extraction: {path}")

image_dir, label_dir, target_dir = required_dirs
print(
    "Files:",
    "images =", len(list(image_dir.glob("*.png"))),
    "| labels =", len(list(label_dir.glob("*.json"))),
    "| targets =", len(list(target_dir.glob("*.png"))),
)
''')

md(r'''
## 4. Building index and event metadata

One row is one building UID matched between a pre- and post-disaster scene.
The post-disaster `subtype` is the label. `un-classified` labels and
unmatched UIDs are counted and excluded from the four-class experiment. The
event is the xBD `disaster` identifier (for example `hurricane-harvey`). The
polygon's bounding box is stored so crops can be sized to the building.

**Note on counts:** each building appears in both the pre- and the
post-disaster JSON. The proposal's 325,574 "building records" counted both
files, so it is twice the number of buildings. This audit counts unique
post-disaster buildings (162,787, of which 159,794 are matched four-class
buildings), and the class counts are likewise half the proposal's figures.
Use these numbers in the report.
''')

code(r'''
INDEX_PATH = OUTPUT_DIR / "building_index.csv"
VALID_SUBTYPES = set(CLASS_TO_ID)
WKT_PAIR = re.compile(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")


def polygon_xy(feature):
    pairs = [(float(x), float(y)) for x, y in WKT_PAIR.findall(feature.get("wkt", ""))]
    if len(pairs) < 3:
        return None
    return pairs


def polygon_center(points):
    area_twice = 0.0
    cx_sum = 0.0
    cy_sum = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        cross = x1 * y2 - x2 * y1
        area_twice += cross
        cx_sum += (x1 + x2) * cross
        cy_sum += (y1 + y2) * cross
    if abs(area_twice) < 1e-8:
        xs, ys = zip(*points)
        return (sum(xs) / len(xs), sum(ys) / len(ys))
    return (cx_sum / (3.0 * area_twice), cy_sum / (3.0 * area_twice))


def scene_paths(stem):
    return (
        image_dir / f"{stem}_pre_disaster.png",
        image_dir / f"{stem}_post_disaster.png",
        label_dir / f"{stem}_pre_disaster.json",
        label_dir / f"{stem}_post_disaster.json",
    )


def build_index():
    rows = []
    audit = Counter()
    post_labels = sorted(label_dir.glob("*_post_disaster.json"))
    for post_path in tqdm(post_labels, desc="Indexing matched buildings"):
        stem = post_path.name.removesuffix("_post_disaster.json")
        pre_image, post_image, pre_path, _ = scene_paths(stem)
        audit["post_scenes"] += 1
        if not pre_path.is_file() or not pre_image.is_file() or not post_image.is_file():
            audit["missing_pair_files"] += 1
            continue
        try:
            post_data = json.loads(post_path.read_text(encoding="utf-8"))
            pre_data = json.loads(pre_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            audit["invalid_json"] += 1
            print(f"Skipping invalid annotation {post_path.name}: {exc}")
            continue

        pre_features = {
            item.get("properties", {}).get("uid"): item
            for item in pre_data.get("features", {}).get("xy", [])
            if item.get("properties", {}).get("feature_type") == "building"
            and item.get("properties", {}).get("uid")
        }
        metadata = post_data.get("metadata", {})
        event = metadata.get("disaster") or stem.rsplit("_", 1)[0]
        for feature in post_data.get("features", {}).get("xy", []):
            props = feature.get("properties", {})
            if props.get("feature_type") != "building":
                continue
            audit["post_buildings"] += 1
            subtype = props.get("subtype")
            if subtype not in VALID_SUBTYPES:
                audit[f"ignored_subtype:{subtype or 'missing'}"] += 1
                continue
            uid = props.get("uid")
            pre_feature = pre_features.get(uid)
            post_points = polygon_xy(feature)
            pre_points = polygon_xy(pre_feature) if pre_feature else None
            if not uid or post_points is None or pre_points is None:
                audit["unmatched_or_invalid_polygon"] += 1
                continue
            cx, cy = polygon_center(post_points)
            px, py = polygon_center(pre_points)
            xs = [x for x, _ in post_points]
            ys = [y for _, y in post_points]
            rows.append(
                {
                    "event": str(event),
                    "scene": stem,
                    "uid": str(uid),
                    "label": subtype,
                    "label_id": CLASS_TO_ID[subtype],
                    "pre_center_x": px,
                    "pre_center_y": py,
                    "post_center_x": cx,
                    "post_center_y": cy,
                    "post_bbox_w": max(xs) - min(xs),
                    "post_bbox_h": max(ys) - min(ys),
                    "pre_image": str(pre_image),
                    "post_image": str(post_image),
                }
            )
            audit["indexed_buildings"] += 1
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(
            "No matched labeled buildings were indexed. Check extraction paths and xBD annotation schema."
        )
    frame.to_csv(INDEX_PATH, index=False)
    return frame, audit


REQUIRED_INDEX_COLUMNS = {
    "event", "scene", "uid", "label", "label_id",
    "pre_center_x", "pre_center_y", "post_center_x", "post_center_y",
    "post_bbox_w", "post_bbox_h", "pre_image", "post_image",
}
if INDEX_PATH.is_file():
    index_df = pd.read_csv(INDEX_PATH, dtype={"uid": str, "scene": str, "event": str})
    if not REQUIRED_INDEX_COLUMNS.issubset(index_df.columns):
        print("Cached index schema is outdated; rebuilding it.")
        index_df, audit_counts = build_index()
    else:
        missing_images = ~index_df["pre_image"].map(lambda p: Path(p).is_file()) | ~index_df[
            "post_image"
        ].map(lambda p: Path(p).is_file())
        if missing_images.any():
            print(f"{int(missing_images.sum())} cached rows point to missing images; rebuilding index.")
            index_df, audit_counts = build_index()
        else:
            audit_counts = Counter({"cached_index_rows": len(index_df)})
else:
    index_df, audit_counts = build_index()

for column in ("event", "scene", "uid"):
    index_df[column] = index_df[column].astype(str)

print("Audit:", dict(audit_counts))
print("Indexed buildings:", f"{len(index_df):,}")
event_class_counts = (
    pd.crosstab(index_df["event"], index_df["label"]).reindex(columns=list(CLASS_NAMES), fill_value=0)
)
event_class_counts["total"] = event_class_counts.sum(axis=1)
event_class_counts.loc["ALL"] = event_class_counts.sum()
print("Buildings by event and damage class:")
display(event_class_counts)
event_class_counts.to_csv(OUTPUT_DIR / "event_class_counts.csv")
''')

md(r'''
## 5. Event-disjoint, leakage-safe split (frozen before training)

All buildings from one disaster stay in one partition. xBD's training set has
only about ten events, so a random 70/15/15 event shuffle can leave a single
event with almost no damage as the whole test set, which makes macro-F1
meaningless. Instead, every assignment with one or two validation events and
one or two test events is enumerated, and the rule keeps those in which
**every damage class has at least `MIN_EVAL_CLASS_COUNT` buildings in train,
validation and test**. Among those, it picks the assignment whose building
shares are closest to 70/15/15 (ties broken alphabetically).

The rule uses only label counts, never model results, so it cannot leak test
performance. The chosen split is written to `event_split.json` and reused on
every later run. Delete that file only if the team deliberately decides to
re-split before any final training.
''')

code(r'''
SPLIT_PATH = OUTPUT_DIR / "event_split.json"
ALL_EVENTS = sorted(index_df["event"].unique())


def choose_event_split(frame):
    counts = pd.crosstab(frame["event"], frame["label_id"]).reindex(
        columns=range(NUM_CLASSES), fill_value=0
    )
    events = sorted(counts.index)
    total = counts.to_numpy().sum()
    best = None
    for n_test in (1, 2):
        for test in itertools.combinations(events, n_test):
            remaining = [event for event in events if event not in test]
            for n_val in (1, 2):
                for val in itertools.combinations(remaining, n_val):
                    train = tuple(event for event in remaining if event not in val)
                    if not train:
                        continue
                    parts = [counts.loc[list(part)].sum(axis=0).to_numpy() for part in (train, val, test)]
                    if min(part.min() for part in parts) < MIN_EVAL_CLASS_COUNT:
                        continue
                    shares = [part.sum() / total for part in parts]
                    score = sum(abs(share - target) for share, target in zip(shares, TARGET_SPLIT))
                    candidate = (round(score, 9), test, val, train)
                    if best is None or candidate < best:
                        best = candidate
    if best is None:
        raise RuntimeError(
            f"No event split gives every damage class at least {MIN_EVAL_CLASS_COUNT} buildings in "
            "train, validation and test. Lower MIN_EVAL_CLASS_COUNT or set FIXED_SPLIT by hand "
            "using the per-event table above."
        )
    _, test, val, train = best
    return {
        "train": sorted(train),
        "validation": sorted(val),
        "test": sorted(test),
        "rule": (
            f"label-count rule: every class >= {MIN_EVAL_CLASS_COUNT} buildings per split; "
            f"building shares closest to {TARGET_SPLIT}"
        ),
    }


if FIXED_SPLIT is not None:
    unknown = (set(FIXED_SPLIT["validation"]) | set(FIXED_SPLIT["test"])) - set(ALL_EVENTS)
    if unknown:
        raise ValueError(f"FIXED_SPLIT names unknown events: {sorted(unknown)}")
    split = {
        "validation": sorted(FIXED_SPLIT["validation"]),
        "test": sorted(FIXED_SPLIT["test"]),
    }
    split["train"] = sorted(set(ALL_EVENTS) - set(split["validation"]) - set(split["test"]))
    split["rule"] = "manual FIXED_SPLIT"
elif SPLIT_PATH.is_file():
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    if sorted(split["train"] + split["validation"] + split["test"]) != ALL_EVENTS:
        print("Saved split does not match the indexed events; recomputing.")
        split = choose_event_split(index_df)
    else:
        print("Using frozen split from", SPLIT_PATH)
else:
    split = choose_event_split(index_df)
SPLIT_PATH.write_text(json.dumps(split, indent=2), encoding="utf-8")

train_events, val_events, test_events = (set(split[key]) for key in ("train", "validation", "test"))
assert not (train_events & val_events or train_events & test_events or val_events & test_events)
assert train_events | val_events | test_events == set(ALL_EVENTS)

full_train_df = index_df[index_df["event"].isin(train_events)].copy()
full_val_df = index_df[index_df["event"].isin(val_events)].copy()
full_test_df = index_df[index_df["event"].isin(test_events)].copy()
FULL_TRAIN_ROWS = len(full_train_df)


def cap_rows(frame, cap, seed=RANDOM_SEED):
    """Smoke test only: class-balanced subsample so every class appears."""
    if not cap or len(frame) <= cap:
        return frame.copy()
    per_class = max(1, cap // frame["label_id"].nunique())
    capped = pd.concat(
        [group.sample(n=min(per_class, len(group)), random_state=seed) for _, group in frame.groupby("label_id")]
    )
    return capped.sample(n=min(cap, len(capped)), random_state=seed)


train_df = cap_rows(full_train_df, MAX_TRAIN_ROWS)
val_df = cap_rows(full_val_df, MAX_VAL_ROWS)
test_df = cap_rows(full_test_df, MAX_TEST_ROWS)
if train_df.empty or val_df.empty or test_df.empty:
    raise RuntimeError("At least one split has no labeled buildings.")


def split_table(frames):
    rows = []
    for name, frame in frames.items():
        counts = frame["label"].value_counts().reindex(list(CLASS_NAMES), fill_value=0)
        rows.append(
            {
                "split": name,
                "events": ", ".join(sorted(frame["event"].unique())),
                "buildings": len(frame),
                "share_of_buildings": len(frame) / len(index_df),
                **counts.to_dict(),
            }
        )
    return pd.DataFrame(rows)


print("Split rule:", split["rule"])
print("Full event-disjoint partitions:")
full_split_table = split_table({"train": full_train_df, "validation": full_val_df, "test": full_test_df})
display(full_split_table)
full_split_table.to_csv(OUTPUT_DIR / "split_composition.csv", index=False)
if SMOKE_TEST:
    print("Rows used in this SMOKE TEST run (class-balanced caps):")
    display(split_table({"train": train_df, "validation": val_df, "test": test_df}).drop(columns="share_of_buildings"))
''')

md(r'''
## 6. Building crops: sized to the polygon, resized, cached once

Each crop is a square with side `CROP_SCALE ×` the longer side of the
post-disaster polygon's bounding box (clamped to `[MIN_CROP, MAX_CROP]`
pixels). The pre crop is centred on the pre-disaster annotation centre and
the post crop on the post-disaster annotation centre, with this common side
length. These are matched building-centred crops, not identical pixel
coordinates, and image registration accuracy is not measured. Both are resized to `IMAGE_SIZE × IMAGE_SIZE`. Out-of-image regions are
padded with black.

Crops for every row in this run are written once to a memory-mapped `.npy`
file (about 15 GB for all ~160k buildings at 128 px; much less in smoke-test
mode). Training batches can then be shuffled across the whole training set,
not grouped by scene. Training-only augmentation (flips, 90° rotations,
brightness) is applied identically to both views.
''')

code(r'''
def add_crop_side(frame):
    frame = frame.copy()
    longest = np.maximum(frame["post_bbox_w"].to_numpy(), frame["post_bbox_h"].to_numpy())
    frame["crop_side"] = np.clip(np.round(CROP_SCALE * longest), MIN_CROP, MAX_CROP).astype(int)
    return frame


def crop_resized(image, center_x, center_y, side, size=IMAGE_SIZE):
    side = int(side)
    left = int(round(center_x - side / 2))
    top = int(round(center_y - side / 2))
    crop = image.crop((left, top, left + side, top + side))  # PIL pads outside the image with black
    if crop.size != (side, side):
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(crop, (0, 0))
        crop = canvas
    return crop.resize((size, size), Image.BILINEAR)


cache_frame = pd.concat(
    [train_df.assign(split="train"), val_df.assign(split="validation"), test_df.assign(split="test")],
    ignore_index=True,
)
cache_frame = add_crop_side(cache_frame).sort_values(["scene", "uid"]).reset_index(drop=True)
cache_frame["cache_idx"] = np.arange(len(cache_frame))

CACHE_SIGNATURE = hashlib.sha1(
    json.dumps(
        {
            "image_size": IMAGE_SIZE,
            "crop_scale": CROP_SCALE,
            "crop_limits": [MIN_CROP, MAX_CROP],
            "keys": (cache_frame["scene"] + "/" + cache_frame["uid"]).tolist(),
        }
    ).encode("utf-8")
).hexdigest()[:12]
CACHE_PATH = OUTPUT_DIR / f"crops_{CACHE_SIGNATURE}.npy"
CACHE_DONE = OUTPUT_DIR / f"crops_{CACHE_SIGNATURE}.complete.json"


def build_crop_cache():
    n = len(cache_frame)
    need_gib = n * 2 * IMAGE_SIZE * IMAGE_SIZE * 3 / 2**30
    free_gib = shutil.disk_usage(OUTPUT_DIR).free / 2**30
    print(f"Caching {n:,} crop pairs: {need_gib:.1f} GiB needed, {free_gib:.1f} GiB free.")
    if need_gib > 0.9 * free_gib:
        raise OSError("Not enough free disk space for the crop cache. Free space or reduce IMAGE_SIZE.")
    crops = np.lib.format.open_memmap(
        CACHE_PATH, mode="w+", dtype=np.uint8, shape=(n, 2, IMAGE_SIZE, IMAGE_SIZE, 3)
    )
    for _, group in tqdm(cache_frame.groupby("scene", sort=False), desc="Caching crops by scene"):
        first = group.iloc[0]
        with Image.open(first["pre_image"]) as image:
            pre_scene = image.convert("RGB")
        with Image.open(first["post_image"]) as image:
            post_scene = image.convert("RGB")
        for row in group.itertuples(index=False):
            crops[row.cache_idx, 0] = np.asarray(
                crop_resized(pre_scene, row.pre_center_x, row.pre_center_y, row.crop_side)
            )
            crops[row.cache_idx, 1] = np.asarray(
                crop_resized(post_scene, row.post_center_x, row.post_center_y, row.crop_side)
            )
    crops.flush()
    del crops
    CACHE_DONE.write_text(json.dumps({"rows": n, "signature": CACHE_SIGNATURE}), encoding="utf-8")


cache_ready = CACHE_PATH.is_file() and CACHE_DONE.is_file() and (
    json.loads(CACHE_DONE.read_text(encoding="utf-8")).get("rows") == len(cache_frame)
)
if cache_ready:
    print("Reusing crop cache:", CACHE_PATH.name)
else:
    build_crop_cache()
CROPS = np.load(CACHE_PATH, mmap_mode="r")
print("Crop cache shape:", CROPS.shape)

cache_keys = cache_frame[["scene", "uid", "cache_idx", "crop_side"]]
train_df, val_df, test_df = (
    frame.drop(columns=["cache_idx", "crop_side"], errors="ignore").merge(cache_keys, on=["scene", "uid"], how="left")
    for frame in (train_df, val_df, test_df)
)
for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df)):
    if frame["cache_idx"].isna().any():
        raise RuntimeError(f"{name} rows missing from the crop cache.")
    frame["cache_idx"] = frame["cache_idx"].astype(int)


def mask_center(image):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    size = image.size[0] // 3
    left = (image.size[0] - size) // 2
    top = (image.size[1] - size) // 2
    draw.rectangle((left, top, left + size, top + size), fill=(0, 0, 0))
    return image


CORRUPTIONS = {
    "blur": lambda image: image.filter(ImageFilter.GaussianBlur(radius=1.5)),
    "brightness": lambda image: ImageEnhance.Brightness(image).enhance(0.7),
    "contrast": lambda image: ImageEnhance.Contrast(image).enhance(0.6),
    "haze": lambda image: Image.blend(image, Image.new("RGB", image.size, (200, 200, 200)), 0.35),
    "masked_region": mask_center,
}


def corrupt_pair(pre, post, kind):
    """Apply one controlled corruption identically to both views."""
    if kind in (None, "clean"):
        return pre, post
    if kind not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption: {kind}")
    return CORRUPTIONS[kind](pre), CORRUPTIONS[kind](post)


class BuildingPairDataset(torch.utils.data.Dataset):
    """Returns (pre, post, label, event, row_position) for each building."""

    def __init__(self, frame, corruption=None, augment=False):
        self.frame = frame.reset_index(drop=True)
        self.cache_idx = self.frame["cache_idx"].to_numpy()
        self.labels = self.frame["label_id"].to_numpy()
        self.events = self.frame["event"].astype(str).to_numpy()
        self.corruption = corruption
        self.augment = augment

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        pair = np.array(CROPS[self.cache_idx[index]])  # (2, H, W, 3) uint8 copy
        if self.augment:
            if random.random() < 0.5:
                pair = pair[:, :, ::-1]  # horizontal flip
            if random.random() < 0.5:
                pair = pair[:, ::-1]  # vertical flip
            pair = np.rot90(pair, random.randint(0, 3), axes=(1, 2))
            pair = np.clip(pair.astype(np.float32) * random.uniform(0.85, 1.15), 0, 255)
        if self.corruption:
            pre, post = corrupt_pair(
                Image.fromarray(pair[0].astype(np.uint8)),
                Image.fromarray(pair[1].astype(np.uint8)),
                self.corruption,
            )
            pair = np.stack([np.asarray(pre), np.asarray(post)])
        pair = (pair.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        pair = np.ascontiguousarray(pair.transpose(0, 3, 1, 2))
        tensor = torch.from_numpy(pair)
        return tensor[0], tensor[1], int(self.labels[index]), str(self.events[index]), index


def show_pair(row, title=None):
    pair = CROPS[int(row["cache_idx"])]
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].imshow(pair[0])
    axes[0].set_title("Pre-disaster")
    axes[1].imshow(pair[1])
    axes[1].set_title(title or f"Post-disaster: {row['label']}")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


print("Visual check: one training example per damage class")
for class_name in CLASS_NAMES:
    examples = train_df[train_df["label"] == class_name]
    if not examples.empty:
        row = examples.sample(1, random_state=RANDOM_SEED).iloc[0]
        show_pair(row, title=f"Post: {class_name} ({row['event']})")
''')

md(r'''
## 7. Models and controlled comparisons

All ResNet-18 variants use the same ImageNet-initialised backbone, which is
**shared** between the pre and post crops (Siamese), plus the same two-layer
head and dropout. Only the fusion of the two feature vectors changes:

| Model | Role (proposal) | Fused features |
|---|---|---|
| `small_cnn_post` | Reference baseline (from scratch, no pretrained weights) | post |
| `resnet18_post` | Strong baseline | post |
| `resnet18_pair_concat` | Paired fusion baseline | [pre, post] |
| `resnet18_pair_absdiff` | **Team investigation** | [post, \|post − pre\|] |
| `resnet18_pair_concat_absdiff` | Feature-difference ablation | [pre, post, \|post − pre\|] |

Controlled comparisons (§9):
- **Main comparison:** post-only vs concatenation vs absolute-difference.
- **Representation ablation:** `[pre, post]` vs `[post, |post − pre|]`, the
  proposal's "raw concatenation vs absolute feature-difference fusion".
- **Feature-difference ablation:** `[pre, post]` vs `[pre, post, |post − pre|]`.
  Only the explicit difference term is added. The classifier head's input
  grows from 1,024 to 1,536 features (about 0.13 M more parameters);
  everything else is identical.
- **Uncertainty ablation (§11):** deterministic softmax vs MC dropout on the
  same trained team model.

If pretrained weights are not cached, torchvision downloads them (network
needed). Set `USE_IMAGENET_WEIGHTS=False` only as a documented protocol change.
''')

code(r'''
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

MODEL_SPECS = {
    "small_cnn_post": "reference baseline (scratch CNN, post only)",
    "resnet18_post": "strong baseline (ResNet-18, post only)",
    "resnet18_pair_concat": "paired fusion baseline [pre, post]",
    "resnet18_pair_absdiff": "team investigation [post, |post-pre|]",
    "resnet18_pair_concat_absdiff": "feature-difference ablation [pre, post, |post-pre|]",
}
MAIN_COMPARISON = ("resnet18_post", "resnet18_pair_concat", "resnet18_pair_absdiff")
COMPARISONS = {  # (baseline, variant): positive delta macro-F1 / negative delta MAE favour the variant
    "H1 pairing: post-only -> team model": ("resnet18_post", "resnet18_pair_absdiff"),
    "H1 fusion: concat -> team model (representation ablation)": ("resnet18_pair_concat", "resnet18_pair_absdiff"),
    "Feature-difference ablation: [pre,post] -> [pre,post,|diff|]": ("resnet18_pair_concat", "resnet18_pair_concat_absdiff"),
    "Paired input: post-only -> concat": ("resnet18_post", "resnet18_pair_concat"),
    "Reference: scratch CNN -> ResNet-18 post-only": ("small_cnn_post", "resnet18_post"),
}
FUSION_DIMS = {"post": 512, "concat": 1024, "absdiff": 1024, "concat_absdiff": 1536}


class SmallPostCNN(nn.Module):
    def __init__(self, n_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def fused_features(self, pre, post):
        return self.features(post).flatten(1)

    def forward(self, pre, post):
        return self.head(self.fused_features(pre, post))


class ResNetPair(nn.Module):
    def __init__(self, mode, pretrained=True, dropout=0.3):
        super().__init__()
        if mode not in FUSION_DIMS:
            raise ValueError(f"Unknown ResNet mode: {mode}")
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        try:
            backbone = resnet18(weights=weights)
        except Exception as exc:
            raise RuntimeError(
                "Could not load ImageNet ResNet-18 weights. Enable network access/cache the "
                "weights, or set USE_IMAGENET_WEIGHTS=False and document this protocol change."
            ) from exc
        self.mode = mode
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(FUSION_DIMS[mode], 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )

    def encode(self, image):
        return self.backbone(image).flatten(1)

    def fused_features(self, pre, post):
        if self.mode == "post":
            return self.encode(post)
        # One shared-weight (Siamese) encoder processes both views in a single pass.
        pre_features, post_features = self.encode(torch.cat((pre, post), dim=0)).chunk(2, dim=0)
        difference = torch.abs(post_features - pre_features)
        if self.mode == "concat":
            return torch.cat((pre_features, post_features), dim=1)
        if self.mode == "absdiff":
            return torch.cat((post_features, difference), dim=1)
        return torch.cat((pre_features, post_features, difference), dim=1)

    def forward(self, pre, post):
        return self.head(self.fused_features(pre, post))


def make_model(name, pretrained=USE_IMAGENET_WEIGHTS):
    if name == "small_cnn_post":
        return SmallPostCNN().to(DEVICE)
    modes = {
        "resnet18_post": "post",
        "resnet18_pair_concat": "concat",
        "resnet18_pair_absdiff": "absdiff",
        "resnet18_pair_concat_absdiff": "concat_absdiff",
    }
    if name not in modes:
        raise KeyError(f"Unknown model: {name}")
    return ResNetPair(modes[name], pretrained=pretrained).to(DEVICE)


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


assert SELECTED_MODEL in MODEL_SPECS
display(pd.DataFrame({"model": list(MODEL_SPECS), "role": list(MODEL_SPECS.values())}))
''')

md(r'''
## 8. Training protocol and main runs

Held constant across every model: crops and augmentation, AdamW (learning
rate and weight decay), class-weighted cross-entropy with weights from the
**training split only**, batch size, epoch budget, event split, mixed
precision (CUDA only), and the checkpoint rule (best validation macro-F1).
Test events are not used until §9.

Checkpoints record the full configuration. With `RESUME_FROM_CHECKPOINTS`, a
checkpoint is reused only if that configuration matches exactly, so an
interrupted full run can continue without retraining finished models.

In smoke mode this is a pipeline check only and **must not be reported as
project evidence**. The cell prints measured training time and a projection
for the full run, so the compute budget can be updated after the pilot run.
''')

code(r'''
def macro_f1(labels, predictions):
    """Macro-F1 over the classes present in `labels` (same definition everywhere in this notebook)."""
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    cm = np.bincount(labels * NUM_CLASSES + predictions, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(NUM_CLASSES), where=denominator > 0)
    present = cm.sum(axis=1) > 0
    return float(f1[present].mean()) if present.any() else float("nan")


def make_loader(frame, shuffle=False, corruption=None, seed=RANDOM_SEED):
    dataset = BuildingPairDataset(frame, corruption=corruption, augment=shuffle)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def class_weights(frame):
    counts = frame["label_id"].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    weights = 1.0 / np.maximum(counts.to_numpy(dtype=np.float64), 1)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def train_one_epoch(model, loader, optimizer, scaler, criterion):
    model.train()
    total_loss, total_seen = 0.0, 0
    use_amp = DEVICE.type == "cuda"
    for pre, post, labels, _, _ in tqdm(loader, leave=False, desc="train"):
        pre = pre.to(DEVICE, non_blocking=True)
        post = post.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
            logits = model(pre, post)
            loss = criterion(logits.float(), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * labels.size(0)
        total_seen += labels.size(0)
    return total_loss / max(total_seen, 1)


@torch.no_grad()
def predict(model, loader):
    """Returns logits, labels, events and row positions (positions index the loader's frame)."""
    model.eval()
    logits_all, labels_all, events_all, positions_all = [], [], [], []
    for pre, post, labels, events, positions in tqdm(loader, leave=False, desc="predict"):
        pre = pre.to(DEVICE, non_blocking=True)
        post = post.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            logits = model(pre, post)
        logits_all.append(logits.float().cpu())
        labels_all.append(labels)
        events_all.extend(events)
        positions_all.append(positions)
    return (
        torch.cat(logits_all).numpy(),
        torch.cat(labels_all).numpy(),
        np.asarray(events_all),
        torch.cat(positions_all).numpy(),
    )


def softmax_np(logits):
    return torch.softmax(torch.from_numpy(np.asarray(logits, dtype=np.float32)), dim=1).numpy()


RUN_CONFIG = json.loads(
    json.dumps(
        {
            "smoke_test": SMOKE_TEST,
            "image_size": IMAGE_SIZE,
            "crop_scale": CROP_SCALE,
            "crop_limits": [MIN_CROP, MAX_CROP],
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "imagenet_weights": USE_IMAGENET_WEIGHTS,
            "split": split,
            "crop_cache": CACHE_SIGNATURE,
        }
    )
)
(OUTPUT_DIR / "run_config.json").write_text(json.dumps(RUN_CONFIG, indent=2), encoding="utf-8")


def train_model(model_name, seed, epochs=EPOCHS, train_frame=None, valid_frame=None):
    train_frame = train_df if train_frame is None else train_frame
    valid_frame = val_df if valid_frame is None else valid_frame
    checkpoint = OUTPUT_DIR / f"{model_name}_seed{seed}.pt"
    config = {**RUN_CONFIG, "model": model_name, "seed": seed}

    seed_everything(seed)
    model = make_model(model_name)
    if RESUME_FROM_CHECKPOINTS and checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("config") == config:
            model.load_state_dict(saved["state_dict"])
            print(f"Loaded matching checkpoint {checkpoint.name}")
            return model, saved["history"], checkpoint, saved.get("train_seconds", float("nan"))
        print(f"Checkpoint {checkpoint.name} has a different config; retraining.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_frame))
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    train_loader = make_loader(train_frame, shuffle=True, seed=seed)
    valid_loader = make_loader(valid_frame)
    best_score, best_state, history = -1.0, None, []
    run_started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion)
        valid_logits, valid_labels, _, _ = predict(model, valid_loader)
        score = macro_f1(valid_labels, valid_logits.argmax(axis=1))
        seconds = time.perf_counter() - started
        history.append({"epoch": epoch, "train_loss": loss, "validation_macro_f1": score, "seconds": seconds})
        print(
            f"{model_name} seed={seed} epoch={epoch}/{epochs} "
            f"loss={loss:.4f} validation_macro_f1={score:.4f} seconds={seconds:.1f}"
        )
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for {model_name}, seed={seed}.")
    train_seconds = time.perf_counter() - run_started
    model.load_state_dict(best_state)
    torch.save(
        {"config": config, "state_dict": best_state, "history": history, "train_seconds": train_seconds},
        checkpoint,
    )
    return model, history, checkpoint, train_seconds
''')

code(r'''
if SMOKE_TEST:
    print("SMOKE TEST: capped subsets and short training. Do not report as final results.")

trained_models, histories, checkpoints, train_seconds = {}, {}, {}, {}
for seed in SEEDS:
    for model_name in MODEL_SPECS:
        key = (model_name, seed)
        print(f"\nTraining {model_name} ({MODEL_SPECS[model_name]}), seed={seed}")
        model, history, checkpoint, seconds = train_model(model_name, seed)
        trained_models[key] = model
        histories[key] = history
        checkpoints[key] = checkpoint
        train_seconds[key] = seconds

history_df = pd.DataFrame(
    [{"model": m, "seed": s, **row} for (m, s), history in histories.items() for row in history]
)
history_df.to_csv(OUTPUT_DIR / "training_history.csv", index=False)
best_rows = history_df.loc[history_df.groupby(["model", "seed"])["validation_macro_f1"].idxmax()]
training_summary = best_rows.rename(
    columns={"epoch": "best_epoch", "validation_macro_f1": "best_validation_macro_f1"}
)[["model", "seed", "best_epoch", "best_validation_macro_f1"]]
training_summary["train_minutes"] = [train_seconds[(m, s)] / 60 for m, s in zip(training_summary.model, training_summary.seed)]
display(training_summary)

measured = [seconds for seconds in train_seconds.values() if np.isfinite(seconds)]
if measured:
    seconds_per_row_epoch = sum(measured) / (len(measured) * len(train_df) * EPOCHS)
    projected_hours = seconds_per_row_epoch * FULL_TRAIN_ROWS * 12 * 3 * len(MODEL_SPECS) / 3600
    print(
        f"Measured: {seconds_per_row_epoch * 1000:.2f} ms per training building per epoch (incl. validation). "
        f"Projected full run (all {FULL_TRAIN_ROWS:,} training buildings, 12 epochs, 3 seeds, "
        f"{len(MODEL_SPECS)} models): about {projected_hours:.1f} GPU-hours. "
        "Use this to update the proposal's compute estimate."
    )
''')

md(r'''
## 9. Test metrics, H1 evaluation and controlled ablations

**Primary metric:** macro-F1 (no-damage dominates xBD). **Label policy:** F1
is averaged over the classes present in the true labels of the evaluated
set. This equals scikit-learn's default (classes in the true or predicted
labels) and a fixed four-class average whenever all four classes are
present, as in every full validation/test partition, both test events and
every test bootstrap resample. On subsets missing a class (for example small
per-event slices of the robustness subset) the definitions differ, so such
subsets report class counts and are not compared as four-class scores.
**Secondary:** per-class precision/recall/F1, ordinal severity MAE (labels
0–3), expected calibration error (ECE, 15 bins). **Supplementary:** accuracy,
balanced accuracy, quadratic weighted kappa (QWK), per-event results.

**Statistics.**
- Across seeds: mean, SD and a t-based 95% CI.
- Within a seed: 95% bootstrap CIs that resample **whole scenes** (buildings
  in one scene are correlated).
- For each comparison, a **paired** bootstrap on the same resamples gives the
  difference variant − baseline. Positive Δ macro-F1 and negative Δ MAE
  favour the variant. Treat a difference as supported only if it is
  consistent across seeds and its CI excludes zero.
''')

code(r'''
def expected_calibration_error(probabilities, labels, bins=15):
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidence >= lower) & ((confidence < upper) if upper < 1 else (confidence <= upper))
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def safe_qwk(labels, predictions):
    if len(np.unique(np.concatenate([labels, predictions]))) < 2:
        return float("nan")
    return float(cohen_kappa_score(labels, predictions, labels=np.arange(NUM_CLASSES), weights="quadratic"))


def summarize(labels, probabilities):
    predictions = probabilities.argmax(axis=1)
    return {
        "n": int(len(labels)),
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": macro_f1(labels, predictions),
        "severity_mae": float(np.abs(labels - predictions).mean()),
        "qwk": safe_qwk(labels, predictions),
        "ece": expected_calibration_error(probabilities, labels),
    }


def metric_rows(model_name, seed, labels, probabilities, events):
    predictions = probabilities.argmax(axis=1)
    base = {"model": model_name, "seed": seed}
    rows = [{**base, "event": "ALL", "class": "ALL", **summarize(labels, probabilities)}]
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=np.arange(NUM_CLASSES), zero_division=0
    )
    for class_id, class_name in enumerate(CLASS_NAMES):
        rows.append(
            {
                **base, "event": "ALL", "class": class_name, "n": int(support[class_id]),
                "precision": precision[class_id], "recall": recall[class_id], "class_f1": f1[class_id],
            }
        )
    for event in sorted(set(events)):
        mask = events == event
        rows.append({**base, "event": event, "class": "ALL", **summarize(labels[mask], probabilities[mask])})
    return rows


test_loader = make_loader(test_df)
test_outputs = {}
metric_records = []
for key, model in trained_models.items():
    logits, labels, events, positions = predict(model, test_loader)
    probabilities = softmax_np(logits)
    test_outputs[key] = {
        "probs": probabilities,
        "preds": probabilities.argmax(axis=1),
        "labels": labels,
        "events": events,
        "positions": positions,
    }
    metric_records.extend(metric_rows(*key, labels, probabilities, events))

metrics_df = pd.DataFrame(metric_records)
metrics_df.to_csv(OUTPUT_DIR / "test_metrics_by_class_and_event.csv", index=False)
overall_df = metrics_df[(metrics_df["event"] == "ALL") & (metrics_df["class"] == "ALL")]
display(overall_df[["model", "seed", "n", "macro_f1", "severity_mae", "balanced_accuracy", "qwk", "accuracy", "ece"]].round(4))

# Row-level predictions for reproducibility and later analysis.
prediction_frames = []
for (model_name, seed), out in test_outputs.items():
    rows = test_df.iloc[out["positions"]][["event", "scene", "uid", "label"]].reset_index(drop=True)
    rows = rows.assign(
        model=model_name,
        seed=seed,
        predicted=[ID_TO_CLASS[int(i)] for i in out["preds"]],
        confidence=out["probs"].max(axis=1),
    )
    for class_id, class_name in enumerate(CLASS_NAMES):
        rows[f"p_{class_name}"] = out["probs"][:, class_id]
    prediction_frames.append(rows)
pd.concat(prediction_frames, ignore_index=True).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
''')

code(r'''
def mean_sd_ci(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(values) < 2:
        return float(values.mean()), float("nan"), float("nan")
    sd = values.std(ddof=1)
    return float(values.mean()), float(sd), float(stats.t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values)))


seed_rows = []
for model_name in MODEL_SPECS:
    subset = overall_df[overall_df["model"] == model_name]
    if subset.empty:
        continue
    row = {"model": model_name, "role": MODEL_SPECS[model_name], "seeds": len(subset)}
    for metric in ("macro_f1", "severity_mae", "balanced_accuracy", "qwk", "accuracy", "ece"):
        mean, sd, half_width = mean_sd_ci(subset[metric])
        row[f"{metric}_mean"] = mean
        row[f"{metric}_sd"] = sd
        row[f"{metric}_ci95_half"] = half_width
    seed_rows.append(row)
seed_summary_df = pd.DataFrame(seed_rows)
seed_summary_df.to_csv(OUTPUT_DIR / "summary_across_seeds.csv", index=False)
print("H1 summary across seeds (mean, SD, 95% CI half-width; CI needs >= 2 seeds):")
display(seed_summary_df.round(4))

# ---- Scene-level bootstrap (shared resamples => paired comparisons) ----
reference = next(iter(test_outputs.values()))
assert all(np.array_equal(out["positions"], reference["positions"]) for out in test_outputs.values())
test_labels = reference["labels"]
test_scenes = test_df["scene"].to_numpy()[reference["positions"]]
_, scene_ids = np.unique(test_scenes, return_inverse=True)
scene_groups = [np.flatnonzero(scene_ids == k) for k in range(scene_ids.max() + 1)]


def bootstrap_samples():
    rng = np.random.default_rng(RANDOM_SEED)  # same resamples for every model => paired
    for _ in range(BOOTSTRAP_RESAMPLES):
        picks = rng.integers(0, len(scene_groups), size=len(scene_groups))
        yield np.concatenate([scene_groups[k] for k in picks])


ci_rows = []
for (model_name, seed), out in test_outputs.items():
    f1_draws, mae_draws = [], []
    for sample in bootstrap_samples():
        y, p = test_labels[sample], out["preds"][sample]
        f1_draws.append(macro_f1(y, p))
        mae_draws.append(np.abs(y - p).mean())
    ci_rows.append(
        {
            "model": model_name, "seed": seed,
            "macro_f1": macro_f1(test_labels, out["preds"]),
            "macro_f1_ci_low": np.percentile(f1_draws, 2.5), "macro_f1_ci_high": np.percentile(f1_draws, 97.5),
            "severity_mae": np.abs(test_labels - out["preds"]).mean(),
            "mae_ci_low": np.percentile(mae_draws, 2.5), "mae_ci_high": np.percentile(mae_draws, 97.5),
        }
    )
bootstrap_ci_df = pd.DataFrame(ci_rows)
bootstrap_ci_df.to_csv(OUTPUT_DIR / "bootstrap_ci_by_model_seed.csv", index=False)
print(f"Scene-level bootstrap 95% CIs ({BOOTSTRAP_RESAMPLES} resamples of {len(scene_groups)} test scenes):")
display(bootstrap_ci_df.round(4))

comparison_rows = []
for comparison, (baseline, variant) in COMPARISONS.items():
    for seed in SEEDS:
        if (baseline, seed) not in test_outputs or (variant, seed) not in test_outputs:
            continue
        pa, pb = test_outputs[(baseline, seed)]["preds"], test_outputs[(variant, seed)]["preds"]
        d_f1, d_mae = [], []
        for sample in bootstrap_samples():
            y = test_labels[sample]
            d_f1.append(macro_f1(y, pb[sample]) - macro_f1(y, pa[sample]))
            d_mae.append(np.abs(y - pb[sample]).mean() - np.abs(y - pa[sample]).mean())
        comparison_rows.append(
            {
                "comparison": comparison, "baseline": baseline, "variant": variant, "seed": seed,
                "delta_macro_f1": macro_f1(test_labels, pb) - macro_f1(test_labels, pa),
                "delta_f1_ci_low": np.percentile(d_f1, 2.5), "delta_f1_ci_high": np.percentile(d_f1, 97.5),
                "delta_severity_mae": np.abs(test_labels - pb).mean() - np.abs(test_labels - pa).mean(),
                "delta_mae_ci_low": np.percentile(d_mae, 2.5), "delta_mae_ci_high": np.percentile(d_mae, 97.5),
            }
        )
comparison_df = pd.DataFrame(comparison_rows)
comparison_df.to_csv(OUTPUT_DIR / "comparisons_and_ablations.csv", index=False)
print("Main comparison and ablations: paired differences (variant - baseline) per seed:")
display(comparison_df.round(4))

comparison_summary = comparison_df.groupby("comparison", sort=False).agg(
    seeds=("seed", "size"),
    delta_macro_f1_mean=("delta_macro_f1", "mean"),
    delta_macro_f1_sd=("delta_macro_f1", "std"),
    seeds_f1_ci_above_zero=("delta_f1_ci_low", lambda s: int((s > 0).sum())),
    seeds_f1_ci_below_zero=("delta_f1_ci_high", lambda s: int((s < 0).sum())),
    delta_mae_mean=("delta_severity_mae", "mean"),
    seeds_mae_ci_below_zero=("delta_mae_ci_high", lambda s: int((s < 0).sum())),
)
comparison_summary.to_csv(OUTPUT_DIR / "comparisons_summary.csv")
print("Across seeds (count of seeds whose 95% CI excludes zero in each direction):")
display(comparison_summary.round(4))
''')

md(r'''
## 10. Figures: training curves, confusion matrices, per-class and per-event results

Per-event results are the primary generalisation analysis: every test event
is a disaster that was never seen during training or model selection.
''')

code(r'''
first_seed = SEEDS[0]
fig, ax = plt.subplots(figsize=(7, 4))
for model_name, group in history_df[history_df["seed"] == first_seed].groupby("model"):
    ax.plot(group["epoch"], group["validation_macro_f1"], marker="o", label=model_name)
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation macro-F1")
ax.set_title(f"Validation macro-F1 by epoch (seed {first_seed})")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

present_models = [m for m in MODEL_SPECS if (m, first_seed) in test_outputs]
fig, axes = plt.subplots(1, len(present_models), figsize=(4.2 * len(present_models), 4.2))
for ax, model_name in zip(np.atleast_1d(axes), present_models):
    out = test_outputs[(model_name, first_seed)]
    ConfusionMatrixDisplay.from_predictions(
        out["labels"], out["preds"], labels=np.arange(NUM_CLASSES), display_labels=SHORT_NAMES,
        normalize="true", cmap="Blues", values_format=".2f", ax=ax, colorbar=False,
    )
    ax.set_title(model_name, fontsize=9)
    ax.tick_params(axis="x", labelrotation=30)
plt.suptitle(f"Row-normalised test confusion matrices (seed {first_seed})")
plt.tight_layout()
plt.show()

class_df = metrics_df[(metrics_df["event"] == "ALL") & (metrics_df["class"] != "ALL")]
recall_pivot = class_df.groupby(["class", "model"])["recall"].mean().unstack("model").reindex(
    index=list(CLASS_NAMES), columns=present_models
)
recall_pivot.plot(kind="bar", figsize=(9, 4), ylim=(0, 1))
plt.title("Test recall per damage class (mean across seeds)")
plt.ylabel("Recall")
plt.xticks(rotation=0)
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()

event_df = metrics_df[(metrics_df["class"] == "ALL") & (metrics_df["event"] != "ALL")]
event_pivot = event_df.groupby(["event", "model"])["macro_f1"].mean().unstack("model").reindex(columns=present_models)
display(event_df.groupby(["event", "model"])[["n", "macro_f1", "severity_mae", "balanced_accuracy", "ece"]].mean().round(4))
event_pivot.plot(kind="bar", figsize=(9, 4), ylim=(0, 1))
plt.title("Held-out event macro-F1 (mean across seeds)")
plt.ylabel("Macro-F1")
plt.xticks(rotation=0)
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()
''')

md(r'''
## 11. H2 and the uncertainty ablation: deterministic softmax vs MC dropout

Run on the team model (`SELECTED_MODEL`) for every seed. Held constant: the
trained classifier, test events, and the coverage target.

- **Deterministic:** certainty = max softmax probability.
- **MC dropout:** dropout is active at inference and `MC_DROPOUT_PASSES`
  stochastic passes are averaged. Scores: mean max-probability, predictive
  entropy, and mutual information (epistemic part). Dropout exists only in
  the classifier head, so the backbone features are computed once per batch
  and only the head is resampled. The estimate therefore reflects head
  uncertainty only (stated as a limitation in §15).

**Evaluated:** ECE; risk–coverage curves and their area (AURC, lower is
better); AUROC for detecting errors from uncertainty; and an **abstention
threshold chosen on validation** to accept `TARGET_COVERAGE` of validation
buildings, then applied unchanged to test. Per-event calibration addresses
"calibration differences across disaster events". Uncertainty under
corruption is measured in §12.
''')

code(r'''
@torch.no_grad()
def mc_dropout_predict(model, loader, passes=MC_DROPOUT_PASSES):
    model.eval()
    dropouts = [module for module in model.head.modules() if isinstance(module, nn.Dropout)]
    means, entropies, mutual_infos, labels_all = [], [], [], []
    for pre, post, labels, _, _ in tqdm(loader, leave=False, desc="MC dropout"):
        pre = pre.to(DEVICE, non_blocking=True)
        post = post.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            features = model.fused_features(pre, post)
        features = features.float()
        for module in dropouts:
            module.train()
        draws = torch.stack([torch.softmax(model.head(features).float(), dim=1) for _ in range(passes)])
        for module in dropouts:
            module.eval()
        mean = draws.mean(dim=0)
        entropy = -(mean * mean.clamp_min(1e-12).log()).sum(dim=1)
        expected_entropy = -(draws * draws.clamp_min(1e-12).log()).sum(dim=2).mean(dim=0)
        means.append(mean.cpu())
        entropies.append(entropy.cpu())
        mutual_infos.append((entropy - expected_entropy).cpu())
        labels_all.append(labels)
    return {
        "probs": torch.cat(means).numpy(),
        "entropy": torch.cat(entropies).numpy(),
        "mutual_info": torch.cat(mutual_infos).numpy(),
        "labels": torch.cat(labels_all).numpy(),
    }


def risk_coverage(certainty, correct):
    order = np.argsort(-certainty, kind="stable")
    errors = 1.0 - correct[order]
    accepted = np.arange(1, len(errors) + 1)
    return accepted / len(errors), np.cumsum(errors) / accepted


def error_auroc(certainty, correct):
    if correct.all() or not correct.any():
        return float("nan")
    return float(roc_auc_score(1 - correct, -certainty))


def reliability_points(probabilities, labels, bins=10):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    bin_ids = np.clip(np.digitize(confidence, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    xs, ys = [], []
    for b in range(bins):
        mask = bin_ids == b
        if mask.any():
            xs.append(confidence[mask].mean())
            ys.append(correct[mask].mean())
    return xs, ys


val_loader = make_loader(val_df)
uncertainty_rows, event_calibration_rows, curve_store = [], [], {}
for seed in SEEDS:
    key = (SELECTED_MODEL, seed)
    if key not in trained_models:
        continue
    model = trained_models[key]
    val_logits, val_labels, _, _ = predict(model, val_loader)
    val_det = softmax_np(val_logits)
    test_det = test_outputs[key]["probs"]
    torch.manual_seed(seed)
    val_mc = mc_dropout_predict(model, val_loader)
    test_mc = mc_dropout_predict(model, test_loader)
    assert np.array_equal(test_mc["labels"], test_labels)

    methods = {
        "deterministic softmax max-prob": (val_det, val_det.max(1), test_det, test_det.max(1)),
        "MC dropout mean max-prob": (val_mc["probs"], val_mc["probs"].max(1), test_mc["probs"], test_mc["probs"].max(1)),
        "MC dropout predictive entropy": (val_mc["probs"], -val_mc["entropy"], test_mc["probs"], -test_mc["entropy"]),
        "MC dropout mutual information": (val_mc["probs"], -val_mc["mutual_info"], test_mc["probs"], -test_mc["mutual_info"]),
    }
    for method, (_, val_certainty, test_probs, test_certainty) in methods.items():
        test_pred = test_probs.argmax(axis=1)
        correct = (test_pred == test_labels).astype(float)
        coverage, risk = risk_coverage(test_certainty, correct)
        threshold = np.quantile(val_certainty, 1 - TARGET_COVERAGE)
        accepted = test_certainty >= threshold
        uncertainty_rows.append(
            {
                "model": SELECTED_MODEL, "seed": seed, "method": method,
                "ece": expected_calibration_error(test_probs, test_labels),
                "aurc": float(risk.mean()),
                "error_detection_auroc": error_auroc(test_certainty, correct),
                "full_accuracy": correct.mean(),
                "full_macro_f1": macro_f1(test_labels, test_pred),
                "validation_threshold": float(threshold),
                "test_coverage_at_threshold": accepted.mean(),
                "accepted_accuracy": correct[accepted].mean() if accepted.any() else float("nan"),
                "accepted_macro_f1": macro_f1(test_labels[accepted], test_pred[accepted]) if accepted.any() else float("nan"),
            }
        )
        curve_store[(seed, method)] = (coverage, risk)

    for event in sorted(set(test_outputs[key]["events"])):
        mask = test_outputs[key]["events"] == event
        for name, probs in (("deterministic", test_det), ("MC dropout", test_mc["probs"])):
            event_calibration_rows.append(
                {
                    "seed": seed, "event": event, "method": name, "n": int(mask.sum()),
                    "accuracy": (probs[mask].argmax(1) == test_labels[mask]).mean(),
                    "mean_confidence": probs[mask].max(1).mean(),
                    "ece": expected_calibration_error(probs[mask], test_labels[mask]),
                    "mean_entropy_mc": test_mc["entropy"][mask].mean(),
                }
            )

    if seed == SEEDS[0]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for method in methods:
            coverage, risk = curve_store[(seed, method)]
            axes[0].plot(coverage, risk, label=method)
        axes[0].axvline(TARGET_COVERAGE, color="gray", linestyle=":", label=f"target coverage {TARGET_COVERAGE:.0%}")
        axes[0].set_xlabel("Coverage (most certain predictions accepted first)")
        axes[0].set_ylabel("Selective risk (error rate among accepted)")
        axes[0].set_title(f"Risk-coverage: {SELECTED_MODEL}, seed {seed}")
        axes[0].legend(fontsize=7)
        axes[0].grid(alpha=0.3)
        axes[1].plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
        for name, probs in (("deterministic", test_det), ("MC dropout", test_mc["probs"])):
            xs, ys = reliability_points(probs, test_labels)
            axes[1].plot(xs, ys, "o-", label=name)
        axes[1].set_xlabel("Mean confidence")
        axes[1].set_ylabel("Empirical accuracy")
        axes[1].set_title("Reliability diagram (test)")
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        plt.show()

uncertainty_df = pd.DataFrame(uncertainty_rows)
uncertainty_df.to_csv(OUTPUT_DIR / "uncertainty_ablation.csv", index=False)
print(f"Uncertainty ablation on {SELECTED_MODEL} (threshold chosen on validation for {TARGET_COVERAGE:.0%} coverage):")
display(uncertainty_df.round(4))
display(
    uncertainty_df.groupby("method", sort=False)[
        ["ece", "aurc", "error_detection_auroc", "full_accuracy", "accepted_accuracy", "test_coverage_at_threshold"]
    ].agg(["mean", "std"]).round(4)
)
event_calibration_df = pd.DataFrame(event_calibration_rows)
event_calibration_df.to_csv(OUTPUT_DIR / "calibration_by_event.csv", index=False)
print("Calibration by held-out event (mean across seeds):")
display(event_calibration_df.groupby(["event", "method"])[["n", "accuracy", "mean_confidence", "ece", "mean_entropy_mc"]].mean().round(4))
''')

md(r'''
## 12. Robustness: controlled corruptions, and uncertainty under corruption

Each corruption is applied identically to both views of the same sampled
test buildings: Gaussian blur, reduced brightness, reduced contrast, haze,
and a masked central region. The masked region simulates missing or
corrupted data. Corruptions are applied to the cached, resized crops.

For every model the cell reports the drop relative to clean data. For the
team model it also measures whether MC-dropout uncertainty rises and still
detects errors under corruption (H2: "identify difficult **or corrupted**
cases"), plus per-class recall and per-event macro-F1 under each corruption.
These are diagnostic stress tests, not substitutes for event-disjoint
evaluation.
''')

code(r'''
robustness_frame = test_df.sample(min(MAX_ROBUSTNESS_ROWS, len(test_df)), random_state=RANDOM_SEED).copy()
robustness_records, robustness_uncertainty, robustness_class, robustness_event = [], [], [], []
for corruption in ("clean", *CORRUPTIONS):
    loader = make_loader(robustness_frame, corruption=None if corruption == "clean" else corruption)
    for (model_name, seed), model in trained_models.items():
        logits, labels, events, _ = predict(model, loader)
        probs = softmax_np(logits)
        pred = probs.argmax(axis=1)
        correct = (pred == labels).astype(float)
        robustness_records.append(
            {
                "corruption": corruption, "model": model_name, "seed": seed,
                **summarize(labels, probs),
                "mean_confidence": probs.max(1).mean(),
                "error_detection_auroc_softmax": error_auroc(probs.max(1), correct),
            }
        )
        if model_name != SELECTED_MODEL:
            continue
        torch.manual_seed(seed)
        mc = mc_dropout_predict(model, loader)
        mc_correct = (mc["probs"].argmax(1) == labels).astype(float)
        robustness_uncertainty.append(
            {
                "corruption": corruption, "seed": seed,
                "mc_accuracy": mc_correct.mean(),
                "mean_entropy": mc["entropy"].mean(),
                "mean_mutual_info": mc["mutual_info"].mean(),
                "error_detection_auroc_entropy": error_auroc(-mc["entropy"], mc_correct),
            }
        )
        _, recall, _, support = precision_recall_fscore_support(
            labels, pred, labels=np.arange(NUM_CLASSES), zero_division=0
        )
        for class_id, class_name in enumerate(CLASS_NAMES):
            robustness_class.append(
                {"corruption": corruption, "seed": seed, "class": class_name, "recall": recall[class_id], "n": int(support[class_id])}
            )
        for event in sorted(set(events)):
            mask = events == event
            robustness_event.append(
                {"corruption": corruption, "seed": seed, "event": event, "macro_f1": macro_f1(labels[mask], pred[mask])}
            )

robustness_df = pd.DataFrame(robustness_records)
robustness_df.to_csv(OUTPUT_DIR / "robustness_metrics.csv", index=False)
corruption_order = ["clean", *CORRUPTIONS]
robust_pivot = robustness_df.groupby(["model", "corruption"])["macro_f1"].mean().unstack("corruption")[corruption_order]
print("Macro-F1 under corruption (mean across seeds):")
display(robust_pivot.round(4))
print("Change in macro-F1 relative to clean:")
display(robust_pivot.sub(robust_pivot["clean"], axis=0).round(4))

robustness_uncertainty_df = pd.DataFrame(robustness_uncertainty)
robustness_uncertainty_df.to_csv(OUTPUT_DIR / "robustness_uncertainty.csv", index=False)
print(f"{SELECTED_MODEL}: does MC-dropout uncertainty rise and still flag errors under corruption?")
display(robustness_uncertainty_df.groupby("corruption", sort=False).mean(numeric_only=True).drop(columns="seed").reindex(corruption_order).round(4))

robustness_class_df = pd.DataFrame(robustness_class)
robustness_event_df = pd.DataFrame(robustness_event)
robustness_class_df.to_csv(OUTPUT_DIR / "robustness_recall_by_class.csv", index=False)
robustness_event_df.to_csv(OUTPUT_DIR / "robustness_f1_by_event.csv", index=False)
print(f"{SELECTED_MODEL}: recall by class under corruption")
display(robustness_class_df.groupby(["class", "corruption"])["recall"].mean().unstack("corruption")[corruption_order].reindex(list(CLASS_NAMES)).round(4))
print(f"{SELECTED_MODEL}: macro-F1 by held-out event under corruption")
display(robustness_event_df.groupby(["event", "corruption"])["macro_f1"].mean().unstack("corruption")[corruption_order].round(4))
''')

md(r'''
## 13. Variability, model cost and qualitative error analysis
''')

code(r'''
if len(SEEDS) > 1:
    per_class_variability = class_df.groupby(["model", "class"])["recall"].agg(["mean", "std"]).unstack("class")
    print("Per-class recall across seeds (mean and SD):")
    display(per_class_variability.round(4))
else:
    print(
        "Only one seed was run, so seed-level variability is not estimated. "
        "Set SMOKE_TEST=False to run three seeds for the principal comparison."
    )

cost_rows = []
sample_pre, sample_post, *_ = next(iter(make_loader(test_df)))
sample_pre, sample_post = sample_pre.to(DEVICE), sample_post.to(DEVICE)
for model_name in MODEL_SPECS:
    key = (model_name, SEEDS[0])
    if key not in trained_models:
        continue
    model = trained_models[key].eval()
    with torch.no_grad(), torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
        for _ in range(5):  # warm-up excludes one-time CUDA/cuDNN initialisation
            model(sample_pre, sample_post)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        repeats = 20
        for _ in range(repeats):
            model(sample_pre, sample_post)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    cost_rows.append(
        {
            "model": model_name,
            "trainable_parameters": parameter_count(model),
            "batch_size": len(sample_pre),
            "inference_ms_per_building": 1000 * elapsed / (repeats * len(sample_pre)),
            "mean_train_minutes": np.nanmean([train_seconds[(model_name, s)] / 60 for s in SEEDS if (model_name, s) in train_seconds]),
        }
    )
cost_df = pd.DataFrame(cost_rows)
cost_df.to_csv(OUTPUT_DIR / "model_costs.csv", index=False)
display(cost_df.round(3))

# Ordinal error structure: are mistakes mostly between adjacent severity levels?
error_structure = []
for (model_name, seed), out in test_outputs.items():
    wrong = out["preds"] != out["labels"]
    distance = np.abs(out["preds"] - out["labels"])[wrong]
    error_structure.append(
        {
            "model": model_name, "seed": seed, "errors": int(wrong.sum()),
            "adjacent_share": (distance == 1).mean() if wrong.any() else float("nan"),
            "over_predicted_share": (out["preds"] > out["labels"])[wrong].mean() if wrong.any() else float("nan"),
        }
    )
display(pd.DataFrame(error_structure).round(4))


def show_errors(model_name, seed, count=6, most_confident=True):
    out = test_outputs[(model_name, seed)]
    confidence = out["probs"].max(axis=1)
    wrong = np.flatnonzero(out["preds"] != out["labels"])
    if not len(wrong):
        print("No errors in this evaluated subset.")
        return
    order = wrong[np.argsort(-confidence[wrong] if most_confident else confidence[wrong])]
    for position in order[:count]:
        row = test_df.iloc[out["positions"][position]]
        assert int(row["label_id"]) == int(out["labels"][position])
        title = (
            f"true={SHORT_NAMES[out['labels'][position]]} pred={SHORT_NAMES[out['preds'][position]]} "
            f"conf={confidence[position]:.2f}"
        )
        print(f"event={row['event']} scene={row['scene']} | {title}")
        show_pair(row, title=title)


print(f"Most confident errors of {SELECTED_MODEL} (seed {SEEDS[0]}):")
show_errors(SELECTED_MODEL, SEEDS[0], most_confident=True)
print(f"Least confident errors of {SELECTED_MODEL} (seed {SEEDS[0]}):")
show_errors(SELECTED_MODEL, SEEDS[0], count=4, most_confident=False)
''')

md(r'''
## 14. Results interpretation guide

The answers for the full run are written in §14 of `02_main_experiment.ipynb`
and in `reports/progress_report/`. Use only measured tables and figures from a
run with `SMOKE_TEST=False`.
Address each question; report negative and mixed results plainly.

1. **H1, pairing:** did `resnet18_pair_absdiff` beat `resnet18_post` on
   macro-F1 and severity MAE? Use the §9 comparison table: is the difference
   consistent across seeds, and do the bootstrap CIs exclude zero? Which
   held-out events and classes drove the result (§10)?
2. **H1, fusion / representation ablation:** did `[post, |post − pre|]` beat
   `[pre, post]`?
3. **Feature-difference ablation:** did adding `|post − pre|` to
   `[pre, post]` help, with everything else unchanged?
4. **Reference:** how far is the scratch CNN from the pretrained ResNet-18?
5. **H2:** did MC dropout improve ECE, AURC or error-detection AUROC over
   deterministic softmax? At the validation-chosen threshold, how much did
   accepted accuracy improve, and what coverage was achieved on test? Did
   calibration differ across held-out events?
6. **Robustness:** which corruptions hurt most? Were some classes or events
   disproportionately affected? Did uncertainty rise under corruption, and
   did it still flag errors?
7. **Variability and cost:** are the conclusions stable across seeds? What do
   the gains cost in parameters, latency and training time?

Do not claim a hypothesis is supported because a single metric increased.
''')

md(r'''
## 15. Limitations, licensing, citations and team roles

**Limitations to discuss.**
- xBD label noise and extreme class imbalance (no-damage dominates).
- Only about ten disaster events, so held-out conclusions rest on a few
  events. The split was chosen by a label-count rule so every class is
  present in each partition; a different event split could change results.
- Pre/post registration errors and scene changes unrelated to damage.
- Crops are square, polygon-sized and resized; very large buildings are
  clipped at `MAX_CROP`, and context differs with building size.
- RGB only; no building detection or segmentation (the provided polygons
  are used), so this is not a full damage-mapping system.
- MC dropout covers only the classifier head (ResNet-18 has no dropout), so
  it is a limited approximation of model uncertainty and may stay
  miscalibrated.
- Corruptions are synthetic and applied after resizing.
- No output is a structural-safety determination.

**Dataset / license.** xBD / xView2, CC BY-NC-SA 4.0. Cite the dataset and
follow its attribution, non-commercial and share-alike terms.

**Pretrained weights and libraries.** torchvision ResNet-18
(`ResNet18_Weights.DEFAULT`, ImageNet-1k), PyTorch, torchvision, NumPy,
pandas, scikit-learn, SciPy, matplotlib, Pillow.

**Related work cited in the proposal.**
- [1] Kaur et al. (2022), DAHiTrA hierarchical transformer, arXiv:2208.02205.
- [2] Żarski & Miszczak (2024), multi-step feature fusion, arXiv:2410.21901.
- [3] Gerard, Borne-Pons & Sullivan (2024), simple strong baseline on xBD, arXiv:2401.17271.
- [4] Gupta et al. (2019), xBD dataset, arXiv:1911.09296.
- [5] xView2 dataset and challenge resources: https://xview2.org/dataset

**Technical ownership (from the proposal).**
- Denisha Tank: data audit, annotation parsing, crop generation, event split.
- Shruthi Thirukumaran: post-only and fusion baselines, training pipeline, checkpoints.
- Kavan Siddesh: Siamese change model, feature-difference implementation, ablations.
- Akashkumar Senthilkumar: uncertainty, calibration, robustness, final metrics, error analysis.

**Feasibility.** RTX 4090 (24 GB). Proposal estimates: 2–5 GPU-hours for the
pipeline and smoke tests, 15–30 for the main experiments across seeds, and
5–10 for uncertainty and corruption analysis. Measured: the full run (5 models ×
3 seeds) used 6.4 GPU-hours of training, about 6.7 hours wall-clock including
evaluation.
''')

md(r'''
## 16. Requirements coverage

What the pipeline covers. The results and their interpretation come from the
full run (`02_main_experiment.ipynb`, §9–§14), not from this notebook.

- Research question and testable hypotheses stated (top of notebook).
- Dataset source, access, inputs, labels, class/event counts and license reported (§3–§4).
- Event-disjoint split frozen before training and reported with class counts (§5, `event_split.json`).
- Validation used only for checkpoints and the abstention threshold; in this notebook the test events are used only for the main-run evaluation. Follow-ups A and B (separate notebooks) were designed after this evaluation and are disclosed as post-hoc, exploratory analyses.
- Reference baseline, strong baseline, fusion baseline and team model all trained with identical settings (§7–§8).
- Main comparison plus at least two controlled ablations reported with paired bootstrap CIs (§9, §11).
- Per-class, per-event, robustness and uncertainty-under-corruption results included (§10–§12).
- Three seeds run (`SMOKE_TEST=False`); mean ± SD and 95% CIs reported (§9, §13).
- Macro-F1, per-class recall, severity MAE, ECE, risk–coverage, balanced accuracy, QWK, latency and parameters reported.
- Qualitative error examples reviewed and discussed (§13).
- H1/H2 conclusions, mixed/negative results, limitations and the measured compute budget discussed (§14–§15; full write-up in `reports/progress_report/`).
- Papers, dataset, pretrained weights and libraries cited (§15).
- All tables and figures come from a full run; no smoke-test outputs presented as results.

All outputs are saved under `OUTPUT_DIR`: building index, event split, split
composition, run config, training history, checkpoints, test predictions,
metrics by class and event, seed summary, bootstrap CIs, comparisons,
uncertainty, calibration by event, robustness tables and model costs.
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

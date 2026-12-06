"""Interactive prediction gallery for the held-out test events.

Draws a fixed sample of test buildings with equal counts per event and true class,
renders each as a before/after pair with the building outlined, and attaches the
seed-42 main-run prediction of all five models. Writes one self-contained HTML page
(images embedded) that filters by event, true class, model and outcome.

The sample is balanced by class on purpose, so accuracy on the page is NOT the test
accuracy; the page shows the real test macro-F1 from xbd_results/summary_across_seeds.csv.

Run from the repository root (needs the extracted xBD images, as for the notebooks):

    python scripts/make_prediction_gallery.py

Output: reports/gallery/prediction_gallery.html
"""
import base64
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EXTRACT_DIR = Path(os.environ.get("XBD_EXTRACT_DIR", ROOT / "data" / "xbd_extracted"))
OUT = ROOT / "reports" / "gallery" / "prediction_gallery.html"
SEED = 255  # gallery sample
PRED_SEED = 42  # main-run seed whose predictions are shown
PER_CLASS = {"hurricane-harvey": 8, "guatemala-volcano": 6}
PANEL = 200
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
MODELS = {
    "small_cnn_post": "Small CNN · post",
    "resnet18_post": "ResNet-18 · post",
    "resnet18_pair_concat": "Fusion [pre, post]",
    "resnet18_pair_absdiff": "Team [post, |Δ|]",
    "resnet18_pair_concat_absdiff": "Ablation [pre, post, |Δ|]",
}

# ------------------------------------------------------------------ sample
index = pd.read_csv(ROOT / "xbd_results" / "building_index.csv", dtype={"uid": str, "scene": str})
rng = np.random.default_rng(SEED)
parts = []
for event, k in PER_CLASS.items():
    for label in CLASSES:
        pool = index[(index["event"] == event) & (index["label"] == label)].sort_values("uid")
        parts.append(pool.iloc[rng.choice(len(pool), size=min(k, len(pool)), replace=False)])
sample = pd.concat(parts).reset_index(drop=True)

preds = pd.read_csv(ROOT / "xbd_results" / "test_predictions.csv", dtype={"uid": str})
preds = preds[(preds["seed"] == PRED_SEED) & preds["uid"].isin(sample["uid"])]
summary = pd.read_csv(ROOT / "xbd_results" / "summary_across_seeds.csv").set_index("model")


# ------------------------------------------------------------------ rendering
def polygons(scene, phase):
    path = EXTRACT_DIR / "train" / "labels" / f"{scene}_{phase}_disaster.json"
    out = {}
    for feature in json.loads(path.read_text(encoding="utf-8"))["features"]["xy"]:
        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", feature["wkt"])]
        out[feature["properties"]["uid"]] = list(zip(nums[0::2], nums[1::2]))
    return out


def panel(image_path, outline, cx, cy, side, title):
    image = Image.open(EXTRACT_DIR / "train" / "images" / Path(image_path).name).convert("RGB")
    box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    crop = image.crop(tuple(int(round(v)) for v in box)).resize((PANEL, PANEL), Image.LANCZOS)
    scale = PANEL / side
    draw = ImageDraw.Draw(crop)
    pts = [((x - box[0]) * scale, (y - box[1]) * scale) for x, y in outline]
    draw.line(pts + [pts[0]], fill=(255, 230, 0), width=2)
    draw.rectangle((0, 0, 50, 16), fill=(0, 0, 0))
    draw.text((5, 3), title, fill=(255, 255, 255), font=ImageFont.load_default())
    return crop


cache = {}
items = []
for row in sample.itertuples():
    for phase in ("pre", "post"):
        if (row.scene, phase) not in cache:
            cache[(row.scene, phase)] = polygons(row.scene, phase)
    post_poly = cache[(row.scene, "post")][row.uid]
    pre_poly = cache[(row.scene, "pre")].get(row.uid, post_poly)
    side = float(np.clip(3 * max(row.post_bbox_w, row.post_bbox_h), 96, 400))
    pair = Image.new("RGB", (2 * PANEL + 4, PANEL), (0, 0, 0))
    pair.paste(panel(row.pre_image, pre_poly, row.pre_center_x, row.pre_center_y, side, "BEFORE"), (0, 0))
    pair.paste(panel(row.post_image, post_poly, row.post_center_x, row.post_center_y, side, "AFTER"), (PANEL + 4, 0))
    buf = io.BytesIO()
    pair.save(buf, format="JPEG", quality=82)
    p = preds[preds["uid"] == row.uid].set_index("model")
    items.append({
        "id": row.uid[:8],
        "event": row.event,
        "label": row.label,
        "img": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
        "preds": {m: {"pred": p.at[m, "predicted"], "conf": round(float(p.at[m, "confidence"]), 3),
                      "p": [round(float(p.at[m, f"p_{c}"]), 3) for c in CLASSES]} for m in MODELS},
    })

models = [{"key": m, "name": n, "f1": round(float(summary.at[m, "macro_f1_mean"]), 3),
           "sd": round(float(summary.at[m, "macro_f1_sd"]), 3)} for m, n in MODELS.items()]
counts = sample.groupby(["event", "label"]).size()
sample_note = "; ".join(f"{e}: {', '.join(f'{counts[(e, c)]} {c}' for c in CLASSES)}" for e in PER_CLASS)

# ------------------------------------------------------------------ page
TEMPLATE = (Path(__file__).with_name("prediction_gallery_template.html")).read_text(encoding="utf-8")
html = (TEMPLATE
        .replace("/*__DATA__*/null", json.dumps({"items": items, "models": models, "classes": CLASSES}))
        .replace("__SAMPLE_NOTE__", sample_note)
        .replace("__N__", str(len(items))))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(html, encoding="utf-8")
print(f"Wrote {OUT} ({len(items)} buildings, {OUT.stat().st_size / 1e6:.1f} MB)")
print(sample_note)

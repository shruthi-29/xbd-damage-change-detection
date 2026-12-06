"""E11: build the blind visibility-audit kit for Hurricane Harvey damaged buildings.

Draws a fixed random sample of 100 Harvey buildings labelled minor or major damage,
renders each as a before/after pair with the building outlined, and writes a
label-free rating page. The answer key (true labels) is written separately and must
not be shared with the raters.

Run from the repository root:

    python scripts/e11_make_audit_kit.py

Outputs:
    e11_audit_kit/                     the kit sent to each rater (images, rate.html, README)
    reports/e11_audit/sample_key.csv   audit id -> uid, scene, true label (do not share)
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EXTRACT_DIR = Path(os.environ.get("XBD_EXTRACT_DIR", ROOT / "data" / "xbd_extracted"))
KIT = ROOT / "e11_audit_kit"
KEY_DIR = ROOT / "reports" / "e11_audit"
SEED = 11  # E11
N = 100
PANEL = 300  # pixels per before/after panel

index = pd.read_csv(ROOT / "xbd_results" / "building_index.csv", dtype={"uid": str, "scene": str})
pool = index[(index["event"] == "hurricane-harvey") & index["label"].isin(["minor-damage", "major-damage"])]
pool = pool.sort_values("uid").reset_index(drop=True)  # order-independent sampling
sample = pool.iloc[np.random.default_rng(SEED).choice(len(pool), size=N, replace=False)].reset_index(drop=True)
sample.insert(0, "audit_id", [f"E11-{i + 1:03d}" for i in range(N)])


def polygons(scene, phase):
    """uid -> list of (x, y) pixel vertices for one image."""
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
    if outline:
        pts = [((x - box[0]) * scale, (y - box[1]) * scale) for x, y in outline]
        draw.line(pts + [pts[0]], fill=(255, 230, 0), width=2)
    draw.rectangle((0, 0, 74, 20), fill=(0, 0, 0))
    draw.text((6, 4), title, fill=(255, 255, 255), font=ImageFont.load_default())
    return crop


(KIT / "images").mkdir(parents=True, exist_ok=True)
KEY_DIR.mkdir(parents=True, exist_ok=True)
cache = {}
for row in sample.itertuples():
    for phase in ("pre", "post"):
        if (row.scene, phase) not in cache:
            cache[(row.scene, phase)] = polygons(row.scene, phase)
    post_poly = cache[(row.scene, "post")][row.uid]
    pre_poly = cache[(row.scene, "pre")].get(row.uid, post_poly)
    side = float(np.clip(3 * max(row.post_bbox_w, row.post_bbox_h), 96, 400))
    pair = Image.new("RGB", (2 * PANEL + 8, PANEL), (255, 255, 255))
    pair.paste(panel(row.pre_image, pre_poly, row.pre_center_x, row.pre_center_y, side, "BEFORE"), (0, 0))
    pair.paste(panel(row.post_image, post_poly, row.post_center_x, row.post_center_y, side, "AFTER"), (PANEL + 8, 0))
    pair.save(KIT / "images" / f"{row.audit_id}.jpg", quality=92)

sample[["audit_id", "uid", "scene", "label"]].to_csv(KEY_DIR / "sample_key.csv", index=False)

# ------------------------------------------------------------------ rating page (no labels)
ids = sample["audit_id"].tolist()
items = "\n".join(
    f'''<section class="item" id="{a}">
  <h2>{a} <span class="n">({i + 1} of {N})</span></h2>
  <img src="images/{a}.jpg" alt="{a} before and after" loading="lazy">
  <fieldset><legend>Q1. Is damage to the outlined building visible in the AFTER image?</legend>
    <label><input type="radio" name="{a}_q1" value="visible"> Visible</label>
    <label><input type="radio" name="{a}_q1" value="not_visible"> Not visible</label>
    <label><input type="radio" name="{a}_q1" value="unsure"> Unsure</label></fieldset>
  <fieldset><legend>Q2. Is standing water or flood debris visible next to the building?</legend>
    <label><input type="radio" name="{a}_q2" value="yes"> Yes</label>
    <label><input type="radio" name="{a}_q2" value="no"> No</label>
    <label><input type="radio" name="{a}_q2" value="unsure"> Unsure</label></fieldset>
  <input type="text" class="note" name="{a}_note" placeholder="Optional note">
</section>'''
    for i, a in enumerate(ids)
)
html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>E11 blind visibility audit</title>
<style>
 body {{ font: 15px/1.45 Arial, sans-serif; max-width: 680px; margin: 0 auto; padding: 16px; color: #1a1a1a; }}
 header {{ position: sticky; top: 0; background: #fff; padding: 8px 0; border-bottom: 1px solid #ccc; z-index: 1; }}
 .item {{ border-bottom: 1px solid #ddd; padding: 14px 0; }}
 .item h2 {{ font-size: 16px; margin: 0 0 6px; }} .n {{ color: #666; font-weight: normal; }}
 img {{ width: 100%; height: auto; display: block; }}
 fieldset {{ border: 0; padding: 6px 0 0; margin: 0; }} legend {{ font-weight: bold; padding: 0; }}
 label {{ margin-right: 16px; white-space: nowrap; }}
 .note {{ width: 100%; margin-top: 6px; padding: 4px; box-sizing: border-box; }}
 button {{ padding: 6px 12px; font-size: 14px; }}
</style></head><body>
<header>
 <b>E11 blind visibility audit</b> &nbsp; Rater name: <input id="rater" size="18">
 <span id="progress"></span> &nbsp; <button id="save">Download my ratings (CSV)</button>
</header>
<p>Rate each building on your own; don't discuss them with the other rater until both of you are done. The yellow outline marks
the building; it can sit slightly off in the AFTER image, so rate the building it is meant to mark. Blur alone is not
damage. Judge only what you can see; there is no right answer to guess. README.md has the full rating rules. Answers are kept in this browser as you go.</p>
{items}
<p><button id="save2">Download my ratings (CSV)</button></p>
<script>
const IDS = {json.dumps(ids)};
const KEY = "e11_ratings_v1";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{}}
function persist() {{ try {{ localStorage.setItem(KEY, JSON.stringify(state)); }} catch (e) {{}} progress(); }}
function progress() {{
  const done = IDS.filter(id => state[id + "_q1"] && state[id + "_q2"]).length;
  document.getElementById("progress").textContent = ` ${{done}}/${{IDS.length}} rated`;
}}
document.querySelectorAll("input").forEach(el => {{
  const k = el.type === "radio" ? el.name : (el.id || el.name);
  if (el.type === "radio") el.checked = state[k] === el.value; else if (state[k]) el.value = state[k];
  el.addEventListener(el.type === "radio" ? "change" : "input", () => {{ state[k] = el.value; persist(); }});
}});
function download() {{
  const rater = (state.rater || "").trim();
  if (!rater) {{ document.getElementById("rater").focus(); document.getElementById("rater").style.outline = "2px solid red"; return; }}
  const q = s => '"' + String(s || "").replace(/"/g, '""') + '"';
  const rows = ["audit_id,rater,q1_damage_visible,q2_water_or_debris,note"].concat(
    IDS.map(id => [id, rater, state[id + "_q1"], state[id + "_q2"], state[id + "_note"]].map(q).join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], {{ type: "text/csv" }}));
  a.download = "e11_ratings_" + rater.toLowerCase().replace(/[^a-z0-9]+/g, "_") + ".csv";
  a.click();
}}
document.getElementById("save").onclick = download;
document.getElementById("save2").onclick = download;
progress();
</script></body></html>
'''
(KIT / "rate.html").write_text(html, encoding="utf-8")

(KIT / "README.md").write_text(f"""# E11 blind visibility audit

You are rating {N} buildings from Hurricane Harvey. Each image shows the same building BEFORE and AFTER the
storm, with the building outlined in yellow. The labels and model predictions are hidden on purpose.

## How to rate

1. Unzip the folder and open `rate.html` in Chrome or Edge. Keep `rate.html` and the `images` folder together.
2. Type your name at the top.
3. For each building, answer:
   - **Q1. Is damage to the outlined building visible in the AFTER image?** Count anything you can see on the
     structure itself that differs from BEFORE: roof damage or missing roofing, tarps, holes, collapse, missing parts,
     debris on the roof. Ignore changes in lighting, colour, image sharpness or a small shift between the two images.
   - **Q2. Is standing water or flood debris visible next to the building?** Water around the building, or piles
     of debris beside it (for example, furniture or drywall put out on the kerb).
   - Choose **Unsure** if you can't tell; don't guess.
   - The AFTER images are often blurrier, and the outline can sit slightly off the building because the two
     images are not perfectly aligned. Rate the building the outline is meant to mark. Blur alone is not damage.
4. Rate alone. Don't discuss the buildings with the other rater until both of you have finished.
5. Your answers are saved in the browser as you go, so you can stop and come back in the same browser.
6. When you're done, click **Download my ratings (CSV)** and commit that file to the repository at
   `reports/e11_audit/` under your own name.

It takes about 30–60 minutes.
""", encoding="utf-8")
print(f"Kit: {KIT} ({N} pairs); key: {KEY_DIR / 'sample_key.csv'}")
print(sample["label"].value_counts().to_string())

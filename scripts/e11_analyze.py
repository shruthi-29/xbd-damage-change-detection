"""E11: analyse the blind visibility audit of Hurricane Harvey damaged buildings.

Reads the raters' CSVs (from the rating page in e11_audit_kit/), the answer key written
by e11_make_audit_kit.py, and the saved main-run test predictions. No model is run or
changed; Harvey is a test event, so this is descriptive (limitations) only.

    python scripts/e11_analyze.py [ratings_dir]

ratings_dir defaults to reports/e11_audit/ and must hold two or more e11_ratings_*.csv files.
Writes reports/e11_audit/e11_agreement.csv, e11_items.csv and e11_model_recall.csv.
"""
import itertools
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "e11_audit"
ratings_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
files = sorted(ratings_dir.glob("e11_ratings_*.csv"))
assert len(files) >= 2, f"need at least two rating files in {ratings_dir}, found {[f.name for f in files]}"

# The rating page writes visible/not_visible/unsure; "yes"/"no" are accepted for Q1 as the same answers.
Q1 = {"visible": "visible", "yes": "visible", "not_visible": "not_visible", "no": "not_visible", "unsure": "unsure"}
Q2 = {"yes": "yes", "no": "no", "unsure": "unsure"}
key = pd.read_csv(OUT / "sample_key.csv", dtype=str).set_index("audit_id")
answers = {"q1": pd.DataFrame(index=key.index), "q2": pd.DataFrame(index=key.index)}
for f in files:
    r = pd.read_csv(f, dtype=str).fillna("")
    assert len(r) == len(key) and set(r["audit_id"]) == set(key.index), f"{f.name}: wrong audit ids"
    bad = (set(r["q1_damage_visible"]) - set(Q1)) | (set(r["q2_water_or_debris"]) - set(Q2))
    assert not bad, f"{f.name}: unexpected answers {bad}"
    r = r.set_index("audit_id").loc[key.index]
    name = r["rater"].iloc[0]
    answers["q1"][name] = r["q1_damage_visible"].map(Q1)
    answers["q2"][name] = r["q2_water_or_debris"].map(Q2)
names = list(answers["q1"].columns)


def cohen(a, b):
    cats = set(a) | set(b)
    po = (a.values == b.values).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return math.nan if pe == 1 else (po - pe) / (1 - pe)


def fleiss(frame):
    cats = sorted(set(frame.values.ravel()))
    n = frame.shape[1]
    counts = pd.DataFrame({c: (frame == c).sum(axis=1) for c in cats})
    p_item = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    p_cat = counts.sum() / counts.values.sum()
    pe = (p_cat ** 2).sum()
    return math.nan if pe == 1 else (p_item.mean() - pe) / (1 - pe)


rows = []
for q, frame in answers.items():
    row = {"question": q, "raters": len(names), "all_agree": (frame.nunique(axis=1) == 1).mean(),
           "fleiss_kappa": fleiss(frame)}
    for a, b in itertools.combinations(names, 2):
        row[f"cohen_{a}_{b}"] = cohen(frame[a], frame[b])
    for name in names:
        for c in sorted(set(frame.values.ravel())):
            row[f"{name}_{c}"] = int((frame[name] == c).sum())
    rows.append(row)
agreement = pd.DataFrame(rows)
agreement.to_csv(OUT / "e11_agreement.csv", index=False)


def majority(frame):
    """Definite answer given by a strict majority of raters, else 'no majority'."""
    out = []
    for _, r in frame.iterrows():
        top = r[r != "unsure"].value_counts()
        out.append(top.index[0] if len(top) and top.iloc[0] > len(names) / 2 else "no majority")
    return out


items = key.copy()
for q, frame in answers.items():
    items = items.join(frame.add_prefix(f"{q}_"))
    items[f"{q}_majority"] = majority(frame)
items.reset_index().to_csv(OUT / "e11_items.csv", index=False)

pred = pd.read_csv(ROOT / "xbd_results" / "test_predictions.csv", dtype={"uid": str})
harvey = pred[(pred["event"] == "hurricane-harvey") & pred["label"].isin(["minor-damage", "major-damage"])].copy()
harvey["detected"] = harvey["predicted"] != "no-damage"  # called damaged at all
harvey["exact"] = harvey["predicted"] == harvey["label"]  # correct damage class
sample = harvey.merge(items.reset_index()[["uid", "q1_majority", "q2_majority"]], on="uid")
assert sample["uid"].nunique() == len(key)


def summarise(frame, group):
    per_seed = frame.groupby(["model", "seed"]).agg(detected=("detected", "mean"), exact=("exact", "mean"),
                                                    buildings=("uid", "nunique")).reset_index()
    out = per_seed.groupby("model").agg(detected_mean=("detected", "mean"), detected_sd=("detected", "std"),
                                        exact_mean=("exact", "mean"), exact_sd=("exact", "std"),
                                        buildings=("buildings", "first")).reset_index()
    out.insert(0, "group", group)
    return out


parts = [summarise(harvey, "all Harvey minor+major"), summarise(sample, "audit sample")]
for q in ("q1", "q2"):
    for value, frame in sample.groupby(f"{q}_majority"):
        parts.append(summarise(frame, f"{q} majority = {value}"))
recall = pd.concat(parts, ignore_index=True)
recall.to_csv(OUT / "e11_model_recall.csv", index=False)

pd.set_option("display.width", 200)
print("Raters:", names)
print(agreement.T.to_string(header=False))
for q in ("q1", "q2"):
    print(f"\n{q} majority:", items[f"{q}_majority"].value_counts().to_dict())
    print("  any rater 'visible':" if q == "q1" else "  all raters 'yes':",
          int((answers[q] == "visible").any(axis=1).sum()) if q == "q1" else int((answers[q] == "yes").all(axis=1).sum()))
print("\nLabels by Q2 majority:")
print(pd.crosstab(items["q2_majority"], items["label"]).to_string())
print("\nRecall (mean over 3 seeds): detected = predicted any damage; exact = correct class")
print(recall.round(3).to_string(index=False))

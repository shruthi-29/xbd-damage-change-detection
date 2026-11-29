"""Compare the E13 one-seed reproduction (seed 42) with the logged main run.

Usage: python compare_e13.py <logged xbd_results dir> <reproduction output dir> <output dir>
Writes e13_comparison.csv (metrics) and e13_checkpoints.csv (weight equality).
"""
import sys
from pathlib import Path

import pandas as pd
import torch

ORIG, REPRO, OUT = (Path(a) for a in sys.argv[1:4])
TOL = 0.01
ORDER = ["small_cnn_post", "resnet18_post", "resnet18_pair_concat", "resnet18_pair_absdiff", "resnet18_pair_concat_absdiff"]


def test_rows(d):
    m = pd.read_csv(d / "test_metrics_by_class_and_event.csv")
    m = m[(m.seed == 42) & (m["class"] == "ALL")]
    return m.pivot_table(index="model", columns="event", values=["macro_f1", "severity_mae", "accuracy"])


def val_rows(d):
    h = pd.read_csv(d / "training_history.csv")
    h = h[h.seed == 42]
    best = h.loc[h.groupby("model").validation_macro_f1.idxmax()]
    return best.set_index("model")[["validation_macro_f1", "epoch"]]


def tensors(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from tensors(v, f"{prefix}{k}.")
    elif torch.is_tensor(obj):
        yield prefix, obj


o, r = test_rows(ORIG), test_rows(REPRO)
ov, rv = val_rows(ORIG), val_rows(REPRO)
rows = []
for mdl in ORDER:
    row = {"model": mdl}
    for metric, ev in [("macro_f1", "ALL"), ("severity_mae", "ALL"), ("accuracy", "ALL"),
                       ("macro_f1", "hurricane-harvey"), ("macro_f1", "guatemala-volcano")]:
        a, b = o.loc[mdl, (metric, ev)], r.loc[mdl, (metric, ev)]
        key = metric if ev == "ALL" else f"{metric}_{ev.split('-')[1]}"
        row[f"{key}_logged"], row[f"{key}_repro"], row[f"{key}_delta"] = a, b, b - a
    row["val_macro_f1_logged"], row["val_macro_f1_repro"] = ov.loc[mdl, "validation_macro_f1"], rv.loc[mdl, "validation_macro_f1"]
    row["best_epoch_logged"], row["best_epoch_repro"] = int(ov.loc[mdl, "epoch"]), int(rv.loc[mdl, "epoch"])
    row["within_tolerance"] = abs(row["macro_f1_delta"]) <= TOL
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(OUT / "e13_comparison.csv", index=False)

ck = []
for mdl in ORDER:
    name = f"{mdl}_seed42.pt"
    a = dict(tensors(torch.load(ORIG / name, map_location="cpu", weights_only=False)))
    b = dict(tensors(torch.load(REPRO / name, map_location="cpu", weights_only=False)))
    unequal = [k for k in a if k not in b or not torch.equal(a[k], b[k])]
    ck.append({"checkpoint": name, "tensors": len(a), "unequal_tensors": len(unequal),
               "max_abs_weight_diff": max((float((a[k].float() - b[k].float()).abs().max()) for k in a if k in b and a[k].numel()), default=0.0)})
ck = pd.DataFrame(ck)
ck.to_csv(OUT / "e13_checkpoints.csv", index=False)

show = df[["model", "macro_f1_logged", "macro_f1_repro", "macro_f1_delta", "severity_mae_logged", "severity_mae_repro",
           "val_macro_f1_logged", "val_macro_f1_repro", "best_epoch_logged", "best_epoch_repro", "within_tolerance"]]
print(show.round(4).to_string(index=False))
print("\nmax |delta| over all metrics:", df.filter(like="_delta").abs().max().max())
print(ck.to_string(index=False))
print("\nALL WITHIN TOLERANCE" if df.within_tolerance.all() else "\nOUTSIDE TOLERANCE for: " + ", ".join(df.model[~df.within_tolerance]))

"""Cross-member reproduction check: re-evaluate shared main-run checkpoints.

Loads the frozen pipeline from notebooks/02_main_experiment.ipynb (no training),
evaluates every main-run checkpoint found in xbd_results/ on the validation and
test events, and compares macro-F1 and severity MAE with the logged values in
reports/progress_report/val_test_metrics_per_seed.csv.

Run from the repository root, after downloading the dataset (README, step 1) and
copying the shared checkpoints (e.g. resnet18_pair_absdiff_seed42.pt) into xbd_results/:

    python reports/reproducibility/evaluate_checkpoints.py

The first run builds the crop cache (about 15 GB of disk). Results are written to
reports/reproducibility/cross_member_check.csv.
"""
import ast
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # the notebook's figures must not open windows
ROOT = Path(__file__).resolve().parents[2]
TOLERANCE = 1e-3

main_cells = [
    "".join(cell["source"])
    for cell in json.loads((ROOT / "notebooks" / "02_main_experiment.ipynb").read_text(encoding="utf-8"))["cells"]
    if cell["cell_type"] == "code"
]
last = next(i for i, source in enumerate(main_cells) if "def train_model(" in source)
INDEX_ANCHOR = 'index_df = pd.read_csv(INDEX_PATH, dtype={"uid": str, "scene": str, "event": str})'
assert sum(INDEX_ANCHOR in source for source in main_cells[: last + 1]) == 1

RELOCATE = r'''
def relocate_images(frame):
    """Map the index's absolute image paths onto this machine's EXTRACT_DIR."""
    for column in ("pre_image", "post_image"):
        frame[column] = [
            str(EXTRACT_DIR / re.split(r"[\\/]xbd_extracted[\\/]", path)[-1].replace("\\", "/"))
            for path in frame[column]
        ]
    return frame
'''

G = {"__name__": "pipeline", "re": re}
log = io.StringIO()
print("Loading the pipeline from notebooks/02_main_experiment.ipynb (the first run builds the crop cache) ...")
with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
    exec(RELOCATE, G)
    for source in main_cells[: last + 1]:
        exec(source.replace(INDEX_ANCHOR, INDEX_ANCHOR + "\n    index_df = relocate_images(index_df)"), G)
    tree = ast.parse(next(source for source in main_cells if "def expected_calibration_error(" in source))
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(ast.Module(body=helpers, type_ignores=[]), "<metric helpers>", "exec"), G)
assert G["SMOKE_TEST"] is False, "The check must use the full-run configuration."
assert "rebuilding index" not in log.getvalue(), "Image paths could not be relocated; check the dataset location."

np, pd, torch = G["np"], G["pd"], G["torch"]
OUTPUT_DIR, DEVICE = G["OUTPUT_DIR"], G["DEVICE"]
logged = pd.read_csv(ROOT / "reports" / "progress_report" / "val_test_metrics_per_seed.csv")

rows = []
for model_name in G["MODEL_SPECS"]:
    for seed in G["SEEDS"]:
        checkpoint = OUTPUT_DIR / f"{model_name}_seed{seed}.pt"
        if not checkpoint.is_file():
            continue
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["config"] == {**G["RUN_CONFIG"], "model": model_name, "seed": seed}, f"{checkpoint.name}: config differs"
        model = G["make_model"](model_name).to(DEVICE)
        model.load_state_dict(saved["state_dict"])
        for split, frame in (("validation", G["val_df"]), ("test", G["test_df"])):
            logits, labels, _, _ = G["predict"](model, G["make_loader"](frame))
            pred = logits.argmax(axis=1)
            ref = logged[(logged["model"] == model_name) & (logged["seed"] == seed) & (logged["split"] == split)].iloc[0]
            row = {"model": model_name, "seed": seed, "split": split, "buildings": len(labels),
                   "macro_f1": G["macro_f1"](labels, pred), "logged_macro_f1": ref["macro_f1"],
                   "severity_mae": float(np.abs(labels - pred).mean()), "logged_severity_mae": ref["severity_mae"]}
            row["abs_diff_macro_f1"] = abs(row["macro_f1"] - row["logged_macro_f1"])
            row["abs_diff_severity_mae"] = abs(row["severity_mae"] - row["logged_severity_mae"])
            row["match"] = row["abs_diff_macro_f1"] < TOLERANCE and row["abs_diff_severity_mae"] < TOLERANCE
            rows.append(row)
            print(f"{model_name} seed {seed} {split:10s} macro-F1 {row['macro_f1']:.4f} "
                  f"(logged {row['logged_macro_f1']:.4f})  MAE {row['severity_mae']:.4f} "
                  f"(logged {row['logged_severity_mae']:.4f})  {'match' if row['match'] else 'DIFFERS'}")
        del model

if not rows:
    sys.exit(f"No main-run checkpoints found in {OUTPUT_DIR}. Copy the shared *.pt files there first.")
result = pd.DataFrame(rows)
out = ROOT / "reports" / "reproducibility" / "cross_member_check.csv"
result.to_csv(out, index=False)
print(f"\n{int(result['match'].sum())}/{len(result)} evaluations match the logged values "
      f"(tolerance {TOLERANCE}). Written to {out.relative_to(ROOT)}")
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
      "| torch", torch.__version__)

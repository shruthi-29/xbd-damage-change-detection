# E13 reproducibility checkpoint

**Result: passed.** We cloned the public repository into a new folder, installed a new virtual environment from `requirements.txt`, and retrained seed 42 for all five models. The results match the logged main run exactly: |Δ macro-F1| = 0 for every model, against a tolerance of 0.01. Every metric compared also has Δ = 0, and the trained weights are bit-identical.

## What was run

| Item | Value |
|---|---|
| Date | 2026-11-28 |
| Code | fresh `git clone` of this repository at commit `5b2c033` |
| Environment | new venv (Python 3.13.3), installed as documented in `requirements.txt`; full list in [`pip_freeze.txt`](pip_freeze.txt) |
| Key packages | torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1; CUDA 12.8, cuDNN 9.19 |
| Hardware | NVIDIA GeForce RTX 4090 (24 GB, driver 610.60), AMD Ryzen 9 7950X, 128 GB RAM, Windows 11 |
| Data | the same verified xBD archive and extracted folder as the main run (no re-download); the crop cache was rebuilt from scratch |
| Step 1 | smoke test: `notebooks/00_pipeline.ipynb` unchanged (`SMOKE_TEST = True`), output to `xbd_results_smoke/`; 2 min |
| Step 2 | one full seed: the same notebook with only `SMOKE_TEST = False` and `SEEDS = (42,)`, output to `xbd_results_repro/` (via `XBD_OUTPUT_DIR`); 127.9 min |
| Commands | [`run_e13.ps1`](run_e13.ps1) (both steps, executed with `jupyter nbconvert --execute`), then [`compare_e13.py`](compare_e13.py) |

## Comparison with the logged main run (seed 42, frozen test events)

| Model | Test macro-F1 logged | Reproduced | Δ | Severity MAE logged / reproduced | Best val macro-F1 (epoch) logged / reproduced |
|---|---|---|---|---|---|
| small_cnn_post | 0.2042 | 0.2042 | 0.0000 | 1.0168 / 1.0168 | 0.3054 (10) / 0.3054 (10) |
| resnet18_post | 0.2093 | 0.2093 | 0.0000 | 0.9205 / 0.9205 | 0.4423 (11) / 0.4423 (11) |
| resnet18_pair_concat | 0.2382 | 0.2382 | 0.0000 | 0.8757 / 0.8757 | 0.4450 (1) / 0.4450 (1) |
| resnet18_pair_absdiff | 0.2274 | 0.2274 | 0.0000 | 0.8805 / 0.8805 | 0.4588 (11) / 0.4588 (11) |
| resnet18_pair_concat_absdiff | 0.2441 | 0.2441 | 0.0000 | 0.8624 / 0.8624 | 0.4495 (9) / 0.4495 (9) |

The full table is in [`e13_comparison.csv`](e13_comparison.csv). It also covers accuracy and the per-event macro-F1 for hurricane-harvey and guatemala-volcano. The largest |Δ| across all of these metrics is 0.

[`e13_checkpoints.csv`](e13_checkpoints.csv) compares the saved checkpoints tensor by tensor and finds 0 unequal tensors in each of the five. The `.pt` files have the same sizes as the main run's, but their SHA-256 hashes differ, because each checkpoint also stores the wall-clock training time. The weights and the per-epoch metrics are identical.

## Scope

This rerun used the same machine, GPU and package versions as the main run. It shows three things:

- The public repository and documented setup are enough to retrain the models from a clean checkout.
- The smoke test writes to its own folder.
- Training is deterministic with the fixed seeds.

It does not test whether results match on different GPU hardware or with different library versions. Small numerical differences are possible there, and the 0.01 tolerance is set to allow for them.

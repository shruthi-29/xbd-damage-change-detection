# Cross-member reproduction check

**Run by:** Kavan Siddesh, 2026-11-30 18:21 (1.5 min).

**What was reproduced:** the reported validation and test results of the post-only baselines (Small CNN and ResNet-18, seed 42). I did not write these models or the training pipeline. No retraining; the shared checkpoints were re-evaluated.

## Setup

- Machine: the team's shared workstation, NVIDIA GeForce RTX 4090, PyTorch 2.11.0+cu128, Python 3.13.3.
- Fresh clone of the repository at commit `2551715` in a separate folder, with a new virtual environment built from README step 2 (PyTorch with CUDA 12.8, then `requirements.txt`).
- Dataset: the team's existing verified copy of `train_images_labels_targets.tar` on this machine (README step 1), passed in with `XBD_ARCHIVE` and `XBD_EXTRACT_DIR` instead of a second download.
- Checkpoints: `resnet18_post_seed42.pt` and `small_cnn_post_seed42.pt` copied into `xbd_results/`. Their SHA-256 hashes match `xbd_results/checkpoint_sha256.csv`.

## Command

```
python reports/reproducibility/evaluate_checkpoints.py
```

## Result

4/4 evaluations match the logged values (tolerance 0.001).

```
small_cnn_post seed 42 validation macro-F1 0.3054 (logged 0.3054)  MAE 1.0090 (logged 1.0090)  match
small_cnn_post seed 42 test       macro-F1 0.2042 (logged 0.2042)  MAE 1.0168 (logged 1.0168)  match
resnet18_post seed 42 validation macro-F1 0.4423 (logged 0.4423)  MAE 0.6379 (logged 0.6379)  match
resnet18_post seed 42 test       macro-F1 0.2093 (logged 0.2093)  MAE 0.9205 (logged 0.9205)  match
```

Per-split values are in `cross_member_check.csv`.

## Problems and limits

- None during the run. The first run in the new clone built the crop cache (about 15 GB).
- This was the same machine the results were produced on, so it shows the code and checkpoints reproduce from a clean clone and environment, not that they transfer to different hardware.

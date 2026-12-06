# Experiment configurations

One file per reported experiment, listing the settings behind its results. The notebooks define these settings in code; these files are the human-readable record. Where a run saved its own configuration, the file names it under `saved_config`.

| File | Experiment | Notebook |
|---|---|---|
| `main_experiment.json` | 5 models × 3 seeds, main-run test evaluation | `02_main_experiment.ipynb` |
| `followup_A_posthoc.json` | Follow-up A: temperature scaling, class offsets, seed ensembles | `03_followup_A_posthoc.ipynb` |
| `followup_B_recipe_v2.json` | Follow-up B: combined training recipe v2 | `04_followup_B_recipe_v2.ipynb` |
| `e10_size_padding.json` | E10: building size and crop padding strata | `05_e10_size_padding.ipynb` |
| `e11_audit.json` | E11: blind visibility audit of Harvey damaged buildings | `scripts/e11_make_audit_kit.py`, `scripts/e11_analyze.py` |
| `e12_loeo.json` | E12: leave-one-event-out over the 8 development events | `06_e12_loeo.ipynb` |

Checkpoints store the configuration they were trained with, and the notebooks reuse a checkpoint only if its stored configuration matches exactly.

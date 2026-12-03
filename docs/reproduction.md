# Scientific reproduction

## Recompute the reported metrics (with authorized local exports)

The public source release excludes the two trait prediction CSVs that contain original per-image measurement values (`final_test_predictions_v1.csv` and `full_finetune_validation_predictions_v1.csv`). They remain in the local research archive pending confirmation of redistribution rights. Full metric recomputation requires an authorized copy of the held-out prediction CSV at its original path; the public aggregate tables and figures can be inspected independently. The frozen split contains IDs, derived group codes and split assignments, not the original trait values.

To regenerate figures using only the public aggregate figure tables, run `python figures/make_figures.py`. The full metric check also needs the authorized local trait test predictions at `models/final/FieldTrait_final_test_export/final_test_predictions_v1.csv`.

From the repository root, in an environment with NumPy, pandas and scikit-learn:

```bash
python scripts/reproduce_results.py
python figures/make_figures.py
```

The first command checks the frozen group-aware trait split, recomputes regression and classification metrics from archived held-out predictions, and verifies the reported long-tail metrics. It writes new results only under `data/processed/reproduction/metrics/`. No model inference or training takes place. Figures are rebuilt from the exported figure input tables. This check was executed successfully against the original exported data.

## Original experimental record

`original_notebooks/fieldtrait_development_source.ipynb` preserves the original development code, including the final held-out evaluation cells 34 and 55 and the actual Kaggle recovery/resume history. Cell numbers refer to the original 56-cell notebook, starting at one. Do not use Run All on this archival notebook: it includes session-specific paths and account-specific checkpoint persistence operations. The test splits are closed; they must not be used for model selection or tuning.

## Optional fresh training (not required for app use or submission verification)

Install the application dependencies as documented in `docs/installation.md`, then install `requirements-reproduction.txt`. A GPU-enabled Linux/Jupyter environment is recommended. The original training environment was Kaggle; the separate local application package inventory does not establish the exact Kaggle package versions. Download the original datasets independently under their respective access and license terms:

* PlantTraits2024: https://www.kaggle.com/competitions/planttraits2024 — `train.csv` and `train_images/` under `data/raw/planttraits2024/`.
* Pl@ntNet-300K-v2: https://zenodo.org/records/10419064 — extract `images.zip` with `images/` directly under `data/raw/plantnet300k_v2/`; put `plantnet300K_metadata.csv` and `species_metadata.csv` in the same dataset root. Keep the original train/val/test assignment.

Open Jupyter from the repository root. Set the dataset paths in the first code cell or via the documented environment variables. Training is disabled by default; explicitly set `RUN_TRAINING = True` only for a new reproduction run.

| Notebook | Source cells | Procedure |
|---|---|---|
| `01_trait_training.ipynb` | 11, 16, 18, 19, 21, 30 | Constant baseline, frozen EfficientNet-B0 features, single/multitask heads, partial/full fine-tuning. |
| `02_species_training.ipynb` | 47, 49 | Frozen-backbone warm-up and ten full fine-tuning epochs. Later actual Kaggle resume stages are in archived cells 51, 52, 54. |

The adapted notebooks retain the original training logic and hyperparameters where possible. They use local dataset and checkpoint paths, remove automatic Kaggle uploads/downloads, use zero DataLoader workers, and isolate output under `data/processed/reproduction/`. The trait notebook copies the frozen split and original transform into the reproduction workspace; the original full-fine-tune cell also recalculates train-derived transforms locally. A stray unmatched closing parenthesis in original cell 21 was fixed. The species notebook uses the earlier full-training implementation (49), rather than recreating the sequence of interrupted sessions. Run stages in order, preferably in a fresh kernel and output directory. To resume species full training, use the full-training cell with the existing local checkpoint and history. Only load checkpoints created by your own run or from a trusted verified source; training state includes Python objects.

Both adapted notebooks pass notebook format and Python syntax checks. They have **not** been end-to-end trained or validated on the original image datasets in this packaging session. Hardware, stochastic training and differences in library versions can change fresh training results. The original final model weights and held-out results remain unchanged. Do not use the held-out test set for further tuning. The original final evaluation code is preserved, not executed by these training notebooks.

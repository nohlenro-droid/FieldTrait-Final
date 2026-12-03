# Preliminary study: maize growth prediction

This is the earlier UNL plant-growth branch, retained to document the development of FieldTrait. It is separate from the final trait and species classifiers. The stored CSVs are the original outputs with image locations converted to portable paths; measurements, split assignments and model settings have not been changed.

## Data and environment

Obtain the original UNL_PGCDataset from its provider under the applicable terms: https://plantvision.unl.edu/datasets/ . Do not redistribute the original images without permission. Place the extracted data in this structure:

```text
preliminary_study/
  Panicoid_Phenomap-1/
    UNL_PGCDataset/
      Plant001-9/
        SideView0/
          Day_001.png
          ...
        plant_notes.txt (if provided)
  csvs/
  src/
  results/
```

The paths are resolved relative to the script location, not a particular Windows user or working directory. The CSV image paths use forward slashes relative to `preliminary_study`. Scripts 01–04 and 05–13 now share the `csvs/` directory. Install the project dependencies, including pandas, numpy, opencv-python, scikit-learn, torch, torchvision and Pillow. The CNN feature extractor may download the pretrained MobileNetV3-Small weights on first use.

## Reproduction

Preserve the submitted results: run in a separate working copy because scripts write CSVs, results and model files, and script 04 clears old generated QC images. Run scripts in numerical order from 01 to 13. For example, from the repository root:

```bash
python preliminary_study/src/01_create_development_subset.py
python preliminary_study/src/02_create_metadata.py
python preliminary_study/src/03_create_sequences.py
python preliminary_study/src/04_extract_all_heights.py
```

Continue with 05 (growth targets), 06 (regression features), 07 (regression baselines), 08 (dynamic sampler), 09 (CNN features), 10 (CNN-GRU training), 11 (validation analysis), 12 (input-length comparison), and 13 (regression versus CNN-GRU comparison). Steps 09–13 need the feature files and/or checkpoint created by the previous steps. The original images and generated features/checkpoints are not part of the source package. The archived outputs describe the earlier exploratory study, not the final FieldTrait held-out tests. Full image-based reproduction and retraining have not been verified after the path changes.

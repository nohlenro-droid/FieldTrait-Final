# FieldTrait

**AI-assisted plant phenotyping and species recognition from photographs**

Final project for the AI course, University of North Carolina at Charlotte, Fall 2026.

FieldTrait estimates six functional plant traits from an image and suggests possible plant species. It combines two independently trained EfficientNet-B0 models with a browser-based application. The project started as a plant-growth forecasting study; after the original onion experiment could not be continued, a preliminary maize growth study was followed by the final image-based phenotyping and species-recognition project.

[Final report (PDF)](docs/FieldTrait_Final_Report_AI_Disclosure.pdf) · [Installation](docs/installation.md) · [Scientific reproduction](docs/reproduction.md) · [Preliminary study](preliminary_study/README.md)

## Public version: what works and what requires additional setup

This repository is the public research-source version of FieldTrait, not a hosted demo or a fully preconfigured copy of the application shown during the presentation. The application code includes the optional external API integrations, but personal API credentials are intentionally not distributed.

**Required model files:** A GitHub clone alone cannot run inference. The two project-trained EfficientNet-B0 checkpoints must be obtained through an authorized channel; they are not currently available as public release assets. The setup script verifies those files and downloads the two upstream models (YOLO-World and CLIP). See [model setup](docs/installation.md#model-files).

Once the model files are installed, the default mode works without private API keys. The following table describes what to expect:

| Feature | Default mode (no private API keys) | Optional authenticated services |
|---|---|---|
| Six functional trait estimates | Available using the local trait model | Same local model |
| Top-five species suggestions | Available using the local 1,000-class classifier | Same local classifier |
| Multi-plant detection and personal plant library | Available | Available |
| Search for another species | Manual name search; internet access required for live lookup | Pl@ntNet can provide additional image-based suggestions |
| Botanical reference profiles and images | Available information from accessible sources; coverage may be incomplete | Additional information from configured Perenual and Trefle services, subject to availability |

To enable the authenticated integrations, obtain your own API credentials from the providers and configure a local `.env` file as described in [Optional API setup](docs/installation.md#optional-external-api-configuration). No source-code changes or model retraining are required. Provider accounts, usage limits, network access and applicable terms still apply. The default mode is not entirely offline: live reference lookup uses the internet. Images submitted to the optional Pl@ntNet fallback are transmitted to that external service.

## What the application does

- Analyze a single plant or select a region from a photograph containing multiple plants. Automatic region detection uses YOLO-World; manual selection is also available.
- Predict stem specific density, specific leaf area, plant height, seed dry mass, leaf nitrogen per area and leaf area.
- Suggest five species from a local 1,000-class classifier. Users compare the candidates and confirm an identity instead of accepting the highest score automatically.
- Retrieve botanical reference information and images from available external sources. Pl@ntNet image-based fallback is optional; name search remains available without a Pl@ntNet key.
- Store user-confirmed observations in a local personal library. Visual similarity uses CLIP embeddings and does not retrain the evaluated species classifier.

The application is a research prototype. Trait estimates represent learned associations in the training data, not direct measurements of an individual plant. The full application, personal memory and external identification services were not evaluated as a single scientific model.

## Scientific results

### Functional trait prediction

PlantTraits2024 was divided into 44,374 training, 5,537 validation and 5,578 held-out test images using group-aware splitting by trait signature. Model selection was based on validation performance. The final model is a fully fine-tuned EfficientNet-B0 with six regression outputs.

| Held-out test metric | Constant baseline | Final model |
|---|---:|---:|
| Mean standardized MAE | 0.752 | 0.599 |
| Mean standardized R² | — | 0.233 |

The standardized MAE decreased by approximately 20.4%. Metrics above are in the transformed, standardized target space. Five of the six raw-scale R² values were negative, so the improvement does not establish accurate absolute physical measurements.

![Validation model comparison](figures/01_trait_model_comparison.png)

### Species recognition

The independent classifier was trained on Pl@ntNet-300K-v2. The original split was retained, and the selected checkpoint (epoch 8) was chosen using validation macro recall before the held-out evaluation.

| Held-out test metric | Result |
|---|---:|
| Test images | 31,106 |
| Species | 1,000 |
| Top-1 accuracy | 77.95% |
| Top-5 accuracy | 93.66% |
| Macro recall | 34.43% |
| Macro F1 | 35.05% |

Performance varies strongly with training frequency: top-1 accuracy was 15.07% for species with fewer than 20 training images and 85.74% for species with at least 500 training images. The overall accuracy therefore does not imply uniformly reliable recognition across species.

![Species performance by training frequency](figures/04_species_long_tail.png)

## 1. Run FieldTrait locally

Requirements: Git, Conda, Python 3.12 and sufficient disk space for the model files (approximately 400 MiB) and Python dependencies.

```bash
git clone https://github.com/nohlenro-droid/FieldTrait-Final.git
cd FieldTrait-Final
conda env create -f environment.yml
conda activate fieldtrait_app
```

The four checkpoints are not stored in Git. Obtain the two project-trained checkpoints through an authorized channel and follow [the installation guide](docs/installation.md#model-files). The included downloader verifies every file against `models/weights_manifest.csv` and obtains the upstream YOLO and CLIP checkpoints from their official sources. Public availability of the two project-trained checkpoints remains pending redistribution review; a clone alone is not currently sufficient to run inference.

```bash
python scripts/download_weights.py --project-model-dir /path/to/project-checkpoints
```

```bash
python scripts/verify_setup.py
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in a browser. The `/health` endpoint reports model and metadata loading status.

API keys are optional for local inference. Follow the [optional API setup instructions](docs/installation.md#optional-external-api-configuration) to enable additional services using your own credentials. The personal library is stored locally; this prototype is not configured as a secure public multi-user service.

The application was also installed in a fresh Conda environment on the original Windows computer. All seven reported smoke tests passed: startup, single-plant analysis, six trait outputs, species recognition, manual name search, multi-plant detection and saving an observation. These tests used the local verified checkpoints. A subsequent fresh clone from public GitHub was also successfully started and tested on the same Windows computer using the clean environment, the locally supplied project checkpoints and the upstream weight download workflow. A separate physical computer has not been tested. These tests do not establish public availability of the two project-trained checkpoints.

## 2. Recompute the reported results

The public source release excludes the two trait prediction CSVs that contain original per-image measurement values (`final_test_predictions_v1.csv` and `full_finetune_validation_predictions_v1.csv`). They remain in the local research archive pending confirmation of redistribution rights. Full metric recomputation requires an authorized copy of the held-out prediction CSV at its original path; the public aggregate tables and figures can be inspected independently. The frozen split contains IDs, derived group codes and split assignments, not the original trait values.

With the archived evaluation files present, install the additional analysis dependencies and run from the repository root:

```bash
python -m pip install -r requirements-reproduction.txt
python scripts/reproduce_results.py
python figures/make_figures.py
```

The metric script checks the frozen group-aware split and recalculates the regression and classification metrics from saved held-out predictions. This was successfully checked against the original exports. It does not retrain either network or run inference on the test images. See `docs/reproduction_metric_check.txt` for the recorded output.

## 3. Reproduce training

The [reproduction guide](docs/reproduction.md) explains the required dataset layout, training sequence and output locations. Training is disabled by default in the adapted notebooks.

| Notebook | Purpose |
|---|---|
| `notebooks/01_trait_training.ipynb` | Constant baseline, frozen feature models, partial and full fine-tuning |
| `notebooks/02_species_training.ipynb` | Classifier warm-up and full fine-tuning |
| `original_notebooks/fieldtrait_development_source.ipynb` | Original experimental code and interrupted-session history; not a Run All workflow |

Fresh training requires the original datasets and preferably a GPU. The adapted notebooks have been syntax-checked but not fully retrained. The held-out splits are closed and must not be used for further tuning.

## Repository layout

```text
app/                   FastAPI backend and browser interface
data/                  Split assignments and target transformations
models/                Checkpoint manifest and trait experiment exports
notebooks/             Adapted training workflows
original_notebooks/    Archived development code
results/               Evaluation exports and training summaries
figures/               Scientific figures and plotting script
preliminary_study/     Earlier maize height and growth prediction study
scripts/               Setup and metric verification
docs/                  Report and reproduction instructions
```

## Data sources and third-party software

- [PlantTraits2024 – FGVC11](https://www.kaggle.com/competitions/planttraits2024): functional trait regression.
- [Pl@ntNet-300K-v2](https://doi.org/10.5281/zenodo.10419064): species classification.
- [UNL plant phenotyping datasets](https://plantvision.unl.edu/datasets/): preliminary maize growth study.
- [PyTorch and torchvision](https://pytorch.org/): neural network training and inference.
- [Ultralytics](https://www.ultralytics.com/license): YOLO-World detection; AGPL-3.0 obligations must be considered before public distribution.
- [OpenAI CLIP](https://github.com/openai/CLIP): visual embeddings; upstream source distributed under MIT.
- GBIF, Wikipedia/Wikimedia, Perenual, Trefle and Pl@ntNet: external botanical information and identification services, subject to their respective terms.

Original training images, private observations, credentials and local databases are excluded. Selected example images and the two measurement-bearing trait prediction CSVs are kept local pending redistribution review. Dataset-derived exports and trained checkpoints remain subject to applicable source-data terms; see [third-party and redistribution notes](docs/third_party.md). The original FieldTrait software source is licensed under AGPL-3.0; see [LICENSE](LICENSE) and [license scope](LICENSE_SCOPE.md). No blanket license for third-party material is implied by this README.

## Report and AI assistance

The final report documents the scientific methods, results, limitations and individual contribution. ChatGPT was used as a development and writing aid, as disclosed in the report. The reported metrics are based on the saved experimental outputs, not generated estimates.

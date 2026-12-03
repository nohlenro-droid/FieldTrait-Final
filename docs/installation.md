# Local application setup

## Environment

The original Windows app used Python 3.12.16. `requirements-observed.txt` records the original package inventory; `requirements.txt` is the proposed direct-dependency specification, not a verified cross-platform lockfile. The exact CLIP source commit has not been recorded. The Kaggle training environment is separate.

From the repository root, with Git and Conda installed:

```bash
conda env create -f environment.yml
conda activate fieldtrait_app
```

If that environment already exists, use a separate environment for the clean test:

```bash
conda env create -n fieldtrait_clean -f environment.yml
conda activate fieldtrait_clean
```

Do not replace an existing working environment. A fresh Conda environment was successfully installed and tested on the original Windows computer, using the existing local model artifacts.

## Model files

| Required local path | Source / availability |
|---|---|
| `models/final/FieldTrait_full_finetune_export/efficientnet_b0_full_finetune_multitask_v1.pt` | Project-trained trait checkpoint; public distribution pending review |
| `models/final/species/species_b0_best_model.pt` | Project-trained species checkpoint; public distribution pending review |
| `yolov8s-worldv2.pt` | [Ultralytics official v8.4.0 asset](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt); verify against the manifest |
| `weights/clip/ViT-B-32.pt` | [OpenAI CLIP upstream](https://github.com/openai/CLIP); ViT-B/32 checkpoint |

All four files are excluded from Git. The exact sizes and SHA-256 values are in `models/weights_manifest.csv`. Do not assume a newly downloaded file with the same name is identical; run the verification script before loading any checkpoint. Only load trusted checkpoints. The original development machine contains all four verified files. The public project checkpoint release has not been published. The downloader uses the official YOLO and CLIP asset URLs, verifies size and SHA-256, and does not replace a valid existing checkpoint. The official CLIP URL embeds the expected hash. The YOLO file must still be checked against the manifest on download.

With the two project-trained checkpoints obtained through an authorized channel, place them together in a local directory (outside the repository is fine). From the repository root, run:

```bash
python scripts/download_weights.py --project-model-dir /path/to/project-checkpoints
```

The script copies the two verified local checkpoints into the required directories and retrieves missing upstream weights. If an authorized public GitHub release is subsequently published, the script also accepts `--project-release-url` followed by its confirmed release-download base URL. No release URL is asserted to exist yet. Existing verified files are reused.

The backend also requires `results/FieldTrait_species_final_test_export.zip` with the 1,000-species mapping. The distribution of this dataset-derived export is subject to the source-data review.

## Start and verify

```bash
python scripts/verify_setup.py
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000, http://127.0.0.1:8000/health and http://127.0.0.1:8000/capabilities. Test a non-private plant photograph, the trait estimates, species candidates, name search and multi-plant selection. The verification script checks artifact integrity; it is not an inference test.

## Optional external API configuration

The public research-source version deliberately ships without private credentials. After installing all four required model files, you can run the local trait regressor, species classifier, multi-plant detection and personal library without configuring any authenticated botanical service. Live taxonomic lookup and reference content still require internet access. Missing API keys are an expected configuration state, not an installation error.

### 1. Obtain your own credentials

| Service | Environment variable | Purpose |
|---|---|---|
| [Pl@ntNet developer portal](https://my.plantnet.org/doc/getting-started/introduction) | `PLANTNET_API_KEY` | Additional image-based species identification when local suggestions do not match |
| [Perenual API documentation](https://perenual.com/docs/api) | `PERENUAL_API_KEY` | Additional plant reference information |
| [Trefle developer portal](https://trefle.io/) | `TREFLE_API_TOKEN` | Additional botanical reference data |

Create accounts and obtain credentials for only the services you wish to use. Check the providers' current access conditions, quotas and fees. A valid key does not guarantee coverage for every species. Do not use the project author's credentials.

### 2. Configure your local installation

Stop the running server. From the repository root, create `.env` from the supplied template **only if it does not already exist**. On Windows PowerShell:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

On macOS/Linux:

```bash
[ -f .env ] || cp .env.example .env
```

Open `.env` in a text editor and enter your own credentials after the relevant equals signs. Leave unneeded services blank. The template format is:

```dotenv
PERENUAL_API_KEY=
TREFLE_API_TOKEN=
PLANTNET_API_KEY=
```

Save the local file in the repository root, not the backend folder. Never commit `.env`, include credentials in screenshots, or share them publicly. `.env.example` contains only the empty variable names. The backend loads the local configuration at startup; inherited environment variables may take precedence.

### 3. Restart and check the optional features

```bash
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and refresh the page. The endpoint http://127.0.0.1:8000/capabilities reports `plantnet_configured: true` when a nonempty Pl@ntNet key is configured, or `false` without one. This is a configuration indicator, not a credential-validity test.

Without Pl@ntNet, the interface displays **Search for another species**, which opens the manual name search. With a configured key, additional image-based suggestions can be requested. When using this fallback, the selected image is sent to Pl@ntNet. If the service fails or returns no suggestions, the manual route remains available. Perenual and Trefle can enrich reference information when configured; missing keys, limited coverage or service errors may leave some information unavailable. No retraining or modification of the local AI models is needed to enable the integrations.

The local inference and no-key workflow were tested in the original and clean Windows environments. The author subsequently confirmed a successful fresh-clone application test on the same computer using the supplied project checkpoints and upstream download workflow. The optional services depend on valid credentials and provider availability; every authenticated service combination and a separate computer have not been independently tested.

Keep the app on a local connection. The local personal-memory feature does not establish authentication or isolation for a public multi-user deployment.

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

The default mode does not require API keys for local trait and species inference. Live reference information and taxonomic lookup still require network access. Copy `.env.example` to `.env` only if optional authenticated services are needed. Use your own `PLANTNET_API_KEY`, `PERENUAL_API_KEY` and `TREFLE_API_TOKEN`. Never publish `.env`.

With Pl@ntNet configured, the app can request additional image-based species suggestions. Without it, the interface directs the user to name search. API errors should also leave the manual identification route available. The original local workflow and the no-key fallback were tested in the existing Windows environment; the final no-key behavior was confirmed after the fallback v2 update. Seven application smoke tests passed in the fresh Windows environment, including local inference and personal-library storage. A fresh clone on a separate computer and real upstream checkpoint downloads remain untested.

Keep the app on a local connection. The local personal-memory feature does not establish authentication or isolation for a public multi-user deployment.

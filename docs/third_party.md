# Third-party materials and redistribution review

This project combines original research code, external libraries, pretrained models, dataset-derived records and original trained checkpoints. The source-code license and the rights to distribute data or weights are distinct questions.

| Component | Source / status |
|---|---|
| Ultralytics / YOLO-World | https://www.ultralytics.com/license — upstream AGPL-3.0 option and enterprise alternative. The original FieldTrait software is licensed under AGPL-3.0; see LICENSE_SCOPE.md. |
| OpenAI CLIP source | https://github.com/openai/CLIP/blob/main/LICENSE — MIT, copyright 2021 OpenAI. Obtain pretrained weights from upstream and verify hashes. |
| PlantTraits2024 | https://www.kaggle.com/competitions/planttraits2024/rules — The supplied competition rules permit academic pretrained models and restrict extra training data and private sharing during the competition. They do not explicitly authorize redistribution of the original dataset or trained checkpoints. The organizers identify iNaturalist/GBIF images and TRY trait data as sources: https://sites.google.com/view/fgvc11/competitions/planttraits2024. TRY data are generally available under CC BY 4.0; retain applicable source attribution. |
| Pl@ntNet-300K-v2 | https://doi.org/10.5281/zenodo.10419064 — the v2 Zenodo dataset record lists CC BY 4.0; the per-image licenses include CC BY-SA, CC BY-NC and CC BY-NC-SA. Retain photographer attribution and license fields in authorized exports. Cite Garcin et al., Pl@ntNet-300K: a plant image dataset with high label ambiguity and a long-tailed distribution, NeurIPS Datasets and Benchmarks 2021, and the v2 dataset DOI. No blanket permission for all materials is assumed. |
| UNL plant phenotyping | https://plantvision.unl.edu/datasets/ — verify permission for the specific maize dataset and any derived image examples. |

Before publishing, confirm the rights to release original project source, including any university or course-specific conditions. Review distribution rights for the dataset-derived split lists, metadata, per-image predictions, figures and report illustrations, and the two trained checkpoints. Keep unverified artifacts local rather than releasing them through Git or GitHub Releases. Image exclusion rules are already in place for selected example images. Review remaining screenshots and notebook contents separately.

The four checkpoint paths and hashes are recorded in `models/weights_manifest.csv`. A public model release is not yet available. The downloader obtains upstream weights and checks all files against the manifest; the two original checkpoints must be supplied through an authorized channel. The README and installation guide must reflect the actual availability of the release.

External API and reference information providers retain their own terms and attribution requirements. Do not publish private observations or credentials. An original-code license does not relicense third-party data, weights, images, or software.

## Public source release boundary

The public source release excludes the two trait prediction CSVs that contain original per-image measurement values (`final_test_predictions_v1.csv` and `full_finetune_validation_predictions_v1.csv`). They remain in the local research archive pending confirmation of redistribution rights. Full metric recomputation requires an authorized copy of the held-out prediction CSV at its original path; the public aggregate tables and figures can be inspected independently. The frozen split contains IDs, derived group codes and split assignments, not the original trait values.

The Pl@ntNet metadata and derived species evaluation records retain the original attribution and image license fields; source: Garcin et al., Pl@ntNet-300K-v2, DOI 10.5281/zenodo.10419064, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The evaluation predictions and metrics are additions by this project. Original image licenses are unchanged. The UNL download form permits use for any purpose under the Toronto Agreement, subject to the stated marker-publication condition; the dataset is described in the 2018 paper DOI 10.1186/s13007-018-0303-x. Selected image examples remain excluded as a precaution. Project-trained weights remain local pending redistribution clearance.

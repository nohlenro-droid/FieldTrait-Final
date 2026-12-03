from pathlib import Path
import argparse
import zipfile

import pandas as pd
import torch

from PIL import Image
from torchvision import transforms


# ============================================================
# IMPORT MODELS
# ============================================================

try:
    from . import models
except ImportError:
    import models


# ============================================================
# PATHS
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent.parent

SPECIES_EXPORT_ZIP = (
    PROJECT_ROOT
    / "results"
    / "FieldTrait_species_final_test_export.zip"
)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225
]


inference_transform = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            IMAGENET_MEAN,
            IMAGENET_STD
        )
    ]
)


# ============================================================
# SPECIES METADATA
# ============================================================

def load_species_metadata():

    if not SPECIES_EXPORT_ZIP.exists():

        raise FileNotFoundError(
            "Species evaluation export not found:\n"
            f"{SPECIES_EXPORT_ZIP}"
        )

    with zipfile.ZipFile(
        SPECIES_EXPORT_ZIP,
        "r"
    ) as archive:

        names = archive.namelist()

        metadata_candidates = [
            name
            for name in names
            if Path(name).name == "species_metadata.csv"
        ]

        if not metadata_candidates:

            raise FileNotFoundError(
                "species_metadata.csv was not found "
                "inside the Species export ZIP."
            )

        metadata_name = metadata_candidates[0]

        with archive.open(
            metadata_name
        ) as file:

            metadata = pd.read_csv(
                file
            )

    if "species_id" not in metadata.columns:

        raise RuntimeError(
            "species_id column missing "
            "from species metadata."
        )

    return metadata


# ============================================================
# PREPARE IMAGE
# ============================================================

def prepare_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    with Image.open(
        image_path
    ) as image:

        image = image.convert(
            "RGB"
        )

        tensor = inference_transform(
            image
        )

    return tensor.unsqueeze(0)


# ============================================================
# TRAIT PREDICTION
# ============================================================

def predict_traits(image_tensor):

    with torch.inference_mode():

        output = models.trait_model(
            image_tensor
        )

    standardized_predictions = (
        output[0]
        .cpu()
        .tolist()
    )

    results = []

    for target, standardized_value in zip(
        models.trait_targets,
        standardized_predictions
    ):

        config = (
            models.trait_target_config[
                target
            ]
        )

        inverse = (
            models.inverse_trait_prediction(
                standardized_value,
                config
            )
        )

        results.append(
            {
                "target":
                    target,

                "trait_name":
                    config[
                        "trait_name"
                    ],

                "standardized_value":
                    inverse[
                        "standardized_value"
                    ],

                "raw_value":
                    inverse[
                        "raw_value"
                    ]
            }
        )

    return results


# ============================================================
# SPECIES PREDICTION
# ============================================================

def predict_species(
    image_tensor,
    species_metadata,
    top_k=5
):

    with torch.inference_mode():

        logits = models.species_model(
            image_tensor
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        top_probabilities, top_indices = (
            torch.topk(
                probabilities,
                k=top_k,
                dim=1
            )
        )

    top_probabilities = (
        top_probabilities[0]
        .cpu()
        .tolist()
    )

    top_indices = (
        top_indices[0]
        .cpu()
        .tolist()
    )

    metadata_lookup = (
        species_metadata
        .set_index(
            "species_id"
        )
    )

    results = []

    for rank, (
        species_id,
        probability
    ) in enumerate(
        zip(
            top_indices,
            top_probabilities
        ),
        start=1
    ):

        row = (
            metadata_lookup.loc[
                species_id
            ]
        )

        results.append(
            {
                "rank":
                    rank,

                "species_id":
                    int(
                        species_id
                    ),

                "species":
                    str(
                        row.get(
                            "species",
                            ""
                        )
                    ),

                "full_species":
                    str(
                        row.get(
                            "full_species",
                            ""
                        )
                    ),

                "genus":
                    str(
                        row.get(
                            "genus",
                            ""
                        )
                    ),

                "family":
                    str(
                        row.get(
                            "family",
                            ""
                        )
                    ),

                "confidence":
                    float(
                        probability
                    )
            }
        )

    return results


# ============================================================
# COMPLETE ANALYSIS
# ============================================================

def analyze_image(image_path):

    print(
        "\n================================"
    )

    print(
        "FIELDTRAIT IMAGE ANALYSIS"
    )

    print(
        "================================\n"
    )

    print(
        "Image:",
        Path(
            image_path
        ).resolve()
    )

    print(
        "Device:",
        models.DEVICE
    )

    print(
        "\nLoading models..."
    )

    models.load_all_models()

    print(
        "\nLoading species metadata..."
    )

    species_metadata = (
        load_species_metadata()
    )

    print(
        "Species metadata:",
        len(
            species_metadata
        ),
        "species"
    )

    print(
        "\nPreparing image..."
    )

    image_tensor = prepare_image(
        image_path
    )

    image_tensor = image_tensor.to(
        models.DEVICE
    )

    print(
        "Running trait model..."
    )

    trait_results = predict_traits(
        image_tensor
    )

    print(
        "Running species model..."
    )

    species_results = predict_species(
        image_tensor,
        species_metadata,
        top_k=5
    )

    return (
        trait_results,
        species_results
    )


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(
    trait_results,
    species_results
):

    print(
        "\n================================"
    )

    print(
        "FUNCTIONAL TRAITS"
    )

    print(
        "================================\n"
    )

    for result in trait_results:

        print(
            result[
                "trait_name"
            ]
        )

        print(
            f"  Target: "
            f"{result['target']}"
        )

        print(
            f"  Predicted value: "
            f"{result['raw_value']:.4f}"
        )

        print()


    print(
        "================================"
    )

    print(
        "TOP-5 SPECIES"
    )

    print(
        "================================\n"
    )

    for result in species_results:

        print(
            f"{result['rank']}. "
            f"{result['species']}"
        )

        print(
            f"   Confidence: "
            f"{result['confidence'] * 100:.2f}%"
        )

        print(
            f"   Genus: "
            f"{result['genus']}"
        )

        print(
            f"   Family: "
            f"{result['family']}"
        )

        print()


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Run FieldTrait trait and "
            "species prediction on one image."
        )
    )

    parser.add_argument(
        "image",
        help="Path to a plant image"
    )

    args = parser.parse_args()

    traits, species = analyze_image(
        args.image
    )

    print_results(
        traits,
        species
    )
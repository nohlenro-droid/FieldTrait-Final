from pathlib import Path
import math

import torch
import torch.nn as nn

from torchvision.models import efficientnet_b0


# ============================================================
# PROJECT PATHS
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent.parent

TRAIT_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "final"
    / "FieldTrait_full_finetune_export"
    / "efficientnet_b0_full_finetune_multitask_v1.pt"
)

SPECIES_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "final"
    / "species"
    / "species_b0_best_model.pt"
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# TRAIT MODEL
# ============================================================

class TraitHead(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.LayerNorm(1280),   # index 0
            nn.Linear(1280, 256), # index 1
            nn.ReLU(),            # index 2
            nn.Dropout(0.20),     # index 3

            nn.Linear(256, 64),   # index 4
            nn.ReLU(),            # index 5
            nn.Dropout(0.10),     # index 6

            nn.Linear(64, 6)      # index 7
        )

    def forward(self, x):
        return self.network(x)


class FieldTraitModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = efficientnet_b0(
            weights=None
        )

        # Original EfficientNet classifier is not used.
        self.backbone.classifier = nn.Identity()

        self.head = TraitHead()

    def forward(self, x):

        features = self.backbone(x)

        predictions = self.head(features)

        return predictions


# ============================================================
# LOAD TRAIT MODEL
# ============================================================

def load_trait_model():

    if not TRAIT_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Trait model not found:\n"
            f"{TRAIT_MODEL_PATH}"
        )

    checkpoint = torch.load(
        TRAIT_MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    model = FieldTraitModel()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    targets = checkpoint["targets"]

    target_config = checkpoint["target_config"]

    return (
        model,
        targets,
        target_config,
        checkpoint
    )


# ============================================================
# SPECIES MODEL
# ============================================================

def load_species_model():

    if not SPECIES_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Species model not found:\n"
            f"{SPECIES_MODEL_PATH}"
        )

    checkpoint = torch.load(
        SPECIES_MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    num_classes = int(
        checkpoint["num_classes"]
    )

    model = efficientnet_b0(
        weights=None
    )

    in_features = (
        model.classifier[1].in_features
    )

    model.classifier[1] = nn.Linear(
        in_features,
        num_classes
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    return (
        model,
        checkpoint
    )


# ============================================================
# TRAIT INVERSE TRANSFORMATION
# ============================================================

def inverse_trait_prediction(
    standardized_value,
    config
):

    mean = float(
        config["mean"]
    )

    std = float(
        config["std"]
    )

    transformed_value = (
        standardized_value * std
        + mean
    )

    transform = config[
        "transform"
    ]

    if transform == "raw":

        raw_value = transformed_value

    elif transform == "log1p":

        raw_value = math.expm1(
            transformed_value
        )

    else:

        raise ValueError(
            f"Unknown transform: {transform}"
        )

    return {
        "standardized_value":
            float(standardized_value),

        "transformed_value":
            float(transformed_value),

        "raw_value":
            float(raw_value)
    }


# ============================================================
# GLOBAL MODEL INSTANCES
# ============================================================

trait_model = None
trait_targets = None
trait_target_config = None
trait_checkpoint = None

species_model = None
species_checkpoint = None


def load_all_models():

    global trait_model
    global trait_targets
    global trait_target_config
    global trait_checkpoint

    global species_model
    global species_checkpoint

    print(
        "\n================================"
    )

    print(
        "LOADING FIELDTRAIT MODELS"
    )

    print(
        "================================\n"
    )

    print(
        "Device:",
        DEVICE
    )

    print(
        "\nLoading trait model..."
    )

    (
        trait_model,
        trait_targets,
        trait_target_config,
        trait_checkpoint
    ) = load_trait_model()

    print(
        "Trait model loaded."
    )

    print(
        "Targets:",
        trait_targets
    )

    print(
        "\nLoading species model..."
    )

    (
        species_model,
        species_checkpoint
    ) = load_species_model()

    print(
        "Species model loaded."
    )

    print(
        "Classes:",
        species_checkpoint[
            "num_classes"
        ]
    )

    print(
        "Selected species epoch:",
        species_checkpoint[
            "full_epoch"
        ]
    )

    print(
        "\nALL MODELS LOADED SUCCESSFULLY"
    )


# ============================================================
# SELF TEST
# ============================================================

def run_self_test():

    load_all_models()

    print(
        "\n================================"
    )

    print(
        "MODEL SELF TEST"
    )

    print(
        "================================\n"
    )

    # Fake RGB image tensor:
    # batch=1, channels=3, 224x224
    dummy_image = torch.zeros(
        (1, 3, 224, 224),
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.inference_mode():

        trait_output = trait_model(
            dummy_image
        )

        species_output = species_model(
            dummy_image
        )

    print(
        "Trait output shape:",
        tuple(
            trait_output.shape
        )
    )

    print(
        "Species output shape:",
        tuple(
            species_output.shape
        )
    )

    if tuple(
        trait_output.shape
    ) != (1, 6):

        raise RuntimeError(
            "Unexpected trait model output."
        )

    if tuple(
        species_output.shape
    ) != (1, 1000):

        raise RuntimeError(
            "Unexpected species model output."
        )

    print(
        "\nOutput dimensions correct."
    )

    print(
        "\nExample inverse trait outputs:"
    )

    standardized_predictions = (
        trait_output[0]
        .cpu()
        .tolist()
    )

    for target, value in zip(
        trait_targets,
        standardized_predictions
    ):

        config = (
            trait_target_config[
                target
            ]
        )

        inverse = (
            inverse_trait_prediction(
                value,
                config
            )
        )

        print(
            f"\n{target}"
        )

        print(
            "  Name:",
            config[
                "trait_name"
            ]
        )

        print(
            "  Standardized:",
            round(
                inverse[
                    "standardized_value"
                ],
                4
            )
        )

        print(
            "  Raw:",
            round(
                inverse[
                    "raw_value"
                ],
                4
            )
        )

    print(
        "\n================================"
    )

    print(
        "SELF TEST PASSED"
    )

    print(
        "================================"
    )


if __name__ == "__main__":

    run_self_test()
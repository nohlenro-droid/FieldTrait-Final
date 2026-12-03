from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)

from PIL import Image


# ==================================================
# SETTINGS
# ==================================================

BATCH_SIZE = 16

# Keep 0 on Windows / Spyder for maximum stability
NUM_WORKERS = 0


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_DIR = (
    PROJECT_ROOT
    / "csvs"
)

DATASET_DIR = (
    PROJECT_ROOT
    / "Panicoid_Phenomap-1"
    / "UNL_PGCDataset"
)

FEATURE_DIR = (
    PROJECT_ROOT
    / "features"
)

FEATURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


HEIGHT_FILE = (
    CSV_DIR
    / "development_metadata_with_height.csv"
)

FEATURE_FILE = (
    FEATURE_DIR
    / "mobilenet_v3_small_image_features.npz"
)

INDEX_FILE = (
    FEATURE_DIR
    / "mobilenet_v3_small_feature_index.csv"
)

INFO_FILE = (
    FEATURE_DIR
    / "mobilenet_v3_small_feature_info.txt"
)


# ==================================================
# DEVICE
# ==================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print(
    "Device:",
    device
)


# ==================================================
# LOAD METADATA
# ==================================================

metadata_df = pd.read_csv(
    HEIGHT_FILE
)


print(
    "Images in metadata:",
    len(metadata_df)
)


# ==================================================
# REBUILD LOCAL IMAGE PATHS
#
# We do not rely on old paths stored in the CSV.
# ==================================================

local_paths = []


for _, row in metadata_df.iterrows():

    plant_id = row[
        "plant_id"
    ]

    day = int(
        row[
            "day"
        ]
    )


    image_path = (
        DATASET_DIR
        / plant_id
        / "SideView0"
        / f"Day_{day:03d}.png"
    )


    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found:\n"
            f"{image_path}"
        )


    local_paths.append(
        str(
            image_path
        )
    )


metadata_df[
    "local_image_path"
] = local_paths


print(
    "All local image paths verified."
)


# ==================================================
# PRETRAINED CNN
# ==================================================

print(
    "\nLoading pretrained MobileNetV3-Small..."
)


weights = (
    MobileNet_V3_Small_Weights.DEFAULT
)


# Standard preprocessing expected by the
# pretrained ImageNet weights
preprocess = (
    weights.transforms()
)


cnn = mobilenet_v3_small(
    weights=weights
)


# ==================================================
# REMOVE CLASSIFICATION HEAD
#
# MobileNet normally predicts ImageNet classes.
# We only want the visual feature vector.
#
# Output dimension = 576
# ==================================================

cnn.classifier = nn.Identity()


cnn = cnn.to(
    device
)


cnn.eval()


# Freeze all CNN parameters
for parameter in cnn.parameters():

    parameter.requires_grad = False


# ==================================================
# DATASET
# ==================================================

class PlantImageDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        transform
    ):

        self.dataframe = (
            dataframe.reset_index(
                drop=True
            )
        )

        self.transform = transform


    def __len__(
        self
    ):

        return len(
            self.dataframe
        )


    def __getitem__(
        self,
        index
    ):

        row = self.dataframe.iloc[
            index
        ]


        image_path = row[
            "local_image_path"
        ]


        with Image.open(
            image_path
        ) as image:

            image = image.convert(
                "RGB"
            )

            image_tensor = (
                self.transform(
                    image
                )
            )


        return (
            image_tensor,
            index
        )


# ==================================================
# CREATE DATA LOADER
# ==================================================

dataset = PlantImageDataset(
    metadata_df,
    preprocess
)


loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)


# ==================================================
# EXTRACT CNN FEATURES
# ==================================================

print(
    "\nExtracting CNN image features..."
)


all_features = []

all_indices = []


with torch.no_grad():

    for batch_number, (
        images,
        indices
    ) in enumerate(
        loader,
        start=1
    ):

        images = images.to(
            device
        )


        features = cnn(
            images
        )


        features = (
            features
            .cpu()
            .numpy()
            .astype(
                np.float32
            )
        )


        all_features.append(
            features
        )


        all_indices.extend(
            indices.numpy().tolist()
        )


        processed = min(
            batch_number
            * BATCH_SIZE,
            len(dataset)
        )


        print(
            f"Processed "
            f"{processed} / "
            f"{len(dataset)} images"
        )


# ==================================================
# COMBINE FEATURES
# ==================================================

feature_matrix = np.concatenate(
    all_features,
    axis=0
)


all_indices = np.array(
    all_indices
)


# ==================================================
# VERIFY ORDER
# ==================================================

expected_indices = np.arange(
    len(metadata_df)
)


if not np.array_equal(
    all_indices,
    expected_indices
):

    raise RuntimeError(
        "Feature order does not match "
        "metadata order."
    )


# ==================================================
# BASIC VALIDATION
# ==================================================

if np.isnan(
    feature_matrix
).any():

    raise RuntimeError(
        "NaN detected in CNN features."
    )


if np.isinf(
    feature_matrix
).any():

    raise RuntimeError(
        "Infinite value detected in CNN features."
    )


print(
    "\nFeature matrix shape:",
    feature_matrix.shape
)


print(
    "Feature datatype:",
    feature_matrix.dtype
)


# ==================================================
# CREATE FEATURE INDEX
# ==================================================

index_df = metadata_df[
    [
        "plant_id",
        "genotype",
        "split",
        "day",
        "view",
        "local_image_path"
    ]
].copy()


index_df.insert(
    0,
    "feature_index",
    np.arange(
        len(index_df)
    )
)


index_df.to_csv(
    INDEX_FILE,
    index=False
)


# ==================================================
# SAVE BINARY FEATURE MATRIX
# ==================================================

np.savez_compressed(

    FEATURE_FILE,

    features=feature_matrix,

    plant_id=metadata_df[
        "plant_id"
    ].astype(
        str
    ).to_numpy(),

    genotype=metadata_df[
        "genotype"
    ].to_numpy(),

    split=metadata_df[
        "split"
    ].astype(
        str
    ).to_numpy(),

    day=metadata_df[
        "day"
    ].to_numpy()
)


# ==================================================
# SAVE METHOD INFORMATION
# ==================================================

info_text = f"""
CNN FEATURE EXTRACTION
======================

CNN backbone:
MobileNetV3-Small

Pretraining:
ImageNet pretrained weights from torchvision

CNN status:
Frozen

Classification head:
Removed

Output feature dimension:
{feature_matrix.shape[1]}

Images processed:
{feature_matrix.shape[0]}

Feature matrix shape:
{feature_matrix.shape}

Feature datatype:
{feature_matrix.dtype}

Device:
{device}

Purpose:
The pretrained CNN converts every plant RGB image into
a compact visual feature vector.

These features will later serve as input to the
variable-length GRU.

The CNN was not trained or fine-tuned on the plant dataset
during this step.

Train, validation, and test images were encoded using the
same fixed CNN. No labels were used during feature extraction.

The existing plant-wise split remains unchanged.
""".strip()


with open(
    INFO_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        info_text
    )


# ==================================================
# FINAL REPORT
# ==================================================

print(
    "\n================================"
)

print(
    "CNN FEATURE EXTRACTION COMPLETE"
)

print(
    "================================"
)


print(
    "\nImages processed:",
    feature_matrix.shape[0]
)


print(
    "Features per image:",
    feature_matrix.shape[1]
)


print(
    "Feature matrix shape:",
    feature_matrix.shape
)


print(
    "\nSplit counts:"
)


print(
    metadata_df[
        "split"
    ].value_counts()
)


print(
    "\nSaved feature matrix:"
)

print(
    FEATURE_FILE
)


print(
    "\nSaved feature index:"
)

print(
    INDEX_FILE
)


print(
    "\nSaved method information:"
)

print(
    INFO_FILE
)
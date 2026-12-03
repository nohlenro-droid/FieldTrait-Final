from pathlib import Path
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import (
    pad_sequence,
    pack_padded_sequence
)


# ==================================================
# SETTINGS
# ==================================================

RANDOM_SEED = 42

EPOCHS = 10

BATCH_SIZE = 8

LEARNING_RATE = 0.001

HIDDEN_SIZE = 128

GRU_LAYERS = 1

DROPOUT = 0.20

# Each training plant produces this many
# newly sampled temporal sequences per epoch.
TRAIN_SAMPLES_PER_PLANT = 20

# Validation sequences are generated once
# and then remain fixed for every epoch.
VAL_SAMPLES_PER_PLANT = 10

MIN_SEQUENCE_LENGTH = 2

NUM_WORKERS = 0


# ==================================================
# RANDOM SEEDS
# ==================================================

random.seed(
    RANDOM_SEED
)

np.random.seed(
    RANDOM_SEED
)

torch.manual_seed(
    RANDOM_SEED
)


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = (
    PROJECT_ROOT
    / "features"
)

CSV_DIR = (
    PROJECT_ROOT
    / "csvs"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "cnn_gru_variable"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FEATURE_FILE = (
    FEATURE_DIR
    / "mobilenet_v3_small_image_features.npz"
)

INDEX_FILE = (
    FEATURE_DIR
    / "mobilenet_v3_small_feature_index.csv"
)

HEIGHT_FILE = (
    CSV_DIR
    / "development_metadata_with_height.csv"
)

MODEL_FILE = (
    RESULT_DIR
    / "best_variable_cnn_gru.pt"
)

HISTORY_FILE = (
    RESULT_DIR
    / "training_history.csv"
)

INFO_FILE = (
    RESULT_DIR
    / "run_info.txt"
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
# LOAD CNN FEATURES
# ==================================================

feature_data = np.load(
    FEATURE_FILE,
    allow_pickle=True
)

features = feature_data[
    "features"
].astype(
    np.float32
)


feature_index_df = pd.read_csv(
    INDEX_FILE
)


print(
    "Feature matrix:",
    features.shape
)


# ==================================================
# LOAD HEIGHT DATA
# ==================================================

height_df = pd.read_csv(
    HEIGHT_FILE
)


height_small = height_df[
    [
        "plant_id",
        "day",
        "plant_height_px"
    ]
].copy()


# ==================================================
# MERGE FEATURE INDEX + HEIGHT
# ==================================================

data_df = feature_index_df.merge(
    height_small,
    on=[
        "plant_id",
        "day"
    ],
    how="left",
    validate="one_to_one"
)


if len(
    data_df
) != len(
    feature_index_df
):

    raise RuntimeError(
        "Metadata merge changed row count."
    )


# ==================================================
# BASIC INFORMATION
# ==================================================

print(
    "\nImages:",
    len(data_df)
)

print(
    "Plants:",
    data_df[
        "plant_id"
    ].nunique()
)

print(
    "\nSplit counts:"
)

print(
    data_df[
        "split"
    ].value_counts()
)


# ==================================================
# TRAIN-ONLY NORMALIZATION
#
# Feature normalization parameters are calculated
# ONLY from training images.
# ==================================================

train_image_mask = (
    data_df[
        "split"
    ] == "train"
).to_numpy()


train_features = features[
    train_image_mask
]


feature_mean = (
    train_features.mean(
        axis=0
    )
)

feature_std = (
    train_features.std(
        axis=0
    )
)


feature_std[
    feature_std < 1e-6
] = 1.0


features_normalized = (
    (
        features
        - feature_mean
    )
    / feature_std
).astype(
    np.float32
)


# ==================================================
# TARGET HEIGHT NORMALIZATION
#
# Also calculated ONLY from training plants.
# ==================================================

train_valid_heights = data_df.loc[
    (
        data_df[
            "split"
        ] == "train"
    )
    &
    (
        data_df[
            "plant_height_px"
        ].notna()
    ),
    "plant_height_px"
].to_numpy(
    dtype=np.float32
)


target_mean = float(
    train_valid_heights.mean()
)

target_std = float(
    train_valid_heights.std()
)


if target_std < 1e-6:

    raise RuntimeError(
        "Target standard deviation is too small."
    )


print(
    "\nTraining target height mean:",
    round(
        target_mean,
        3
    )
)

print(
    "Training target height std:",
    round(
        target_std,
        3
    )
)


# ==================================================
# DAY NORMALIZATION
# ==================================================

MAX_DAY = float(
    data_df[
        "day"
    ].max()
)


print(
    "Maximum dataset day:",
    int(
        MAX_DAY
    )
)


# ==================================================
# BUILD PLANT RECORDS
# ==================================================

def build_plant_records(
    split_name
):

    split_df = data_df[
        data_df[
            "split"
        ] == split_name
    ].copy()


    plant_records = {}


    for plant_id, plant_df in split_df.groupby(
        "plant_id"
    ):

        plant_df = plant_df.sort_values(
            "day"
        ).reset_index(
            drop=True
        )


        records = []


        for _, row in plant_df.iterrows():

            feature_index = int(
                row[
                    "feature_index"
                ]
            )

            records.append(
                {
                    "plant_id": plant_id,

                    "day": int(
                        row[
                            "day"
                        ]
                    ),

                    "feature": (
                        features_normalized[
                            feature_index
                        ]
                    ),

                    "height": (
                        float(
                            row[
                                "plant_height_px"
                            ]
                        )
                        if pd.notna(
                            row[
                                "plant_height_px"
                            ]
                        )
                        else None
                    )
                }
            )


        plant_records[
            plant_id
        ] = records


    return plant_records


train_records = build_plant_records(
    "train"
)

val_records = build_plant_records(
    "validation"
)


print(
    "\nTraining plants:",
    len(
        train_records
    )
)

print(
    "Validation plants:",
    len(
        val_records
    )
)


# ==================================================
# SAMPLE ONE VARIABLE-LENGTH SEQUENCE
# ==================================================

def sample_sequence(
    plant_id,
    records,
    rng
):

    # ----------------------------------------------
    # Find valid possible final observation days.
    #
    # Requirements:
    # - at least 2 images available up to that day
    # - at least one future day with valid height
    # ----------------------------------------------

    possible_end_indices = []


    for end_index in range(
        MIN_SEQUENCE_LENGTH - 1,
        len(records)
    ):

        end_day = records[
            end_index
        ][
            "day"
        ]


        future_valid_targets = [
            record
            for record in records
            if (
                record[
                    "day"
                ] > end_day
                and
                record[
                    "height"
                ] is not None
            )
        ]


        if len(
            future_valid_targets
        ) > 0:

            possible_end_indices.append(
                end_index
            )


    if not possible_end_indices:

        raise RuntimeError(
            f"No valid sequence possible for "
            f"{plant_id}"
        )


    # ----------------------------------------------
    # Randomly choose last observation
    # ----------------------------------------------

    end_index = rng.choice(
        possible_end_indices
    )


    end_day = records[
        end_index
    ][
        "day"
    ]


    available_input_indices = list(
        range(
            0,
            end_index + 1
        )
    )


    # ----------------------------------------------
    # Random variable sequence length
    # ----------------------------------------------

    sequence_length = rng.randint(
        MIN_SEQUENCE_LENGTH,
        len(
            available_input_indices
        )
    )


    # ----------------------------------------------
    # Always include last observation.
    #
    # Remaining observations are randomly chosen
    # from earlier days.
    # ----------------------------------------------

    earlier_indices = (
        available_input_indices[
            :-1
        ]
    )


    selected_earlier = rng.sample(
        earlier_indices,
        sequence_length - 1
    )


    selected_indices = sorted(
        selected_earlier
        + [
            end_index
        ]
    )


    selected_records = [
        records[
            index
        ]
        for index in selected_indices
    ]


    # ----------------------------------------------
    # Input visual features
    # ----------------------------------------------

    visual_features = np.stack(
        [
            record[
                "feature"
            ]
            for record in selected_records
        ]
    ).astype(
        np.float32
    )


    input_days = np.array(
        [
            record[
                "day"
            ]
            for record in selected_records
        ],
        dtype=np.float32
    )


    # ----------------------------------------------
    # Time information
    #
    # Absolute day:
    # tells model where in experiment we are.
    #
    # Gap:
    # tells model how long since previous image.
    # ----------------------------------------------

    normalized_days = (
        input_days
        / MAX_DAY
    )


    gaps = np.zeros_like(
        input_days
    )


    if len(
        input_days
    ) > 1:

        gaps[
            1:
        ] = (
            input_days[
                1:
            ]
            -
            input_days[
                :-1
            ]
        )


    normalized_gaps = (
        gaps
        / MAX_DAY
    )


    # ----------------------------------------------
    # Final GRU input
    #
    # 576 visual features
    # + absolute day
    # + time gap
    #
    # = 578 features per observation
    # ----------------------------------------------

    temporal_input = np.concatenate(
        [
            visual_features,

            normalized_days[
                :,
                None
            ],

            normalized_gaps[
                :,
                None
            ]
        ],
        axis=1
    ).astype(
        np.float32
    )


    # ----------------------------------------------
    # ALL valid future targets
    # ----------------------------------------------

    future_targets = [
        record
        for record in records
        if (
            record[
                "day"
            ] > end_day
            and
            record[
                "height"
            ] is not None
        )
    ]


    target_days = np.array(
        [
            record[
                "day"
            ]
            for record in future_targets
        ],
        dtype=np.float32
    )


    target_heights_px = np.array(
        [
            record[
                "height"
            ]
            for record in future_targets
        ],
        dtype=np.float32
    )


    normalized_target_days = (
        target_days
        / MAX_DAY
    )


    forecast_horizons = (
        target_days
        - float(
            end_day
        )
    )


    normalized_horizons = (
        forecast_horizons
        / MAX_DAY
    )


    normalized_target_heights = (
        (
            target_heights_px
            - target_mean
        )
        / target_std
    ).astype(
        np.float32
    )


    return {
        "plant_id": plant_id,

        "input": torch.tensor(
            temporal_input,
            dtype=torch.float32
        ),

        "input_days": input_days.astype(
            int
        ),

        "target_day": torch.tensor(
            normalized_target_days,
            dtype=torch.float32
        ),

        "horizon": torch.tensor(
            normalized_horizons,
            dtype=torch.float32
        ),

        "target": torch.tensor(
            normalized_target_heights,
            dtype=torch.float32
        ),

        "target_days_raw": target_days.astype(
            int
        )
    }


# ==================================================
# DYNAMIC TRAINING DATASET
# ==================================================

class DynamicSequenceDataset(
    Dataset
):

    def __init__(
        self,
        plant_records,
        samples_per_plant,
        seed
    ):

        self.plant_records = (
            plant_records
        )

        self.plant_ids = sorted(
            list(
                plant_records.keys()
            )
        )

        self.samples_per_plant = (
            samples_per_plant
        )

        self.rng = random.Random(
            seed
        )


    def __len__(
        self
    ):

        return (
            len(
                self.plant_ids
            )
            *
            self.samples_per_plant
        )


    def __getitem__(
        self,
        index
    ):

        plant_index = (
            index
            %
            len(
                self.plant_ids
            )
        )


        plant_id = self.plant_ids[
            plant_index
        ]


        return sample_sequence(
            plant_id,
            self.plant_records[
                plant_id
            ],
            self.rng
        )


# ==================================================
# FIXED VALIDATION DATASET
# ==================================================

class FixedSequenceDataset(
    Dataset
):

    def __init__(
        self,
        plant_records,
        samples_per_plant,
        seed
    ):

        self.samples = []


        rng = random.Random(
            seed
        )


        plant_ids = sorted(
            list(
                plant_records.keys()
            )
        )


        for plant_id in plant_ids:

            for _ in range(
                samples_per_plant
            ):

                sample = sample_sequence(
                    plant_id,
                    plant_records[
                        plant_id
                    ],
                    rng
                )


                self.samples.append(
                    sample
                )


    def __len__(
        self
    ):

        return len(
            self.samples
        )


    def __getitem__(
        self,
        index
    ):

        return self.samples[
            index
        ]


# ==================================================
# COLLATE VARIABLE-LENGTH BATCH
# ==================================================

def collate_sequences(
    batch
):

    input_sequences = [
        sample[
            "input"
        ]
        for sample in batch
    ]


    input_lengths = torch.tensor(
        [
            sequence.shape[
                0
            ]
            for sequence in input_sequences
        ],
        dtype=torch.long
    )


    padded_inputs = pad_sequence(
        input_sequences,
        batch_first=True
    )


    # ----------------------------------------------
    # Variable number of future targets
    # ----------------------------------------------

    target_lengths = torch.tensor(
        [
            len(
                sample[
                    "target"
                ]
            )
            for sample in batch
        ],
        dtype=torch.long
    )


    max_targets = int(
        target_lengths.max()
    )


    batch_size = len(
        batch
    )


    padded_target_days = torch.zeros(
        batch_size,
        max_targets,
        dtype=torch.float32
    )


    padded_horizons = torch.zeros(
        batch_size,
        max_targets,
        dtype=torch.float32
    )


    padded_targets = torch.zeros(
        batch_size,
        max_targets,
        dtype=torch.float32
    )


    target_mask = torch.zeros(
        batch_size,
        max_targets,
        dtype=torch.bool
    )


    for i, sample in enumerate(
        batch
    ):

        n_targets = len(
            sample[
                "target"
            ]
        )


        padded_target_days[
            i,
            :n_targets
        ] = sample[
            "target_day"
        ]


        padded_horizons[
            i,
            :n_targets
        ] = sample[
            "horizon"
        ]


        padded_targets[
            i,
            :n_targets
        ] = sample[
            "target"
        ]


        target_mask[
            i,
            :n_targets
        ] = True


    return {
        "inputs": padded_inputs,

        "input_lengths": input_lengths,

        "target_days": padded_target_days,

        "horizons": padded_horizons,

        "targets": padded_targets,

        "target_mask": target_mask,

        "plant_ids": [
            sample[
                "plant_id"
            ]
            for sample in batch
        ],

        "input_days_raw": [
            sample[
                "input_days"
            ]
            for sample in batch
        ],

        "target_days_raw": [
            sample[
                "target_days_raw"
            ]
            for sample in batch
        ]
    }


# ==================================================
# CREATE DATASETS
# ==================================================

train_dataset = DynamicSequenceDataset(
    train_records,
    TRAIN_SAMPLES_PER_PLANT,
    RANDOM_SEED
)


validation_dataset = FixedSequenceDataset(
    val_records,
    VAL_SAMPLES_PER_PLANT,
    RANDOM_SEED + 1000
)


print(
    "\nTraining sequences per epoch:",
    len(
        train_dataset
    )
)

print(
    "Fixed validation sequences:",
    len(
        validation_dataset
    )
)


# ==================================================
# EXAMPLE SAMPLE
# ==================================================

example = validation_dataset[
    0
]


print(
    "\nExample validation sequence:"
)

print(
    "Plant:",
    example[
        "plant_id"
    ]
)

print(
    "Input days:",
    example[
        "input_days"
    ].tolist()
)

print(
    "Future target days:",
    example[
        "target_days_raw"
    ].tolist()
)

print(
    "Input shape:",
    tuple(
        example[
            "input"
        ].shape
    )
)


# ==================================================
# DATA LOADERS
# ==================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    collate_fn=collate_sequences
)


validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    collate_fn=collate_sequences
)


# ==================================================
# MODEL
# ==================================================

class VariableCNNGRU(
    nn.Module
):

    def __init__(
        self,
        input_size,
        hidden_size,
        gru_layers,
        dropout
    ):

        super().__init__()


        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=gru_layers,
            batch_first=True
        )


        # Decoder receives:
        #
        # GRU context
        # + normalized target day
        # + normalized forecast horizon

        self.decoder = nn.Sequential(

            nn.Linear(
                hidden_size + 2,
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                128,
                64
            ),

            nn.ReLU(),

            nn.Linear(
                64,
                1
            )
        )


    def forward(
        self,
        inputs,
        input_lengths,
        target_days,
        horizons
    ):

        # ------------------------------------------
        # Pack padded variable-length sequences
        # ------------------------------------------

        packed = pack_padded_sequence(
            inputs,
            input_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )


        _, hidden = self.gru(
            packed
        )


        # Last GRU layer hidden state
        context = hidden[
            -1
        ]


        # ------------------------------------------
        # Repeat sequence context for every
        # requested future target
        # ------------------------------------------

        num_targets = target_days.shape[
            1
        ]


        context_repeated = (
            context
            .unsqueeze(
                1
            )
            .expand(
                -1,
                num_targets,
                -1
            )
        )


        target_information = torch.stack(
            [
                target_days,
                horizons
            ],
            dim=2
        )


        decoder_input = torch.cat(
            [
                context_repeated,
                target_information
            ],
            dim=2
        )


        predictions = self.decoder(
            decoder_input
        ).squeeze(
            -1
        )


        return predictions


# ==================================================
# CREATE MODEL
# ==================================================

INPUT_SIZE = (
    features.shape[
        1
    ]
    + 2
)


model = VariableCNNGRU(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    gru_layers=GRU_LAYERS,
    dropout=DROPOUT
).to(
    device
)


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


print(
    "\nGRU input size:",
    INPUT_SIZE
)

print(
    "GRU hidden size:",
    HIDDEN_SIZE
)


# ==================================================
# MASKED SEQUENCE-AVERAGED LOSS
# ==================================================

def sequence_averaged_loss(
    predictions,
    targets,
    mask
):

    # Smooth L1 is less sensitive to occasional
    # large target errors than plain MSE.

    element_loss = F.smooth_l1_loss(
        predictions,
        targets,
        reduction="none"
    )


    mask_float = mask.float()


    loss_per_sequence = (
        (
            element_loss
            *
            mask_float
        ).sum(
            dim=1
        )
        /
        mask_float.sum(
            dim=1
        ).clamp(
            min=1.0
        )
    )


    return loss_per_sequence.mean()


# ==================================================
# MAE IN ORIGINAL PIXEL UNITS
# ==================================================

def sequence_mae_pixels(
    predictions,
    targets,
    mask
):

    predictions_px = (
        predictions
        * target_std
        + target_mean
    )


    targets_px = (
        targets
        * target_std
        + target_mean
    )


    absolute_error = torch.abs(
        predictions_px
        - targets_px
    )


    mask_float = mask.float()


    mae_per_sequence = (
        (
            absolute_error
            *
            mask_float
        ).sum(
            dim=1
        )
        /
        mask_float.sum(
            dim=1
        ).clamp(
            min=1.0
        )
    )


    return mae_per_sequence.mean()


# ==================================================
# ONE EPOCH
# ==================================================

def run_epoch(
    loader,
    training
):

    if training:

        model.train()

    else:

        model.eval()


    total_loss = 0.0

    total_mae = 0.0

    total_batches = 0


    for batch in loader:

        inputs = batch[
            "inputs"
        ].to(
            device
        )


        input_lengths = batch[
            "input_lengths"
        ]


        target_days = batch[
            "target_days"
        ].to(
            device
        )


        horizons = batch[
            "horizons"
        ].to(
            device
        )


        targets = batch[
            "targets"
        ].to(
            device
        )


        mask = batch[
            "target_mask"
        ].to(
            device
        )


        if training:

            optimizer.zero_grad()


        with torch.set_grad_enabled(
            training
        ):

            predictions = model(
                inputs,
                input_lengths,
                target_days,
                horizons
            )


            loss = sequence_averaged_loss(
                predictions,
                targets,
                mask
            )


            mae = sequence_mae_pixels(
                predictions,
                targets,
                mask
            )


            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()


        total_loss += float(
            loss.item()
        )

        total_mae += float(
            mae.item()
        )

        total_batches += 1


    return (
        total_loss
        / total_batches,
        total_mae
        / total_batches
    )


# ==================================================
# TRAINING
# ==================================================

history = []

best_validation_mae = float(
    "inf"
)


print(
    "\n================================"
)

print(
    "STARTING 10-EPOCH SANITY RUN"
)

print(
    "================================\n"
)


for epoch in range(
    1,
    EPOCHS + 1
):

    train_loss, train_mae = run_epoch(
        train_loader,
        training=True
    )


    with torch.no_grad():

        val_loss, val_mae = run_epoch(
            validation_loader,
            training=False
        )


    history.append(
        {
            "epoch": epoch,

            "train_loss": train_loss,

            "train_sequence_MAE_px": train_mae,

            "validation_loss": val_loss,

            "validation_sequence_MAE_px": val_mae
        }
    )


    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train MAE: {train_mae:.2f} px | "
        f"Val MAE: {val_mae:.2f} px"
    )


    # ----------------------------------------------
    # SAVE BEST MODEL
    # ----------------------------------------------

    if val_mae < best_validation_mae:

        best_validation_mae = (
            val_mae
        )


        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "feature_mean":
                    feature_mean,

                "feature_std":
                    feature_std,

                "target_mean":
                    target_mean,

                "target_std":
                    target_std,

                "max_day":
                    MAX_DAY,

                "hidden_size":
                    HIDDEN_SIZE,

                "input_size":
                    INPUT_SIZE
            },
            MODEL_FILE
        )


# ==================================================
# SAVE HISTORY
# ==================================================

history_df = pd.DataFrame(
    history
)


history_df.to_csv(
    HISTORY_FILE,
    index=False
)


# ==================================================
# SAVE RUN INFORMATION
# ==================================================

best_epoch = int(
    history_df.loc[
        history_df[
            "validation_sequence_MAE_px"
        ].idxmin(),
        "epoch"
    ]
)


info_text = f"""
VARIABLE-LENGTH CNN-GRU SANITY RUN
==================================

CNN:
Frozen pretrained MobileNetV3-Small

CNN feature size:
{features.shape[1]}

GRU input size:
{INPUT_SIZE}

GRU hidden size:
{HIDDEN_SIZE}

Minimum input sequence length:
{MIN_SEQUENCE_LENGTH}

Maximum input sequence length:
All observations available before the selected final observation

Training plants:
{len(train_records)}

Validation plants:
{len(val_records)}

Training sequences sampled per epoch:
{len(train_dataset)}

Fixed validation sequences:
{len(validation_dataset)}

Epochs:
{EPOCHS}

Learning rate:
{LEARNING_RATE}

Batch size:
{BATCH_SIZE}

Target:
Future plant height in pixels

Input timing:
Absolute observation day + gap since previous observation

Target timing:
Absolute future target day + forecast horizon

Loss:
Smooth L1, averaged across targets within each sequence,
then averaged across sequences.

Best validation sequence MAE:
{best_validation_mae:.3f} px

Best epoch:
{best_epoch}

IMPORTANT:
The test split was not used during this run.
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
# FINAL OUTPUT
# ==================================================

print(
    "\n================================"
)

print(
    "SANITY RUN COMPLETE"
)

print(
    "================================"
)


print(
    "\nBest validation sequence MAE:",
    round(
        best_validation_mae,
        3
    ),
    "px"
)

print(
    "Best epoch:",
    best_epoch
)


print(
    "\nSaved model:"
)

print(
    MODEL_FILE
)


print(
    "\nSaved training history:"
)

print(
    HISTORY_FILE
)


print(
    "\nSaved run information:"
)

print(
    INFO_FILE
)


print(
    "\nTEST SPLIT WAS NOT USED."
)
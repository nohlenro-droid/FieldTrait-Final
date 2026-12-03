from pathlib import Path
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


# ==================================================
# SETTINGS
# ==================================================

RANDOM_SEED = 42

VALIDATION_SEED = RANDOM_SEED + 1000

VAL_SAMPLES_PER_PLANT = 10

MIN_SEQUENCE_LENGTH = 2

DROPOUT = 0.20

GRU_LAYERS = 1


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

ANALYSIS_DIR = (
    RESULT_DIR
    / "validation_analysis"
)

ANALYSIS_DIR.mkdir(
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
# LOAD SAVED MODEL INFORMATION
# ==================================================

checkpoint = torch.load(
    MODEL_FILE,
    map_location=device,
    weights_only=False
)


feature_mean = checkpoint[
    "feature_mean"
]

feature_std = checkpoint[
    "feature_std"
]

target_mean = float(
    checkpoint[
        "target_mean"
    ]
)

target_std = float(
    checkpoint[
        "target_std"
    ]
)

MAX_DAY = float(
    checkpoint[
        "max_day"
    ]
)

HIDDEN_SIZE = int(
    checkpoint[
        "hidden_size"
    ]
)

INPUT_SIZE = int(
    checkpoint[
        "input_size"
    ]
)


print(
    "Loaded best model."
)

print(
    "GRU input size:",
    INPUT_SIZE
)

print(
    "GRU hidden size:",
    HIDDEN_SIZE
)


# ==================================================
# LOAD FEATURES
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


# ==================================================
# NORMALIZE FEATURES WITH TRAINING PARAMETERS
# ==================================================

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
# BUILD VALIDATION PLANT RECORDS
# ==================================================

validation_df = data_df[
    data_df[
        "split"
    ] == "validation"
].copy()


plant_records = {}


for plant_id, plant_df in validation_df.groupby(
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


print(
    "\nValidation plants:",
    len(
        plant_records
    )
)


# ==================================================
# RECREATE EXACT FIXED VALIDATION SAMPLER
#
# Same logic and seed as Step 10.
# ==================================================

def sample_sequence(
    plant_id,
    records,
    rng
):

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
            f"No valid sequence for {plant_id}"
        )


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


    sequence_length = rng.randint(
        MIN_SEQUENCE_LENGTH,
        len(
            available_input_indices
        )
    )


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
    # Visual features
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
    # Absolute day
    # ----------------------------------------------

    normalized_days = (
        input_days
        / MAX_DAY
    )


    # ----------------------------------------------
    # Time gaps
    # ----------------------------------------------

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
    # Future targets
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


    target_heights = np.array(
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


    horizons = (
        target_days
        - float(
            end_day
        )
    )


    normalized_horizons = (
        horizons
        / MAX_DAY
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

        "sequence_length": len(
            input_days
        ),

        "last_observed_day": int(
            end_day
        ),

        "target_days": target_days.astype(
            int
        ),

        "target_days_normalized": torch.tensor(
            normalized_target_days,
            dtype=torch.float32
        ),

        "horizons": horizons.astype(
            int
        ),

        "horizons_normalized": torch.tensor(
            normalized_horizons,
            dtype=torch.float32
        ),

        "target_heights_px": target_heights
    }


# ==================================================
# RECREATE THE SAME 80 VALIDATION SEQUENCES
# ==================================================

rng = random.Random(
    VALIDATION_SEED
)


validation_samples = []


for plant_id in sorted(
    plant_records.keys()
):

    for _ in range(
        VAL_SAMPLES_PER_PLANT
    ):

        validation_samples.append(
            sample_sequence(
                plant_id,
                plant_records[
                    plant_id
                ],
                rng
            )
        )


print(
    "Validation sequences:",
    len(
        validation_samples
    )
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

        packed = pack_padded_sequence(
            inputs,
            input_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )


        _, hidden = self.gru(
            packed
        )


        context = hidden[
            -1
        ]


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


model = VariableCNNGRU(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    gru_layers=GRU_LAYERS,
    dropout=DROPOUT
).to(
    device
)


model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)


model.eval()


# ==================================================
# INFERENCE
# ==================================================

prediction_rows = []

sequence_rows = []


with torch.no_grad():

    for sequence_index, sample in enumerate(
        validation_samples,
        start=1
    ):

        inputs = (
            sample[
                "input"
            ]
            .unsqueeze(
                0
            )
            .to(
                device
            )
        )


        input_lengths = torch.tensor(
            [
                sample[
                    "sequence_length"
                ]
            ],
            dtype=torch.long
        )


        target_days = (
            sample[
                "target_days_normalized"
            ]
            .unsqueeze(
                0
            )
            .to(
                device
            )
        )


        horizons = (
            sample[
                "horizons_normalized"
            ]
            .unsqueeze(
                0
            )
            .to(
                device
            )
        )


        predictions_normalized = model(
            inputs,
            input_lengths,
            target_days,
            horizons
        )


        predictions_px = (
            predictions_normalized
            .squeeze(
                0
            )
            .cpu()
            .numpy()
            * target_std
            + target_mean
        )


        actual_px = sample[
            "target_heights_px"
        ]


        absolute_errors = np.abs(
            predictions_px
            - actual_px
        )


        sequence_mae = float(
            absolute_errors.mean()
        )


        sequence_rows.append(
            {
                "sequence_index":
                    sequence_index,

                "plant_id":
                    sample[
                        "plant_id"
                    ],

                "sequence_length":
                    sample[
                        "sequence_length"
                    ],

                "input_days":
                    ",".join(
                        map(
                            str,
                            sample[
                                "input_days"
                            ]
                        )
                    ),

                "last_observed_day":
                    sample[
                        "last_observed_day"
                    ],

                "number_of_targets":
                    len(
                        actual_px
                    ),

                "sequence_MAE_px":
                    sequence_mae
            }
        )


        for (
            target_day,
            horizon,
            actual,
            predicted,
            abs_error
        ) in zip(

            sample[
                "target_days"
            ],

            sample[
                "horizons"
            ],

            actual_px,

            predictions_px,

            absolute_errors
        ):

            prediction_rows.append(
                {
                    "sequence_index":
                        sequence_index,

                    "plant_id":
                        sample[
                            "plant_id"
                        ],

                    "sequence_length":
                        sample[
                            "sequence_length"
                        ],

                    "input_days":
                        ",".join(
                            map(
                                str,
                                sample[
                                    "input_days"
                                ]
                            )
                        ),

                    "last_observed_day":
                        sample[
                            "last_observed_day"
                        ],

                    "target_day":
                        int(
                            target_day
                        ),

                    "forecast_horizon_days":
                        int(
                            horizon
                        ),

                    "actual_height_px":
                        float(
                            actual
                        ),

                    "predicted_height_px":
                        float(
                            predicted
                        ),

                    "absolute_error_px":
                        float(
                            abs_error
                        )
                }
            )


# ==================================================
# DATAFRAMES
# ==================================================

prediction_df = pd.DataFrame(
    prediction_rows
)

sequence_df = pd.DataFrame(
    sequence_rows
)


# ==================================================
# GROUP DEFINITIONS
# ==================================================

def horizon_group(
    horizon
):

    if horizon <= 3:

        return "+1 to +3 days"

    elif horizon <= 7:

        return "+4 to +7 days"

    else:

        return "+8 days or more"


def sequence_length_group(
    length
):

    if length <= 3:

        return "2-3 images"

    elif length <= 6:

        return "4-6 images"

    else:

        return "7+ images"


prediction_df[
    "horizon_group"
] = prediction_df[
    "forecast_horizon_days"
].apply(
    horizon_group
)


prediction_df[
    "input_length_group"
] = prediction_df[
    "sequence_length"
].apply(
    sequence_length_group
)


sequence_df[
    "input_length_group"
] = sequence_df[
    "sequence_length"
].apply(
    sequence_length_group
)


# ==================================================
# VERIFY OVERALL MAE
#
# This should approximately reproduce the best
# validation sequence MAE from Step 10.
# ==================================================

overall_sequence_mae = float(
    sequence_df[
        "sequence_MAE_px"
    ].mean()
)


print(
    "\n================================"
)

print(
    "VALIDATION RECONSTRUCTION CHECK"
)

print(
    "================================"
)


print(
    "\nReconstructed sequence MAE:",
    round(
        overall_sequence_mae,
        3
    ),
    "px"
)

print(
    "Expected from training run:"
)

print(
    "approximately 121.552 px"
)


# ==================================================
# ANALYSIS 1:
# MAE BY FORECAST HORIZON
#
# First calculate one MAE per sequence per horizon group.
# Then average across sequences so sequences remain balanced.
# ==================================================

sequence_horizon_df = (
    prediction_df
    .groupby(
        [
            "sequence_index",
            "horizon_group"
        ],
        as_index=False
    )
    .agg(
        sequence_horizon_MAE_px=(
            "absolute_error_px",
            "mean"
        ),

        predictions_in_group=(
            "absolute_error_px",
            "size"
        )
    )
)


horizon_summary = (
    sequence_horizon_df
    .groupby(
        "horizon_group",
        as_index=False
    )
    .agg(
        sequences=(
            "sequence_index",
            "nunique"
        ),

        MAE_px=(
            "sequence_horizon_MAE_px",
            "mean"
        ),

        median_sequence_MAE_px=(
            "sequence_horizon_MAE_px",
            "median"
        )
    )
)


horizon_order = [
    "+1 to +3 days",
    "+4 to +7 days",
    "+8 days or more"
]


horizon_summary[
    "horizon_group"
] = pd.Categorical(
    horizon_summary[
        "horizon_group"
    ],
    categories=horizon_order,
    ordered=True
)


horizon_summary = (
    horizon_summary
    .sort_values(
        "horizon_group"
    )
    .reset_index(
        drop=True
    )
)


# ==================================================
# EXACT HORIZON ANALYSIS
# ==================================================

exact_horizon_summary = (
    prediction_df
    .groupby(
        "forecast_horizon_days",
        as_index=False
    )
    .agg(
        predictions=(
            "absolute_error_px",
            "size"
        ),

        MAE_px=(
            "absolute_error_px",
            "mean"
        )
    )
)


# ==================================================
# ANALYSIS 2:
# MAE BY INPUT SEQUENCE LENGTH
#
# Sequence MAE already gives every sampled sequence
# equal importance.
# ==================================================

input_length_summary = (
    sequence_df
    .groupby(
        "input_length_group",
        as_index=False
    )
    .agg(
        sequences=(
            "sequence_index",
            "size"
        ),

        MAE_px=(
            "sequence_MAE_px",
            "mean"
        ),

        median_MAE_px=(
            "sequence_MAE_px",
            "median"
        )
    )
)


input_order = [
    "2-3 images",
    "4-6 images",
    "7+ images"
]


input_length_summary[
    "input_length_group"
] = pd.Categorical(
    input_length_summary[
        "input_length_group"
    ],
    categories=input_order,
    ordered=True
)


input_length_summary = (
    input_length_summary
    .sort_values(
        "input_length_group"
    )
    .reset_index(
        drop=True
    )
)


# ==================================================
# EXACT INPUT-LENGTH ANALYSIS
# ==================================================

exact_length_summary = (
    sequence_df
    .groupby(
        "sequence_length",
        as_index=False
    )
    .agg(
        sequences=(
            "sequence_index",
            "size"
        ),

        MAE_px=(
            "sequence_MAE_px",
            "mean"
        )
    )
)


# ==================================================
# SAVE FILES
# ==================================================

prediction_df.to_csv(
    ANALYSIS_DIR
    / "validation_predictions_detailed.csv",
    index=False
)


sequence_df.to_csv(
    ANALYSIS_DIR
    / "validation_sequence_summary.csv",
    index=False
)


horizon_summary.to_csv(
    ANALYSIS_DIR
    / "validation_MAE_by_horizon_group.csv",
    index=False
)


exact_horizon_summary.to_csv(
    ANALYSIS_DIR
    / "validation_MAE_by_exact_horizon.csv",
    index=False
)


input_length_summary.to_csv(
    ANALYSIS_DIR
    / "validation_MAE_by_input_length_group.csv",
    index=False
)


exact_length_summary.to_csv(
    ANALYSIS_DIR
    / "validation_MAE_by_exact_input_length.csv",
    index=False
)


# ==================================================
# CONSOLE RESULTS
# ==================================================

print(
    "\n================================"
)

print(
    "MAE BY FORECAST HORIZON"
)

print(
    "================================\n"
)


print(
    horizon_summary.to_string(
        index=False
    )
)


print(
    "\n================================"
)

print(
    "MAE BY INPUT SEQUENCE LENGTH"
)

print(
    "================================\n"
)


print(
    input_length_summary.to_string(
        index=False
    )
)


print(
    "\n================================"
)

print(
    "VALIDATION ANALYSIS COMPLETE"
)

print(
    "================================"
)


print(
    "\nSaved to:"
)

print(
    ANALYSIS_DIR
)


print(
    "\nTEST SPLIT WAS NOT USED."
)
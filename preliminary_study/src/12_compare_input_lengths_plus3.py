from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


# ==================================================
# SETTINGS
# ==================================================

MIN_COMPARE_LENGTH = 2
MAX_COMPARE_LENGTH = 10

FORECAST_HORIZON = 3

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
    / "controlled_plus3_analysis"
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
# LOAD CHECKPOINT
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
    "Loaded best CNN-GRU model."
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


# ==================================================
# NORMALIZE WITH TRAINING PARAMETERS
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
# MERGE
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
# VALIDATION DATA ONLY
# ==================================================

validation_df = data_df[
    data_df[
        "split"
    ] == "validation"
].copy()


print(
    "\nValidation plants:",
    validation_df[
        "plant_id"
    ].nunique()
)


# ==================================================
# BUILD PLANT RECORDS
# ==================================================

plant_records = {}


for plant_id, plant_df in validation_df.groupby(
    "plant_id"
):

    plant_df = (
        plant_df
        .sort_values(
            "day"
        )
        .reset_index(
            drop=True
        )
    )


    day_records = {}


    for _, row in plant_df.iterrows():

        day = int(
            row[
                "day"
            ]
        )

        feature_index = int(
            row[
                "feature_index"
            ]
        )


        day_records[
            day
        ] = {
            "feature":
                features_normalized[
                    feature_index
                ],

            "height":
                (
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


    plant_records[
        plant_id
    ] = day_records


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
# FIND MATCHED VALIDATION CASES
#
# IMPORTANT:
# Every case must support ALL sequence lengths 2-10.
#
# Therefore:
# - last observed day >= 10
# - target = exactly +3 days
# - target height must exist
# ==================================================

matched_cases = []


for plant_id, records in plant_records.items():

    available_days = sorted(
        records.keys()
    )


    for end_day in available_days:

        target_day = (
            end_day
            + FORECAST_HORIZON
        )


        # Need enough history for 10 consecutive images
        if end_day < MAX_COMPARE_LENGTH:

            continue


        # Target must exist
        if target_day not in records:

            continue


        # Target height must be valid
        target_height = records[
            target_day
        ][
            "height"
        ]


        if target_height is None:

            continue


        # Check that all days needed for the
        # longest sequence exist
        required_days = list(
            range(
                end_day
                - MAX_COMPARE_LENGTH
                + 1,
                end_day
                + 1
            )
        )


        if not all(
            day in records
            for day in required_days
        ):

            continue


        matched_cases.append(
            {
                "plant_id":
                    plant_id,

                "end_day":
                    end_day,

                "target_day":
                    target_day,

                "target_height_px":
                    float(
                        target_height
                    )
            }
        )


print(
    "\nMatched +3-day validation cases:",
    len(
        matched_cases
    )
)


if len(
    matched_cases
) == 0:

    raise RuntimeError(
        "No matched validation cases found."
    )


# ==================================================
# HELPER:
# BUILD ONE CONSECUTIVE INPUT SEQUENCE
# ==================================================

def build_input_sequence(
    plant_id,
    end_day,
    sequence_length
):

    records = plant_records[
        plant_id
    ]


    input_days = list(
        range(
            end_day
            - sequence_length
            + 1,
            end_day
            + 1
        )
    )


    visual_features = np.stack(
        [
            records[
                day
            ][
                "feature"
            ]
            for day in input_days
        ]
    ).astype(
        np.float32
    )


    input_days_array = np.array(
        input_days,
        dtype=np.float32
    )


    normalized_days = (
        input_days_array
        / MAX_DAY
    )


    gaps = np.zeros_like(
        input_days_array
    )


    if sequence_length > 1:

        gaps[
            1:
        ] = (
            input_days_array[
                1:
            ]
            -
            input_days_array[
                :-1
            ]
        )


    normalized_gaps = (
        gaps
        / MAX_DAY
    )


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


    return (
        torch.tensor(
            temporal_input,
            dtype=torch.float32
        ),
        input_days
    )


# ==================================================
# RUN MATCHED INFERENCE
# ==================================================

rows = []


with torch.no_grad():

    for case_index, case in enumerate(
        matched_cases,
        start=1
    ):

        plant_id = case[
            "plant_id"
        ]

        end_day = case[
            "end_day"
        ]

        target_day = case[
            "target_day"
        ]

        actual_height = case[
            "target_height_px"
        ]


        normalized_target_day = (
            float(
                target_day
            )
            / MAX_DAY
        )


        normalized_horizon = (
            float(
                FORECAST_HORIZON
            )
            / MAX_DAY
        )


        for sequence_length in range(
            MIN_COMPARE_LENGTH,
            MAX_COMPARE_LENGTH + 1
        ):

            input_tensor, input_days = (
                build_input_sequence(
                    plant_id,
                    end_day,
                    sequence_length
                )
            )


            inputs = (
                input_tensor
                .unsqueeze(
                    0
                )
                .to(
                    device
                )
            )


            input_lengths = torch.tensor(
                [
                    sequence_length
                ],
                dtype=torch.long
            )


            target_days_tensor = torch.tensor(
                [
                    [
                        normalized_target_day
                    ]
                ],
                dtype=torch.float32,
                device=device
            )


            horizons_tensor = torch.tensor(
                [
                    [
                        normalized_horizon
                    ]
                ],
                dtype=torch.float32,
                device=device
            )


            prediction_normalized = model(
                inputs,
                input_lengths,
                target_days_tensor,
                horizons_tensor
            )


            predicted_height = float(
                (
                    prediction_normalized[
                        0,
                        0
                    ].item()
                    * target_std
                )
                + target_mean
            )


            absolute_error = abs(
                predicted_height
                - actual_height
            )


            rows.append(
                {
                    "case_index":
                        case_index,

                    "plant_id":
                        plant_id,

                    "sequence_length":
                        sequence_length,

                    "input_days":
                        ",".join(
                            map(
                                str,
                                input_days
                            )
                        ),

                    "last_observed_day":
                        end_day,

                    "target_day":
                        target_day,

                    "forecast_horizon_days":
                        FORECAST_HORIZON,

                    "actual_height_px":
                        actual_height,

                    "predicted_height_px":
                        predicted_height,

                    "absolute_error_px":
                        absolute_error
                }
            )


# ==================================================
# RESULTS DATAFRAME
# ==================================================

results_df = pd.DataFrame(
    rows
)


# ==================================================
# SUMMARY BY INPUT LENGTH
#
# Because every length uses the exact same cases,
# this is a paired / matched comparison.
# ==================================================

summary_df = (
    results_df
    .groupby(
        "sequence_length",
        as_index=False
    )
    .agg(
        matched_cases=(
            "case_index",
            "nunique"
        ),

        MAE_px=(
            "absolute_error_px",
            "mean"
        ),

        median_absolute_error_px=(
            "absolute_error_px",
            "median"
        ),

        RMSE_px=(
            "absolute_error_px",
            lambda x:
                np.sqrt(
                    np.mean(
                        np.square(
                            x
                        )
                    )
                )
        )
    )
)


# ==================================================
# BEST LENGTH
# ==================================================

best_row = summary_df.loc[
    summary_df[
        "MAE_px"
    ].idxmin()
]


best_length = int(
    best_row[
        "sequence_length"
    ]
)

best_mae = float(
    best_row[
        "MAE_px"
    ]
)


# ==================================================
# SAVE
# ==================================================

DETAILED_FILE = (
    ANALYSIS_DIR
    / "controlled_plus3_predictions_by_input_length.csv"
)

SUMMARY_FILE = (
    ANALYSIS_DIR
    / "controlled_plus3_MAE_by_input_length.csv"
)

INFO_FILE = (
    ANALYSIS_DIR
    / "controlled_plus3_analysis_info.txt"
)


results_df.to_csv(
    DETAILED_FILE,
    index=False
)


summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)


info_text = f"""
CONTROLLED +3-DAY INPUT-LENGTH ANALYSIS
=======================================

Dataset:
Validation plants only

Test split:
Not used

Forecast horizon:
Exactly +3 days

Input spacing:
Consecutive daily images

Compared sequence lengths:
{MIN_COMPARE_LENGTH} through {MAX_COMPARE_LENGTH} images

Matched validation cases:
{len(matched_cases)}

Important:
Every sequence length was evaluated on the exact same
plant / last-observation-day / target-day combinations.

Therefore, differences between sequence lengths are not
caused by different plants or different forecast horizons.

Best sequence length by MAE:
{best_length} images

Best MAE:
{best_mae:.3f} px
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
# CONSOLE OUTPUT
# ==================================================

print(
    "\n================================"
)

print(
    "CONTROLLED +3-DAY COMPARISON"
)

print(
    "================================"
)


print(
    "\nEvery input length uses the SAME:"
)

print(
    "- validation plants"
)

print(
    "- last observation days"
)

print(
    "- target days"
)

print(
    "- +3-day forecast horizon"
)


print(
    "\nMatched cases:",
    len(
        matched_cases
    )
)


print(
    "\nMAE BY INPUT SEQUENCE LENGTH\n"
)


print(
    summary_df.to_string(
        index=False
    )
)


print(
    "\nBest input length:",
    best_length,
    "images"
)

print(
    "Best MAE:",
    round(
        best_mae,
        3
    ),
    "px"
)


print(
    "\nSaved:"
)

print(
    DETAILED_FILE
)

print(
    SUMMARY_FILE
)

print(
    INFO_FILE
)


print(
    "\nTEST SPLIT WAS NOT USED."
)
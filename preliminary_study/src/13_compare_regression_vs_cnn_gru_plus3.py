from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


# ==================================================
# SETTINGS
# ==================================================

RANDOM_SEED = 42

GRU_LAYERS = 1
DROPOUT = 0.20


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_DIR = (
    PROJECT_ROOT
    / "csvs"
)

FEATURE_DIR = (
    PROJECT_ROOT
    / "features"
)

CNN_GRU_RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "cnn_gru_variable"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "fair_plus3_model_comparison"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


REGRESSION_3_FILE = (
    CSV_DIR
    / "regression_features_3day.csv"
)

REGRESSION_7_FILE = (
    CSV_DIR
    / "regression_features_7day.csv"
)

FEATURE_FILE = (
    FEATURE_DIR
    / "mobilenet_v3_small_image_features.npz"
)

FEATURE_INDEX_FILE = (
    FEATURE_DIR
    / "mobilenet_v3_small_feature_index.csv"
)

MODEL_FILE = (
    CNN_GRU_RESULT_DIR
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
# LOAD REGRESSION DATA
# ==================================================

df3 = pd.read_csv(
    REGRESSION_3_FILE
)

df7 = pd.read_csv(
    REGRESSION_7_FILE
)


print(
    "\n3-day regression rows:",
    len(df3)
)

print(
    "7-day regression rows:",
    len(df7)
)


# ==================================================
# EXPLICIT REGRESSION FEATURES
#
# IMPORTANT:
# current_height_px is NOT added separately because
# height_t already represents the current height.
# ==================================================

FEATURES_3 = [
    "height_t_minus_2",
    "height_t_minus_1",
    "height_t",
    "current_day"
]


FEATURES_7 = [
    "height_t_minus_6",
    "height_t_minus_5",
    "height_t_minus_4",
    "height_t_minus_3",
    "height_t_minus_2",
    "height_t_minus_1",
    "height_t",
    "current_day"
]


TARGET_COLUMN = "growth_px"


# ==================================================
# VERIFY REQUIRED COLUMNS
# ==================================================

for column in FEATURES_3 + [
    TARGET_COLUMN
]:

    if column not in df3.columns:

        raise RuntimeError(
            f"Missing column in 3-day file: {column}\n"
            f"Available columns:\n"
            f"{df3.columns.tolist()}"
        )


for column in FEATURES_7 + [
    TARGET_COLUMN
]:

    if column not in df7.columns:

        raise RuntimeError(
            f"Missing column in 7-day file: {column}\n"
            f"Available columns:\n"
            f"{df7.columns.tolist()}"
        )


print(
    "\n3-day regression features:"
)

print(
    FEATURES_3
)


print(
    "\n7-day regression features:"
)

print(
    FEATURES_7
)


# ==================================================
# COMMON SEQUENCE IDS
#
# Only sequences available in BOTH the 3-day and
# 7-day regression datasets are used.
# ==================================================

common_sequence_ids = sorted(
    set(
        df3[
            "sequence_id"
        ]
    ).intersection(
        set(
            df7[
                "sequence_id"
            ]
        )
    )
)


df3_common = df3[
    df3[
        "sequence_id"
    ].isin(
        common_sequence_ids
    )
].copy()


df7_common = df7[
    df7[
        "sequence_id"
    ].isin(
        common_sequence_ids
    )
].copy()


# ==================================================
# COMMON TRAIN / VALIDATION IDS
# ==================================================

train_ids = sorted(
    df3_common.loc[
        df3_common[
            "split"
        ] == "train",
        "sequence_id"
    ].tolist()
)


validation_ids = sorted(
    df3_common.loc[
        df3_common[
            "split"
        ] == "validation",
        "sequence_id"
    ].tolist()
)


print(
    "\nCommon training cases:",
    len(
        train_ids
    )
)

print(
    "Common validation cases:",
    len(
        validation_ids
    )
)


# ==================================================
# ALIGN DATASETS
# ==================================================

df3_indexed = df3_common.set_index(
    "sequence_id"
)

df7_indexed = df7_common.set_index(
    "sequence_id"
)


train3 = df3_indexed.loc[
    train_ids
].copy()

train7 = df7_indexed.loc[
    train_ids
].copy()


val3 = df3_indexed.loc[
    validation_ids
].copy()

val7 = df7_indexed.loc[
    validation_ids
].copy()


# ==================================================
# VERIFY SAME TARGETS
# ==================================================

if not np.allclose(
    val3[
        TARGET_COLUMN
    ].to_numpy(),
    val7[
        TARGET_COLUMN
    ].to_numpy()
):

    raise RuntimeError(
        "3-day and 7-day targets do not match."
    )


# ==================================================
# REGRESSION ARRAYS
# ==================================================

X3_train = train3[
    FEATURES_3
].to_numpy(
    dtype=np.float64
)

X3_val = val3[
    FEATURES_3
].to_numpy(
    dtype=np.float64
)


X7_train = train7[
    FEATURES_7
].to_numpy(
    dtype=np.float64
)

X7_val = val7[
    FEATURES_7
].to_numpy(
    dtype=np.float64
)


y3_train = train3[
    TARGET_COLUMN
].to_numpy(
    dtype=np.float64
)

y7_train = train7[
    TARGET_COLUMN
].to_numpy(
    dtype=np.float64
)


y_val = val3[
    TARGET_COLUMN
].to_numpy(
    dtype=np.float64
)


# ==================================================
# LINEAR REGRESSION — 3 DAYS
# ==================================================

scaler3 = StandardScaler()

X3_train_scaled = scaler3.fit_transform(
    X3_train
)

X3_val_scaled = scaler3.transform(
    X3_val
)


linear3 = LinearRegression()

linear3.fit(
    X3_train_scaled,
    y3_train
)


linear3_growth_prediction = linear3.predict(
    X3_val_scaled
)


# ==================================================
# LINEAR REGRESSION — 7 DAYS
# ==================================================

scaler7 = StandardScaler()

X7_train_scaled = scaler7.fit_transform(
    X7_train
)

X7_val_scaled = scaler7.transform(
    X7_val
)


linear7 = LinearRegression()

linear7.fit(
    X7_train_scaled,
    y7_train
)


linear7_growth_prediction = linear7.predict(
    X7_val_scaled
)


# ==================================================
# GRADIENT BOOSTING — 3 DAYS
# ==================================================

gb3 = GradientBoostingRegressor(
    random_state=RANDOM_SEED
)

gb3.fit(
    X3_train,
    y3_train
)


gb3_growth_prediction = gb3.predict(
    X3_val
)


# ==================================================
# GRADIENT BOOSTING — 7 DAYS
# ==================================================

gb7 = GradientBoostingRegressor(
    random_state=RANDOM_SEED
)

gb7.fit(
    X7_train,
    y7_train
)


gb7_growth_prediction = gb7.predict(
    X7_val
)


# ==================================================
# REGRESSION REPRODUCTION CHECK
# ==================================================

print(
    "\n================================"
)

print(
    "REGRESSION REPRODUCTION CHECK"
)

print(
    "================================"
)


print(
    "\nLinear Regression 3 days:",
    round(
        mean_absolute_error(
            y_val,
            linear3_growth_prediction
        ),
        3
    ),
    "px"
)

print(
    "Expected approximately: 79.190 px"
)


print(
    "\nLinear Regression 7 days:",
    round(
        mean_absolute_error(
            y_val,
            linear7_growth_prediction
        ),
        3
    ),
    "px"
)

print(
    "Expected approximately: 79.034 px"
)


print(
    "\nGradient Boosting 3 days:",
    round(
        mean_absolute_error(
            y_val,
            gb3_growth_prediction
        ),
        3
    ),
    "px"
)

print(
    "Expected approximately: 92.992 px"
)


print(
    "\nGradient Boosting 7 days:",
    round(
        mean_absolute_error(
            y_val,
            gb7_growth_prediction
        ),
        3
    ),
    "px"
)

print(
    "Expected approximately: 98.265 px"
)


# ==================================================
# LOAD CNN FEATURES
# ==================================================

feature_data = np.load(
    FEATURE_FILE,
    allow_pickle=True
)


cnn_features = feature_data[
    "features"
].astype(
    np.float32
)


feature_index_df = pd.read_csv(
    FEATURE_INDEX_FILE
)


# ==================================================
# LOAD CNN-GRU CHECKPOINT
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


cnn_features_normalized = (
    (
        cnn_features
        - feature_mean
    )
    / feature_std
).astype(
    np.float32
)


# ==================================================
# FEATURE LOOKUP
# ==================================================

feature_lookup = {}


for _, row in feature_index_df.iterrows():

    key = (
        str(
            row[
                "plant_id"
            ]
        ),
        int(
            row[
                "day"
            ]
        )
    )


    feature_lookup[
        key
    ] = int(
        row[
            "feature_index"
        ]
    )


# ==================================================
# CNN-GRU MODEL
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


        number_targets = target_days.shape[
            1
        ]


        context_repeated = (
            context
            .unsqueeze(
                1
            )
            .expand(
                -1,
                number_targets,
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


        prediction = self.decoder(
            decoder_input
        ).squeeze(
            -1
        )


        return prediction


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
# CNN-GRU PREDICTION FUNCTION
# ==================================================

def predict_gru_height(
    plant_id,
    end_day,
    target_day,
    sequence_length
):

    input_days = list(
        range(
            end_day
            - sequence_length
            + 1,
            end_day
            + 1
        )
    )


    visual_features = []


    for day in input_days:

        key = (
            plant_id,
            day
        )


        if key not in feature_lookup:

            raise RuntimeError(
                f"Missing CNN feature: "
                f"{plant_id}, day {day}"
            )


        feature_index = feature_lookup[
            key
        ]


        visual_features.append(
            cnn_features_normalized[
                feature_index
            ]
        )


    visual_features = np.stack(
        visual_features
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


    input_tensor = (
        torch.tensor(
            temporal_input,
            dtype=torch.float32
        )
        .unsqueeze(
            0
        )
        .to(
            device
        )
    )


    length_tensor = torch.tensor(
        [
            sequence_length
        ],
        dtype=torch.long
    )


    target_day_normalized = (
        float(
            target_day
        )
        / MAX_DAY
    )


    horizon = (
        target_day
        - end_day
    )


    horizon_normalized = (
        float(
            horizon
        )
        / MAX_DAY
    )


    target_day_tensor = torch.tensor(
        [
            [
                target_day_normalized
            ]
        ],
        dtype=torch.float32,
        device=device
    )


    horizon_tensor = torch.tensor(
        [
            [
                horizon_normalized
            ]
        ],
        dtype=torch.float32,
        device=device
    )


    with torch.no_grad():

        prediction_normalized = model(
            input_tensor,
            length_tensor,
            target_day_tensor,
            horizon_tensor
        )


    predicted_height = (
        prediction_normalized[
            0,
            0
        ].item()
        * target_std
        + target_mean
    )


    return float(
        predicted_height
    )


# ==================================================
# BUILD FAIR MATCHED COMPARISON
# ==================================================

rows = []


for position, sequence_id in enumerate(
    validation_ids
):

    row3 = val3.loc[
        sequence_id
    ]


    plant_id = str(
        row3[
            "plant_id"
        ]
    )


    end_day = int(
        row3[
            "current_day"
        ]
    )


    target_day = int(
        row3[
            "target_day"
        ]
    )


    if (
        target_day
        - end_day
    ) != 3:

        raise RuntimeError(
            f"{sequence_id} is not a +3-day case."
        )


    # ----------------------------------------------
    # Ground truth already exists in regression CSV
    # ----------------------------------------------

    actual_current_height = float(
        row3[
            "current_height_px"
        ]
    )


    actual_target_height = float(
        row3[
            "target_height_px"
        ]
    )


    # ----------------------------------------------
    # Convert regression growth prediction
    # into predicted target height
    # ----------------------------------------------

    linear3_target = (
        actual_current_height
        + linear3_growth_prediction[
            position
        ]
    )


    linear7_target = (
        actual_current_height
        + linear7_growth_prediction[
            position
        ]
    )


    gb3_target = (
        actual_current_height
        + gb3_growth_prediction[
            position
        ]
    )


    gb7_target = (
        actual_current_height
        + gb7_growth_prediction[
            position
        ]
    )


    # ----------------------------------------------
    # CNN-GRU target-height predictions
    # ----------------------------------------------

    gru3_target = predict_gru_height(
        plant_id=plant_id,
        end_day=end_day,
        target_day=target_day,
        sequence_length=3
    )


    gru7_target = predict_gru_height(
        plant_id=plant_id,
        end_day=end_day,
        target_day=target_day,
        sequence_length=7
    )


    rows.append(
        {
            "sequence_id":
                sequence_id,

            "plant_id":
                plant_id,

            "last_observed_day":
                end_day,

            "target_day":
                target_day,

            "actual_current_height_px":
                actual_current_height,

            "actual_target_height_px":
                actual_target_height,

            "linear_3_predicted_height_px":
                linear3_target,

            "linear_7_predicted_height_px":
                linear7_target,

            "gradient_boosting_3_predicted_height_px":
                gb3_target,

            "gradient_boosting_7_predicted_height_px":
                gb7_target,

            "cnn_gru_3_predicted_height_px":
                gru3_target,

            "cnn_gru_7_predicted_height_px":
                gru7_target
        }
    )


comparison_df = pd.DataFrame(
    rows
)


# ==================================================
# METRICS
# ==================================================

actual = comparison_df[
    "actual_target_height_px"
].to_numpy()


model_definitions = [

    (
        "Linear Regression",
        "3 consecutive heights",
        3,
        "linear_3_predicted_height_px"
    ),

    (
        "Gradient Boosting",
        "3 consecutive heights",
        3,
        "gradient_boosting_3_predicted_height_px"
    ),

    (
        "CNN-GRU",
        "3 consecutive images",
        3,
        "cnn_gru_3_predicted_height_px"
    ),

    (
        "Linear Regression",
        "7 consecutive heights",
        7,
        "linear_7_predicted_height_px"
    ),

    (
        "Gradient Boosting",
        "7 consecutive heights",
        7,
        "gradient_boosting_7_predicted_height_px"
    ),

    (
        "CNN-GRU",
        "7 consecutive images",
        7,
        "cnn_gru_7_predicted_height_px"
    )
]


summary_rows = []


for (
    model_name,
    input_description,
    input_length,
    prediction_column
) in model_definitions:

    predicted = comparison_df[
        prediction_column
    ].to_numpy()


    mae_value = mean_absolute_error(
        actual,
        predicted
    )


    rmse_value = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )


    summary_rows.append(
        {
            "model":
                model_name,

            "input":
                input_description,

            "input_length":
                input_length,

            "matched_validation_cases":
                len(
                    comparison_df
                ),

            "forecast_horizon_days":
                3,

            "MAE_px":
                float(
                    mae_value
                ),

            "RMSE_px":
                float(
                    rmse_value
                )
        }
    )


summary_df = pd.DataFrame(
    summary_rows
)


# ==================================================
# SAVE
# ==================================================

DETAIL_FILE = (
    RESULT_DIR
    / "fair_plus3_detailed_predictions.csv"
)

SUMMARY_FILE = (
    RESULT_DIR
    / "fair_plus3_model_comparison.csv"
)

INFO_FILE = (
    RESULT_DIR
    / "fair_plus3_model_comparison_info.txt"
)


comparison_df.to_csv(
    DETAIL_FILE,
    index=False
)


summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)


info_text = f"""
FAIR +3-DAY MODEL COMPARISON
============================

Dataset:
Validation plants only

Matched validation cases:
{len(comparison_df)}

Forecast horizon:
Exactly +3 days

Ground truth:
Actual measured plant height at the target day

Models:
- Linear Regression
- Gradient Boosting
- CNN-GRU

Input lengths:
3 observations
7 observations

Regression input:
Extracted plant-height measurements

CNN-GRU input:
CNN image features plus temporal information

All models use the same:
- validation cases
- last observation days
- target days
- forecast horizon

Test split:
Not used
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
    "FAIR +3-DAY MODEL COMPARISON"
)

print(
    "================================"
)


print(
    "\nMatched validation cases:",
    len(
        comparison_df
    )
)


print(
    "\nGround truth:"
)

print(
    "Actual measured target-day plant height"
)


print(
    "\nRESULTS\n"
)


print(
    summary_df.to_string(
        index=False
    )
)


print(
    "\nSaved:"
)

print(
    SUMMARY_FILE
)

print(
    DETAIL_FILE
)

print(
    INFO_FILE
)


print(
    "\nTEST SPLIT WAS NOT USED."
)
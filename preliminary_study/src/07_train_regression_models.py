from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_DIR = PROJECT_ROOT / "csvs"

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "regression_baselines"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FILE_3DAY = (
    CSV_DIR
    / "regression_features_3day.csv"
)

FILE_7DAY = (
    CSV_DIR
    / "regression_features_7day.csv"
)

RESULTS_FILE = (
    RESULTS_DIR
    / "validation_metrics.csv"
)


# ==================================================
# LOAD DATA
# ==================================================

df_3day = pd.read_csv(
    FILE_3DAY
)

df_7day = pd.read_csv(
    FILE_7DAY
)


print(
    "3-day dataset:",
    len(df_3day)
)

print(
    "7-day dataset:",
    len(df_7day)
)


# ==================================================
# CREATE COMMON DATASET
#
# Only sequences available in BOTH datasets.
# This makes the 3-day vs 7-day comparison fair.
# ==================================================

common_sequence_ids = set(
    df_3day["sequence_id"]
).intersection(
    set(
        df_7day["sequence_id"]
    )
)


common_3day = df_3day[
    df_3day["sequence_id"].isin(
        common_sequence_ids
    )
].copy()


common_7day = df_7day[
    df_7day["sequence_id"].isin(
        common_sequence_ids
    )
].copy()


# Sort identically
common_3day = common_3day.sort_values(
    "sequence_id"
).reset_index(
    drop=True
)

common_7day = common_7day.sort_values(
    "sequence_id"
).reset_index(
    drop=True
)


print(
    "\nCommon sequences:",
    len(common_sequence_ids)
)


print(
    "\nCommon sequences by split:"
)

print(
    common_3day[
        "split"
    ].value_counts()
)


# ==================================================
# FEATURE DEFINITIONS
# ==================================================

FEATURES_3DAY = [
    "height_t_minus_2",
    "height_t_minus_1",
    "height_t",
    "current_day"
]


FEATURES_7DAY = [
    "height_t_minus_6",
    "height_t_minus_5",
    "height_t_minus_4",
    "height_t_minus_3",
    "height_t_minus_2",
    "height_t_minus_1",
    "height_t",
    "current_day"
]


TARGET = "growth_px"


# ==================================================
# SPLIT FUNCTION
# ==================================================

def prepare_split(
    dataframe,
    feature_columns
):

    train_df = dataframe[
        dataframe["split"]
        == "train"
    ].copy()

    validation_df = dataframe[
        dataframe["split"]
        == "validation"
    ].copy()


    X_train = train_df[
        feature_columns
    ]

    y_train = train_df[
        TARGET
    ]


    X_validation = validation_df[
        feature_columns
    ]

    y_validation = validation_df[
        TARGET
    ]


    return (
        X_train,
        y_train,
        X_validation,
        y_validation
    )


# ==================================================
# METRIC FUNCTION
# ==================================================

def calculate_metrics(
    y_true,
    y_pred
):

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    r2 = r2_score(
        y_true,
        y_pred
    )


    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# ==================================================
# MODEL EVALUATION FUNCTION
# ==================================================

def train_and_evaluate(
    model_name,
    history_name,
    model,
    dataframe,
    feature_columns
):

    (
        X_train,
        y_train,
        X_validation,
        y_validation
    ) = prepare_split(
        dataframe,
        feature_columns
    )


    model.fit(
        X_train,
        y_train
    )


    predictions = model.predict(
        X_validation
    )


    metrics = calculate_metrics(
        y_validation,
        predictions
    )


    result = {

        "Model":
            model_name,

        "History":
            history_name,

        "Train Samples":
            len(X_train),

        "Validation Samples":
            len(X_validation),

        "MAE":
            metrics["MAE"],

        "RMSE":
            metrics["RMSE"],

        "R2":
            metrics["R2"]
    }


    return result


# ==================================================
# MODELS
# ==================================================

linear_model = Pipeline(
    steps=[
        (
            "scaler",
            StandardScaler()
        ),
        (
            "regression",
            LinearRegression()
        )
    ]
)


gradient_boosting_model = (
    GradientBoostingRegressor(
        random_state=42
    )
)


# ==================================================
# RUN EXPERIMENTS
# ==================================================

results = []


# --------------------------------------------------
# Linear Regression — 3 days
# --------------------------------------------------

results.append(
    train_and_evaluate(

        model_name=
        "Linear Regression",

        history_name=
        "3 days",

        model=
        linear_model,

        dataframe=
        common_3day,

        feature_columns=
        FEATURES_3DAY
    )
)


# --------------------------------------------------
# Linear Regression — 7 days
# --------------------------------------------------

results.append(
    train_and_evaluate(

        model_name=
        "Linear Regression",

        history_name=
        "7 days",

        model=
        linear_model,

        dataframe=
        common_7day,

        feature_columns=
        FEATURES_7DAY
    )
)


# --------------------------------------------------
# Gradient Boosting — 3 days
# --------------------------------------------------

results.append(
    train_and_evaluate(

        model_name=
        "Gradient Boosting",

        history_name=
        "3 days",

        model=
        gradient_boosting_model,

        dataframe=
        common_3day,

        feature_columns=
        FEATURES_3DAY
    )
)


# --------------------------------------------------
# Gradient Boosting — 7 days
# --------------------------------------------------

results.append(
    train_and_evaluate(

        model_name=
        "Gradient Boosting",

        history_name=
        "7 days",

        model=
        gradient_boosting_model,

        dataframe=
        common_7day,

        feature_columns=
        FEATURES_7DAY
    )
)


# ==================================================
# RESULTS DATAFRAME
# ==================================================

results_df = pd.DataFrame(
    results
)


# ==================================================
# ROUND DISPLAY VALUES
# ==================================================

display_df = results_df.copy()

display_df[
    [
        "MAE",
        "RMSE",
        "R2"
    ]
] = display_df[
    [
        "MAE",
        "RMSE",
        "R2"
    ]
].round(
    3
)


# ==================================================
# SAVE RESULTS
# ==================================================

results_df.to_csv(
    RESULTS_FILE,
    index=False
)


# ==================================================
# DISPLAY
# ==================================================

print(
    "\n================================"
)

print(
    "REGRESSION VALIDATION RESULTS"
)

print(
    "================================\n"
)


print(
    display_df.to_string(
        index=False
    )
)


print(
    "\nImportant:"
)

print(
    "The test split was NOT used."
)

print(
    "These results use validation data only."
)


print(
    "\nResults saved to:"
)

print(
    RESULTS_FILE
)
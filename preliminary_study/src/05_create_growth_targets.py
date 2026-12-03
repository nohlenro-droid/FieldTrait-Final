from pathlib import Path
import pandas as pd
import numpy as np


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_DIR = PROJECT_ROOT / "csvs"

SEQUENCES_FILE = (
    CSV_DIR
    / "development_sequences.csv"
)

HEIGHT_FILE = (
    CSV_DIR
    / "development_metadata_with_height.csv"
)

OUTPUT_FILE = (
    CSV_DIR
    / "development_sequences_with_growth.csv"
)


# ==================================================
# CHECK INPUT FILES
# ==================================================

if not SEQUENCES_FILE.exists():
    raise FileNotFoundError(
        f"Missing file:\n{SEQUENCES_FILE}"
    )

if not HEIGHT_FILE.exists():
    raise FileNotFoundError(
        f"Missing file:\n{HEIGHT_FILE}"
    )


# ==================================================
# LOAD DATA
# ==================================================

sequences_df = pd.read_csv(
    SEQUENCES_FILE
)

height_df = pd.read_csv(
    HEIGHT_FILE
)


print(
    "Sequences loaded:",
    len(sequences_df)
)

print(
    "Height measurements loaded:",
    len(height_df)
)


# ==================================================
# PREPARE HEIGHT LOOKUP TABLE
# ==================================================

height_lookup = height_df[
    [
        "plant_id",
        "day",
        "plant_height_px",
        "detection_success"
    ]
].copy()


# ==================================================
# ADD CURRENT-DAY HEIGHT
# ==================================================

current_height_df = (
    height_lookup.rename(
        columns={
            "day":
                "current_day",

            "plant_height_px":
                "current_height_px",

            "detection_success":
                "current_detection_success"
        }
    )
)


sequences_df = sequences_df.merge(
    current_height_df,
    on=[
        "plant_id",
        "current_day"
    ],
    how="left"
)


# ==================================================
# ADD TARGET-DAY HEIGHT
# ==================================================

target_height_df = (
    height_lookup.rename(
        columns={
            "day":
                "target_day",

            "plant_height_px":
                "target_height_px",

            "detection_success":
                "target_detection_success"
        }
    )
)


sequences_df = sequences_df.merge(
    target_height_df,
    on=[
        "plant_id",
        "target_day"
    ],
    how="left"
)


# ==================================================
# CREATE VALID TARGET FLAG
# ==================================================

sequences_df[
    "valid_growth_target"
] = (
    sequences_df[
        "current_height_px"
    ].notna()

    &

    sequences_df[
        "target_height_px"
    ].notna()
)


# ==================================================
# CALCULATE GROWTH
#
# Growth = target height - current height
#
# Negative values are kept.
# They can represent changes in projected plant height
# caused by leaf orientation or bending.
# ==================================================

sequences_df[
    "growth_px"
] = np.where(
    sequences_df[
        "valid_growth_target"
    ],

    sequences_df[
        "target_height_px"
    ]
    -
    sequences_df[
        "current_height_px"
    ],

    np.nan
)


# ==================================================
# OPTIONAL ADDITIONAL INFORMATION
# ==================================================

sequences_df[
    "growth_percent"
] = np.where(
    sequences_df[
        "valid_growth_target"
    ],

    (
        sequences_df[
            "growth_px"
        ]
        /
        sequences_df[
            "current_height_px"
        ]
        * 100
    ),

    np.nan
)


# ==================================================
# SAVE
# ==================================================

sequences_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==================================================
# SUMMARY
# ==================================================

valid_df = sequences_df[
    sequences_df[
        "valid_growth_target"
    ] == True
].copy()


invalid_df = sequences_df[
    sequences_df[
        "valid_growth_target"
    ] == False
].copy()


print(
    "\n================================"
)

print(
    "GROWTH TARGET CREATION COMPLETE"
)

print(
    "================================"
)


print(
    "\nTotal sequences:",
    len(sequences_df)
)

print(
    "Valid growth targets:",
    len(valid_df)
)

print(
    "Sequences without valid target:",
    len(invalid_df)
)


# ==================================================
# SPLIT COUNTS
# ==================================================

print(
    "\nValid targets by split:"
)

print(
    valid_df[
        "split"
    ].value_counts()
)


# ==================================================
# GROWTH STATISTICS
# ==================================================

if len(valid_df) > 0:

    print(
        "\nGrowth statistics:"
    )

    print(
        valid_df[
            "growth_px"
        ].describe()
    )


    negative_growth = (
        valid_df[
            "growth_px"
        ] < 0
    ).sum()


    zero_growth = (
        valid_df[
            "growth_px"
        ] == 0
    ).sum()


    positive_growth = (
        valid_df[
            "growth_px"
        ] > 0
    ).sum()


    print(
        "\nGrowth direction:"
    )

    print(
        "Positive:",
        positive_growth
    )

    print(
        "Zero:",
        zero_growth
    )

    print(
        "Negative:",
        negative_growth
    )


# ==================================================
# SHOW FIRST VALID EXAMPLES
# ==================================================

print(
    "\nExample valid sequences:\n"
)

example_columns = [
    "sequence_id",
    "plant_id",
    "split",
    "current_day",
    "target_day",
    "current_height_px",
    "target_height_px",
    "growth_px"
]


print(
    valid_df[
        example_columns
    ].head(10).to_string(
        index=False
    )
)


# ==================================================
# OUTPUT LOCATION
# ==================================================

print(
    "\nSaved to:"
)

print(
    OUTPUT_FILE
)
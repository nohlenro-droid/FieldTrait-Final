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
    / "development_sequences_with_growth.csv"
)

HEIGHT_FILE = (
    CSV_DIR
    / "development_metadata_with_height.csv"
)

OUTPUT_3DAY = (
    CSV_DIR
    / "regression_features_3day.csv"
)

OUTPUT_7DAY = (
    CSV_DIR
    / "regression_features_7day.csv"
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
# KEEP ONLY VALID GROWTH TARGETS
# ==================================================

valid_sequences = sequences_df[
    sequences_df[
        "valid_growth_target"
    ] == True
].copy()


print(
    "Valid growth targets:",
    len(valid_sequences)
)


# ==================================================
# CREATE HEIGHT LOOKUP
#
# Key:
# plant_id + day
# ==================================================

height_lookup = (
    height_df[
        [
            "plant_id",
            "day",
            "plant_height_px"
        ]
    ]
    .set_index(
        [
            "plant_id",
            "day"
        ]
    )[
        "plant_height_px"
    ]
    .to_dict()
)


# ==================================================
# HEIGHT LOOKUP FUNCTION
# ==================================================

def get_height(
    plant_id,
    day
):

    return height_lookup.get(
        (
            plant_id,
            int(day)
        ),
        np.nan
    )


# ==================================================
# FUNCTION TO CREATE REGRESSION DATASET
# ==================================================

def create_regression_dataset(
    input_df,
    history_length
):

    rows = []


    for _, sequence in input_df.iterrows():

        plant_id = sequence[
            "plant_id"
        ]

        current_day = int(
            sequence[
                "current_day"
            ]
        )

        target_day = int(
            sequence[
                "target_day"
            ]
        )


        # ------------------------------------------
        # We need enough previous days
        # ------------------------------------------

        first_history_day = (
            current_day
            - history_length
            + 1
        )


        if first_history_day < 1:
            continue


        # ------------------------------------------
        # Collect heights from history window
        # ------------------------------------------

        history_heights = []

        valid_history = True


        for day in range(
            first_history_day,
            current_day + 1
        ):

            height = get_height(
                plant_id,
                day
            )


            if pd.isna(
                height
            ):

                valid_history = False
                break


            history_heights.append(
                float(height)
            )


        # ------------------------------------------
        # Skip sequence if plant was not yet
        # visible during part of history window
        # ------------------------------------------

        if not valid_history:
            continue


        # ------------------------------------------
        # Create row
        # ------------------------------------------

        row = {

            "sequence_id":
                sequence[
                    "sequence_id"
                ],

            "plant_id":
                plant_id,

            "genotype":
                sequence[
                    "genotype"
                ],

            "split":
                sequence[
                    "split"
                ],

            "current_day":
                current_day,

            "target_day":
                target_day,

            "current_height_px":
                float(
                    sequence[
                        "current_height_px"
                    ]
                ),

            "target_height_px":
                float(
                    sequence[
                        "target_height_px"
                    ]
                ),

            "growth_px":
                float(
                    sequence[
                        "growth_px"
                    ]
                )
        }


        # ------------------------------------------
        # Store history using relative time names
        #
        # Example for 3 days:
        #
        # height_t_minus_2
        # height_t_minus_1
        # height_t
        #
        # Example for 7 days:
        #
        # height_t_minus_6
        # ...
        # height_t
        # ------------------------------------------

        for position, height in enumerate(
            history_heights
        ):

            distance_from_current = (
                history_length
                - 1
                - position
            )


            if distance_from_current == 0:

                column_name = (
                    "height_t"
                )

            else:

                column_name = (
                    f"height_t_minus_"
                    f"{distance_from_current}"
                )


            row[
                column_name
            ] = height


        # ------------------------------------------
        # Descriptive trend information
        #
        # These columns are useful for inspection.
        # We do NOT have to use them later in every
        # regression model.
        # ------------------------------------------

        row[
            "history_height_change_px"
        ] = (
            history_heights[-1]
            - history_heights[0]
        )


        row[
            "mean_daily_height_change_px"
        ] = (
            (
                history_heights[-1]
                - history_heights[0]
            )
            /
            (
                history_length
                - 1
            )
        )


        rows.append(
            row
        )


    return pd.DataFrame(
        rows
    )


# ==================================================
# CREATE 3-DAY DATASET
# ==================================================

regression_3day = (
    create_regression_dataset(
        valid_sequences,
        history_length=3
    )
)


# ==================================================
# CREATE 7-DAY DATASET
# ==================================================

regression_7day = (
    create_regression_dataset(
        valid_sequences,
        history_length=7
    )
)


# ==================================================
# SAVE
# ==================================================

regression_3day.to_csv(
    OUTPUT_3DAY,
    index=False
)

regression_7day.to_csv(
    OUTPUT_7DAY,
    index=False
)


# ==================================================
# SUMMARY FUNCTION
# ==================================================

def print_summary(
    dataframe,
    history_name
):

    print(
        "\n================================"
    )

    print(
        f"{history_name} REGRESSION DATASET"
    )

    print(
        "================================"
    )


    print(
        "\nUsable sequences:",
        len(dataframe)
    )


    print(
        "\nSequences by split:"
    )

    print(
        dataframe[
            "split"
        ].value_counts()
    )


    print(
        "\nGrowth statistics:"
    )

    print(
        dataframe[
            "growth_px"
        ].describe()
    )


# ==================================================
# PRINT SUMMARIES
# ==================================================

print_summary(
    regression_3day,
    "3-DAY"
)

print_summary(
    regression_7day,
    "7-DAY"
)


# ==================================================
# EXAMPLE 3-DAY SEQUENCES
# ==================================================

print(
    "\n================================"
)

print(
    "3-DAY EXAMPLES"
)

print(
    "================================\n"
)


example_3day_columns = [

    "plant_id",
    "split",

    "current_day",
    "target_day",

    "height_t_minus_2",
    "height_t_minus_1",
    "height_t",

    "growth_px"
]


print(
    regression_3day[
        example_3day_columns
    ]
    .head(10)
    .to_string(
        index=False
    )
)


# ==================================================
# EXAMPLE 7-DAY SEQUENCES
# ==================================================

print(
    "\n================================"
)

print(
    "7-DAY EXAMPLES"
)

print(
    "================================\n"
)


example_7day_columns = [

    "plant_id",
    "split",

    "current_day",
    "target_day",

    "height_t_minus_6",
    "height_t_minus_5",
    "height_t_minus_4",
    "height_t_minus_3",
    "height_t_minus_2",
    "height_t_minus_1",
    "height_t",

    "growth_px"
]


print(
    regression_7day[
        example_7day_columns
    ]
    .head(10)
    .to_string(
        index=False
    )
)


# ==================================================
# FINAL OUTPUT
# ==================================================

print(
    "\n================================"
)

print(
    "REGRESSION FEATURE CREATION COMPLETE"
)

print(
    "================================"
)


print(
    "\n3-day dataset saved to:"
)

print(
    OUTPUT_3DAY
)


print(
    "\n7-day dataset saved to:"
)

print(
    OUTPUT_7DAY
)
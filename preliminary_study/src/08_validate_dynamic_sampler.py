from pathlib import Path
import random
import pandas as pd


# ==================================================
# SETTINGS
# ==================================================

RANDOM_SEED = 42

NUMBER_OF_EXAMPLES = 15

MIN_SEQUENCE_LENGTH = 2


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_DIR = PROJECT_ROOT / "csvs"

HEIGHT_FILE = (
    CSV_DIR
    / "development_metadata_with_height.csv"
)


# ==================================================
# RANDOM SEED
# ==================================================

random.seed(
    RANDOM_SEED
)


# ==================================================
# LOAD DATA
# ==================================================

df = pd.read_csv(
    HEIGHT_FILE
)


print(
    "Measurements loaded:",
    len(df)
)


# ==================================================
# USE TRAIN PLANTS ONLY
#
# Validation and test plants remain completely
# untouched during training.
# ==================================================

train_df = df[
    df["split"] == "train"
].copy()


train_plants = sorted(
    train_df[
        "plant_id"
    ].unique()
)


print(
    "Training plants:",
    len(train_plants)
)


# ==================================================
# CREATE ONE RANDOM FORECAST SEQUENCE
# ==================================================

def sample_training_example():

    while True:

        # ==================================================
        # 1. RANDOMLY SELECT EXACTLY ONE PLANT
        # ==================================================

        plant_id = random.choice(
            train_plants
        )


        plant_df = train_df[
            train_df[
                "plant_id"
            ] == plant_id
        ].sort_values(
            "day"
        ).copy()


        all_days = (
            plant_df[
                "day"
            ]
            .astype(int)
            .tolist()
        )


        # ==================================================
        # TARGET DAYS
        #
        # Target height must actually have been detected.
        # ==================================================

        valid_target_days = (
            plant_df[
                plant_df[
                    "plant_height_px"
                ].notna()
            ][
                "day"
            ]
            .astype(int)
            .tolist()
        )


        if len(
            valid_target_days
        ) == 0:

            continue


        # ==================================================
        # 2. POSSIBLE LAST OBSERVATION DAYS
        #
        # A valid future target must exist AFTER the
        # last observation.
        # ==================================================

        possible_last_observation_days = []


        for day in all_days:

            future_targets = [

                target_day

                for target_day
                in valid_target_days

                if target_day > day
            ]


            # Need at least two possible input images
            # up to this day.
            available_input_days = [

                input_day

                for input_day
                in all_days

                if input_day <= day
            ]


            if (
                len(
                    future_targets
                ) > 0

                and

                len(
                    available_input_days
                ) >= MIN_SEQUENCE_LENGTH
            ):

                possible_last_observation_days.append(
                    day
                )


        if len(
            possible_last_observation_days
        ) == 0:

            continue


        # ==================================================
        # 3. RANDOM LAST OBSERVATION DAY
        # ==================================================

        last_observation_day = random.choice(
            possible_last_observation_days
        )


        # ==================================================
        # AVAILABLE INPUT DAYS
        #
        # Every selected input must occur on or before
        # the last observation day.
        # ==================================================

        available_input_days = [

            day

            for day in all_days

            if day <= last_observation_day
        ]


        # ==================================================
        # 4. RANDOM SEQUENCE LENGTH
        #
        # Any length from 2 up to ALL available images.
        # ==================================================

        maximum_sequence_length = len(
            available_input_days
        )


        sequence_length = random.randint(
            MIN_SEQUENCE_LENGTH,
            maximum_sequence_length
        )


        # ==================================================
        # 5. RANDOMLY SELECT INPUT DAYS
        #
        # The last observation day is always included.
        #
        # Earlier observations are selected randomly,
        # so gaps are allowed.
        # ==================================================

        earlier_days = [

            day

            for day
            in available_input_days

            if day < last_observation_day
        ]


        number_of_earlier_days = (
            sequence_length
            - 1
        )


        selected_earlier_days = (
            random.sample(
                earlier_days,
                number_of_earlier_days
            )
        )


        observation_days = sorted(
            selected_earlier_days
            +
            [
                last_observation_day
            ]
        )


        # ==================================================
        # 6. ALL VALID FUTURE DAYS BECOME TARGETS
        #
        # Example:
        #
        # Inputs: 2, 3, 7, 9
        #
        # Targets:
        # 10, 11, 12, ..., 26
        #
        # whenever a valid height measurement exists.
        # ==================================================

        target_days = [

            day

            for day
            in valid_target_days

            if day > last_observation_day
        ]


        if len(
            target_days
        ) == 0:

            continue


        # ==================================================
        # GET INPUT IMAGE ROWS
        # ==================================================

        observation_rows = plant_df[
            plant_df[
                "day"
            ].isin(
                observation_days
            )
        ].sort_values(
            "day"
        )


        # ==================================================
        # SAFETY CHECK
        #
        # A temporal sequence must NEVER contain
        # more than one plant.
        # ==================================================

        sequence_plants = (
            observation_rows[
                "plant_id"
            ].unique()
        )


        if len(
            sequence_plants
        ) != 1:

            raise RuntimeError(
                "ERROR: Sequence contains "
                "multiple plants."
            )


        if (
            sequence_plants[0]
            != plant_id
        ):

            raise RuntimeError(
                "ERROR: Plant ID mismatch."
            )


        # ==================================================
        # INPUT IMAGE PATHS
        # ==================================================

        image_paths = (
            observation_rows[
                "image_path"
            ].tolist()
        )


        # ==================================================
        # CREATE TARGET LIST
        # ==================================================

        target_rows = plant_df[
            plant_df[
                "day"
            ].isin(
                target_days
            )
        ].sort_values(
            "day"
        )


        targets = []


        for _, target_row in (
            target_rows.iterrows()
        ):

            target_day = int(
                target_row[
                    "day"
                ]
            )


            target_height = float(
                target_row[
                    "plant_height_px"
                ]
            )


            forecast_horizon = (
                target_day
                - last_observation_day
            )


            targets.append(
                {
                    "target_day":
                        target_day,

                    "forecast_horizon":
                        forecast_horizon,

                    "target_height_px":
                        target_height
                }
            )


        # ==================================================
        # RETURN ONE COMPLETE TRAINING EXAMPLE
        # ==================================================

        return {

            "plant_id":
                plant_id,

            "split":
                "train",

            "sequence_length":
                sequence_length,

            "observation_days":
                observation_days,

            "last_observation_day":
                last_observation_day,

            "image_paths":
                image_paths,

            "targets":
                targets
        }


# ==================================================
# GENERATE RANDOM EXAMPLES
# ==================================================

print(
    "\n================================"
)

print(
    "DYNAMIC FORECAST SAMPLER TEST"
)

print(
    "================================"
)


sequence_lengths = []


for example_number in range(
    1,
    NUMBER_OF_EXAMPLES + 1
):

    example = (
        sample_training_example()
    )


    sequence_lengths.append(
        example[
            "sequence_length"
        ]
    )


    print(
        f"\nExample {example_number}"
    )


    print(
        "Plant:",
        example[
            "plant_id"
        ]
    )


    print(
        "Sequence length:",
        example[
            "sequence_length"
        ]
    )


    print(
        "Input days:",
        example[
            "observation_days"
        ]
    )


    print(
        "Last observation day:",
        example[
            "last_observation_day"
        ]
    )


    print(
        "Future targets:"
    )


    for target in example[
        "targets"
    ]:

        print(
            f"   Day "
            f"{target['target_day']:02d}"
            f" | "
            f"+{target['forecast_horizon']} days"
            f" | "
            f"{target['target_height_px']:.0f} px"
        )


# ==================================================
# FINAL SUMMARY
# ==================================================

print(
    "\n================================"
)

print(
    "SAMPLER VALIDATION COMPLETE"
)

print(
    "================================"
)


print(
    "\nExamples generated:",
    NUMBER_OF_EXAMPLES
)


print(
    "Minimum sampled sequence length:",
    min(
        sequence_lengths
    )
)


print(
    "Maximum sampled sequence length:",
    max(
        sequence_lengths
    )
)


print(
    "\nRules verified:"
)


print(
    "- Minimum sequence length = 2"
)


print(
    "- Maximum sequence length depends on available history"
)


print(
    "- Sequence lengths are randomly selected"
)


print(
    "- Input days may have irregular gaps"
)


print(
    "- Last observation day is always included"
)


print(
    "- Every sequence contains ONE plant only"
)


print(
    "- Every target occurs AFTER the final input image"
)


print(
    "- ALL valid future target days are returned"
)


print(
    "- Validation plants are NOT used"
)


print(
    "- Test plants are NOT used"
)
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# Settings
# --------------------------------------------------

SEQUENCE_LENGTH = 3
PREDICTION_HORIZON = 3


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = PROJECT_ROOT / "csvs"
CSV_DIR.mkdir(parents=True, exist_ok=True)

METADATA_FILE = CSV_DIR / "development_metadata.csv"

OUTPUT_FILE = CSV_DIR / "development_sequences.csv"


# --------------------------------------------------
# Load metadata
# --------------------------------------------------

metadata_df = pd.read_csv(METADATA_FILE)

print("Metadata loaded:")
print(len(metadata_df), "images")


# --------------------------------------------------
# Build temporal sequences
# --------------------------------------------------

rows = []

sequence_id = 1

for plant_id in metadata_df["plant_id"].unique():

    # Get all images from one plant
    plant_df = metadata_df[
        metadata_df["plant_id"] == plant_id
    ].sort_values("day").reset_index(drop=True)

    genotype = int(plant_df["genotype"].iloc[0])
    split = plant_df["split"].iloc[0]

    # Dictionary for quick day lookup
    day_lookup = {
        int(row["day"]): row["image_path"]
        for _, row in plant_df.iterrows()
    }

    available_days = sorted(day_lookup.keys())

    # Current day = last image in the 3-image sequence
    for current_day in available_days:

        # Example:
        # current_day = 3
        # sequence = Day 1, 2, 3
        # target = Day 6

        sequence_start = current_day - SEQUENCE_LENGTH + 1
        target_day = current_day + PREDICTION_HORIZON

        sequence_days = list(
            range(sequence_start, current_day + 1)
        )

        # Skip if sequence would begin before Day 1
        if sequence_start < 1:
            continue

        # Skip if target day does not exist
        if target_day not in day_lookup:
            continue

        # Check that all 3 consecutive input days exist
        if not all(
            day in day_lookup
            for day in sequence_days
        ):
            continue

        rows.append({
            "sequence_id": sequence_id,

            "plant_id": plant_id,
            "genotype": genotype,
            "split": split,

            "day_1": sequence_days[0],
            "day_2": sequence_days[1],
            "day_3": sequence_days[2],

            "image_1": day_lookup[sequence_days[0]],
            "image_2": day_lookup[sequence_days[1]],
            "image_3": day_lookup[sequence_days[2]],

            "current_day": current_day,
            "target_day": target_day,

            "target_image": day_lookup[target_day]
        })

        sequence_id += 1


# --------------------------------------------------
# Create DataFrame
# --------------------------------------------------

sequence_df = pd.DataFrame(rows)

sequence_df = sequence_df.sort_values(
    ["plant_id", "current_day"]
).reset_index(drop=True)


# --------------------------------------------------
# Save
# --------------------------------------------------

sequence_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# Quality checks
# --------------------------------------------------

print("\n--------------------------------")
print("Total sequences:")
print(len(sequence_df))

print("\nSequences per split:")
print(sequence_df["split"].value_counts())

print("\nUnique plants:")
print(sequence_df["plant_id"].nunique())

print("\nSequences per plant:")
print(sequence_df.groupby("plant_id").size().value_counts())

print("\nCurrent-day range:")
print(
    sequence_df["current_day"].min(),
    "to",
    sequence_df["current_day"].max()
)

print("\nTarget-day range:")
print(
    sequence_df["target_day"].min(),
    "to",
    sequence_df["target_day"].max()
)

print("\nFirst 5 sequences:\n")

columns_to_show = [
    "sequence_id",
    "plant_id",
    "split",
    "day_1",
    "day_2",
    "day_3",
    "target_day"
]

print(
    sequence_df[columns_to_show]
    .head()
    .to_string(index=False)
)

print("\n--------------------------------")
print("Sequences saved to:")
print(OUTPUT_FILE)
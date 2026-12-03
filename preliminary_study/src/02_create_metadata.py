from pathlib import Path
import pandas as pd
import re

# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "Panicoid_Phenomap-1" / "UNL_PGCDataset"
CSV_DIR = PROJECT_ROOT / "csvs"
CSV_DIR.mkdir(parents=True, exist_ok=True)

DATASET_DIR = DATA_ROOT / "UNL_PGCDataset"

SUBSET_FILE = CSV_DIR / "development_subset.csv"

OUTPUT_FILE = CSV_DIR / "development_metadata.csv"


# --------------------------------------------------
# Load selected development plants
# --------------------------------------------------

subset_df = pd.read_csv(SUBSET_FILE)

print("Selected plants loaded:")
print(len(subset_df))


# --------------------------------------------------
# Build image metadata
# --------------------------------------------------

rows = []

for _, plant_row in subset_df.iterrows():

    plant_id = plant_row["plant_id"]
    genotype = int(plant_row["genotype"])
    split = plant_row["split"]

    plant_dir = DATASET_DIR / plant_id
    sideview_dir = plant_dir / "SideView0"

    # --------------------------------------------------
    # Read greenhouse position
    # --------------------------------------------------

    notes_file = plant_dir / "plant_notes.txt"

    greenhouse_row = None
    greenhouse_column = None

    if notes_file.exists():

        with open(
            notes_file,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as file:

            notes = file.read()

        position_match = re.search(
            r"Greenhouse Position:\s*Row\s*(\d+)\s*Column\s*(\d+)",
            notes
        )

        if position_match:
            greenhouse_row = int(position_match.group(1))
            greenhouse_column = int(position_match.group(2))

    # --------------------------------------------------
    # Add Day 1 to Day 26
    # --------------------------------------------------

    for day in range(1, 27):

        image_path = sideview_dir / f"Day_{day:03d}.png"

        if not image_path.exists():
            print(
                f"WARNING: Missing image: "
                f"{plant_id} Day {day}"
            )
            continue

        rows.append({
            "plant_id": plant_id,
            "genotype": genotype,
            "split": split,
            "day": day,
            "view": "SideView0",
            "greenhouse_row": greenhouse_row,
            "greenhouse_column": greenhouse_column,
            "image_path": image_path.relative_to(PROJECT_ROOT).as_posix()
        })


# --------------------------------------------------
# Create DataFrame
# --------------------------------------------------

metadata_df = pd.DataFrame(rows)

metadata_df = metadata_df.sort_values(
    ["plant_id", "day"]
).reset_index(drop=True)


# --------------------------------------------------
# Save metadata
# --------------------------------------------------

metadata_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# Quality checks
# --------------------------------------------------

print("\n--------------------------------")
print("Total images:")
print(len(metadata_df))

print("\nImages per split:")
print(metadata_df["split"].value_counts())

print("\nUnique plants:")
print(metadata_df["plant_id"].nunique())

print("\nUnique genotypes:")
print(metadata_df["genotype"].nunique())

print("\nDay range:")
print(
    metadata_df["day"].min(),
    "to",
    metadata_df["day"].max()
)

print("\nFirst 10 rows:\n")
print(metadata_df.head(10).to_string(index=False))

print("\n--------------------------------")
print("Metadata saved to:")
print(OUTPUT_FILE)
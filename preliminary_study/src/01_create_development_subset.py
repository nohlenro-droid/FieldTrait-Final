from pathlib import Path
from collections import defaultdict
import random
import pandas as pd

# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "Panicoid_Phenomap-1" / "UNL_PGCDataset"
CSV_DIR = PROJECT_ROOT / "csvs"
CSV_DIR.mkdir(parents=True, exist_ok=True)

DATASET_DIR = DATA_ROOT / "UNL_PGCDataset"

# File where we will save the selected development subset
OUTPUT_FILE = CSV_DIR / "development_subset.csv"


# --------------------------------------------------
# Reproducible selection
# --------------------------------------------------

random.seed(42)

# Get all plant folders
plant_folders = sorted([
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir() and folder.name.startswith("Plant")
])


# --------------------------------------------------
# Group plants by genotype
# --------------------------------------------------

plants_by_genotype = defaultdict(list)

for plant_folder in plant_folders:
    
    genotype_id = int(plant_folder.name.split("-")[-1])
    
    plants_by_genotype[genotype_id].append(
        plant_folder.name
    )


# --------------------------------------------------
# Select genotypes with at least 4 plants
# --------------------------------------------------

eligible_genotypes = sorted([
    genotype_id
    for genotype_id, plants in plants_by_genotype.items()
    if len(plants) >= 4
])

# Select 8 genotypes
selected_genotypes = random.sample(
    eligible_genotypes,
    8
)

selected_genotypes = sorted(selected_genotypes)


# --------------------------------------------------
# Select 4 plants per genotype
# --------------------------------------------------

selected_plants = {}

for genotype_id in selected_genotypes:
    
    selected_plants[genotype_id] = random.sample(
        plants_by_genotype[genotype_id],
        4
    )


# --------------------------------------------------
# Assign Train / Validation / Test
# --------------------------------------------------

rows = []

for genotype_id in selected_genotypes:
    
    plants = selected_plants[genotype_id]
    
    # 2 Train plants
    for plant in plants[:2]:
        rows.append({
            "plant_id": plant,
            "genotype": genotype_id,
            "split": "train"
        })
    
    # 1 Validation plant
    rows.append({
        "plant_id": plants[2],
        "genotype": genotype_id,
        "split": "validation"
    })
    
    # 1 Test plant
    rows.append({
        "plant_id": plants[3],
        "genotype": genotype_id,
        "split": "test"
    })


# --------------------------------------------------
# Create DataFrame
# --------------------------------------------------

subset_df = pd.DataFrame(rows)

subset_df = subset_df.sort_values(
    ["genotype", "split", "plant_id"]
).reset_index(drop=True)


# --------------------------------------------------
# Save CSV
# --------------------------------------------------

subset_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# Show results
# --------------------------------------------------

print("Selected development dataset:\n")

print(subset_df.to_string(index=False))

print("\n--------------------------------")
print("Split sizes:")
print(subset_df["split"].value_counts())

print("\nNumber of genotypes:")
print(subset_df["genotype"].nunique())

print("\nCSV saved to:")
print(OUTPUT_FILE)
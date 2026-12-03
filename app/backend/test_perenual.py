from pathlib import Path
import os

import requests
from dotenv import load_dotenv


# ============================================================
# LOAD API KEY
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)

API_KEY = os.getenv("PERENUAL_API_KEY")


if not API_KEY:
    raise RuntimeError(
        "PERENUAL_API_KEY was not found in .env"
    )


# ============================================================
# SEARCH SPECIES
# ============================================================

query = "Dryopteris filix-mas"

search_url = (
    "https://perenual.com/api/v2/species-list"
)


print("\n================================")
print("PERENUAL SEARCH TEST")
print("================================\n")

print("Query:", query)


response = requests.get(
    search_url,
    params={
        "key": API_KEY,
        "q": query
    },
    timeout=30
)


print(
    "Search status:",
    response.status_code
)


response.raise_for_status()

search_data = response.json()


plants = search_data.get(
    "data",
    []
)


print(
    "Matches:",
    len(plants)
)


if not plants:

    raise RuntimeError(
        "No matching plant found."
    )


for plant in plants[:5]:

    print(
        "\nID:",
        plant.get("id")
    )

    print(
        "Common name:",
        plant.get("common_name")
    )

    print(
        "Scientific name:",
        plant.get("scientific_name")
    )

    print(
        "Family:",
        plant.get("family")
    )


# ============================================================
# USE FIRST MATCH
# ============================================================

plant_id = plants[0]["id"]


print("\n================================")
print("DETAIL TEST")
print("================================\n")

print(
    "Plant ID:",
    plant_id
)


details_url = (
    f"https://perenual.com/"
    f"api/v2/species/details/"
    f"{plant_id}"
)


details_response = requests.get(
    details_url,
    params={
        "key": API_KEY
    },
    timeout=30
)


print(
    "Details status:",
    details_response.status_code
)


if details_response.status_code != 200:

    print(
        "\nDetails response:"
    )

    print(
        details_response.text[:2000]
    )

    raise SystemExit


details = details_response.json()


# ============================================================
# SHOW FIELDS WE CARE ABOUT
# ============================================================

interesting_fields = [
    "common_name",
    "scientific_name",
    "family",
    "type",
    "cycle",
    "watering",
    "sunlight",
    "soil",
    "growth_rate",
    "maintenance",
    "care_level",
    "indoor",
    "drought_tolerant",
    "invasive",
    "poisonous_to_humans",
    "poisonous_to_pets",
    "hardiness",
    "dimension",
    "dimensions",
    "pruning_month",
    "propagation",
    "description"
]


print("\n================================")
print("AVAILABLE PLANT INFORMATION")
print("================================\n")


for field in interesting_fields:

    if field in details:

        print(
            f"{field}:"
        )

        print(
            details[field]
        )

        print()


print(
    "================================"
)

print(
    "ALL RETURNED KEYS"
)

print(
    "================================\n"
)


for key in details.keys():

    print(key)
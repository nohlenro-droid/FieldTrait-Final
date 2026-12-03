from pathlib import Path
import os

import requests
from dotenv import load_dotenv


# ============================================================
# ENV
# ============================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parent.parent.parent
)

ENV_FILE = (
    PROJECT_ROOT
    / ".env"
)

load_dotenv(
    ENV_FILE
)

TREFLE_API_TOKEN = os.getenv(
    "TREFLE_API_TOKEN"
)

if not TREFLE_API_TOKEN:

    raise RuntimeError(
        "TREFLE_API_TOKEN not found in .env"
    )


# ============================================================
# API
# ============================================================

BASE_URL = (
    "https://trefle.io/api/v1"
)

HEADERS = {
    "Accept":
        "application/json"
}


# ============================================================
# SEARCH
# ============================================================

def search_species(
    scientific_name
):

    response = requests.get(
        f"{BASE_URL}/plants/search",
        params={
            "token":
                TREFLE_API_TOKEN,

            "q":
                scientific_name,
        },
        headers=HEADERS,
        timeout=20,
    )

    response.raise_for_status()

    data = response.json()

    results = data.get(
        "data",
        []
    )

    return results


# ============================================================
# DETAILS
# ============================================================

def get_species_details(
    species_id
):

    response = requests.get(
        f"{BASE_URL}/species/{species_id}",
        params={
            "token":
                TREFLE_API_TOKEN,
        },
        headers=HEADERS,
        timeout=20,
    )

    response.raise_for_status()

    return response.json().get(
        "data",
        {}
    )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    query = (
        "Dryopteris filix-mas"
    )

    print(
        "\n================================"
    )

    print(
        "TREFLE TEST"
    )

    print(
        "================================\n"
    )

    print(
        "Query:",
        query
    )


    results = search_species(
        query
    )


    print(
        "\nSearch results:",
        len(results)
    )


    for index, item in enumerate(
        results[:5],
        start=1
    ):

        print(
            f"\n{index}."
        )

        print(
            "ID:",
            item.get(
                "id"
            )
        )

        print(
            "Common name:",
            item.get(
                "common_name"
            )
        )

        print(
            "Scientific name:",
            item.get(
                "scientific_name"
            )
        )

        print(
            "Family:",
            item.get(
                "family"
            )
        )


    if not results:

        raise RuntimeError(
            "No Trefle result found."
        )


    # --------------------------------------------------------
    # BEST EXACT MATCH
    # --------------------------------------------------------

    exact_match = None


    for item in results:

        name = (
            item.get(
                "scientific_name"
            )
            or ""
        )


        if (
            name.strip().lower()
            ==
            query.strip().lower()
        ):

            exact_match = item
            break


    if exact_match is None:

        exact_match = results[0]


    species_id = (
        exact_match.get(
            "id"
        )
    )


    print(
        "\n================================"
    )

    print(
        "SELECTED RESULT"
    )

    print(
        "================================\n"
    )

    print(
        "ID:",
        species_id
    )

    print(
        "Scientific name:",
        exact_match.get(
            "scientific_name"
        )
    )


    details = get_species_details(
        species_id
    )


    print(
        "\n================================"
    )

    print(
        "DETAIL FIELDS"
    )

    print(
        "================================\n"
    )


    fields = [
        "common_name",
        "scientific_name",
        "family",
        "genus",
        "year",
        "author",
        "bibliography",
        "rank",
        "status",
        "edible",
        "edible_part",
        "vegetable",
        "observations",
    ]


    for field in fields:

        print(
            f"{field}:",
            details.get(
                field
            )
        )


    print(
        "\n================================"
    )

    print(
        "GROWTH"
    )

    print(
        "================================\n"
    )


    growth = (
        details.get(
            "growth"
        )
        or {}
    )


    for key, value in growth.items():

        print(
            f"{key}:",
            value
        )


    print(
        "\n================================"
    )

    print(
        "SPECIFICATIONS"
    )

    print(
        "================================\n"
    )


    specifications = (
        details.get(
            "specifications"
        )
        or {}
    )


    for key, value in specifications.items():

        print(
            f"{key}:",
            value
        )


    print(
        "\n================================"
    )

    print(
        "DISTRIBUTION"
    )

    print(
        "================================\n"
    )


    print(
        details.get(
            "distribution"
        )
    )


    print(
        "\n================================"
    )

    print(
        "TREFLE TEST COMPLETE"
    )

    print(
        "================================"
    )
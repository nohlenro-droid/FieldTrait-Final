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

def search_trefle_species(
    scientific_name
):

    if not TREFLE_API_TOKEN:

        return None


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

    results = (
        response.json()
        .get(
            "data",
            []
        )
    )


    if not results:

        return None


    # Exact scientific-name match first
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
            scientific_name.strip().lower()
        ):

            return item


    return None


# ============================================================
# DETAILS
# ============================================================

def get_trefle_details(
    species_id
):

    response = requests.get(
        f"{BASE_URL}/species/{species_id}",
        params={
            "token":
                TREFLE_API_TOKEN
        },
        headers=HEADERS,
        timeout=20,
    )

    response.raise_for_status()

    return (
        response.json()
        .get(
            "data",
            {}
        )
    )


# ============================================================
# NORMALIZED REFERENCE
# ============================================================

def get_trefle_reference(
    scientific_name
):

    try:

        match = search_trefle_species(
            scientific_name
        )


        if not match:

            return {
                "available":
                    False,

                "source":
                    "Trefle",

                "query":
                    scientific_name,
            }


        species_id = (
            match.get(
                "id"
            )
        )


        details = get_trefle_details(
            species_id
        )


        growth = (
            details.get(
                "growth"
            )
            or {}
        )


        specifications = (
            details.get(
                "specifications"
            )
            or {}
        )


        distribution = (
            details.get(
                "distribution"
            )
            or {}
        )


        average_height = (
            specifications
            .get(
                "average_height",
                {}
            )
            .get(
                "cm"
            )
        )


        maximum_height = (
            specifications
            .get(
                "maximum_height",
                {}
            )
            .get(
                "cm"
            )
        )


        return {
            "available":
                True,

            "source":
                "Trefle",

            "source_type":
                "supplementary botanical data",

            "trefle_id":
                species_id,

            "query":
                scientific_name,


            # -----------------------------------------------
            # IDENTITY
            # -----------------------------------------------

            "identity": {
                "common_name":
                    details.get(
                        "common_name"
                    ),

                "scientific_name":
                    details.get(
                        "scientific_name"
                    ),

                "author":
                    details.get(
                        "author"
                    ),

                "status":
                    details.get(
                        "status"
                    ),

                # Keep this only for provenance.
                # Do NOT use it as canonical family.
                "trefle_family":
                    details.get(
                        "family"
                    ),

                "genus":
                    details.get(
                        "genus"
                    ),
            },


            # -----------------------------------------------
            # GROWING CONDITIONS
            # -----------------------------------------------

            "growing_conditions": {
                "ph_minimum":
                    growth.get(
                        "ph_minimum"
                    ),

                "ph_maximum":
                    growth.get(
                        "ph_maximum"
                    ),

                "light_index":
                    growth.get(
                        "light"
                    ),

                "atmospheric_humidity_index":
                    growth.get(
                        "atmospheric_humidity"
                    ),

                "soil_humidity_index":
                    growth.get(
                        "soil_humidity"
                    ),

                "soil_nutriments_index":
                    growth.get(
                        "soil_nutriments"
                    ),

                "soil_salinity_index":
                    growth.get(
                        "soil_salinity"
                    ),

                "soil_texture":
                    growth.get(
                        "soil_texture"
                    ),

                "minimum_temperature":
                    growth.get(
                        "minimum_temperature"
                    ),

                "maximum_temperature":
                    growth.get(
                        "maximum_temperature"
                    ),
            },


            # -----------------------------------------------
            # GROWTH
            # -----------------------------------------------

            "growth_and_care": {
                "average_height_cm":
                    average_height,

                "maximum_height_cm":
                    maximum_height,

                "growth_months":
                    growth.get(
                        "growth_months"
                    ),

                "bloom_months":
                    growth.get(
                        "bloom_months"
                    ),

                "fruit_months":
                    growth.get(
                        "fruit_months"
                    ),

                "biological_type":
                    specifications.get(
                        "biological_type"
                    ),

                "growth_habit":
                    specifications.get(
                        "growth_habit"
                    ),

                "growth_rate":
                    specifications.get(
                        "growth_rate"
                    ),
            },


            # -----------------------------------------------
            # ECOLOGY
            # -----------------------------------------------

            "ecology": {
                "toxicity":
                    specifications.get(
                        "toxicity"
                    ),

                "edible":
                    details.get(
                        "edible"
                    ),

                "edible_part":
                    details.get(
                        "edible_part"
                    ),
            },


            # -----------------------------------------------
            # DISTRIBUTION
            # -----------------------------------------------

            "distribution": {
                "native":
                    distribution.get(
                        "native"
                    ),

                "introduced":
                    distribution.get(
                        "introduced"
                    ),

                "observation_summary":
                    details.get(
                        "observations"
                    ),
            },
        }


    except Exception as error:

        return {
            "available":
                False,

            "source":
                "Trefle",

            "query":
                scientific_name,

            "error":
                str(error),
        }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    query = (
        "Dryopteris filix-mas"
    )


    result = get_trefle_reference(
        query
    )


    print(
        "\n================================"
    )

    print(
        "NORMALIZED TREFLE REFERENCE"
    )

    print(
        "================================\n"
    )


    print(
        "Available:",
        result.get(
            "available"
        )
    )


    if result.get(
        "available"
    ):

        print(
            "\nIdentity:"
        )

        print(
            result.get(
                "identity"
            )
        )


        print(
            "\nGrowing conditions:"
        )

        print(
            result.get(
                "growing_conditions"
            )
        )


        print(
            "\nGrowth and care:"
        )

        print(
            result.get(
                "growth_and_care"
            )
        )


        print(
            "\nEcology:"
        )

        print(
            result.get(
                "ecology"
            )
        )


        print(
            "\nNative regions:"
        )

        native = (
            result
            .get(
                "distribution",
                {}
            )
            .get(
                "native"
            )
        )


        if native:

            print(
                f"{len(native)} regions"
            )

            print(
                native[:10],
                "..."
            )
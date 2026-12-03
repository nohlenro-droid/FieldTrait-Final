from pathlib import Path
import os

import requests
from dotenv import load_dotenv


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)

API_KEY = os.getenv(
    "PERENUAL_API_KEY"
)


BASE_URL = (
    "https://perenual.com/api/v2"
)


# ============================================================
# HELPERS
# ============================================================

def clean_value(value):

    if value in [
        None,
        "",
        [],
        {}
    ]:
        return None

    return value


def normalize_scientific_name(value):

    if isinstance(
        value,
        list
    ):

        if not value:
            return None

        return str(
            value[0]
        )

    if value is None:
        return None

    return str(
        value
    )


def format_dimensions(
    dimensions
):

    if not dimensions:
        return None

    first = dimensions[0]

    minimum = first.get(
        "min_value"
    )

    maximum = first.get(
        "max_value"
    )

    unit = first.get(
        "unit"
    )

    if (
        minimum is None
        and maximum is None
    ):
        return None

    if (
        minimum is not None
        and maximum is not None
    ):

        if minimum == maximum:

            return (
                f"{minimum} {unit}"
            )

        return (
            f"{minimum}–{maximum} {unit}"
        )

    value = (
        minimum
        if minimum is not None
        else maximum
    )

    return (
        f"{value} {unit}"
    )


# ============================================================
# DERIVED INFORMATION
# ============================================================

def derive_garden_use(
    details
):

    description = str(
        details.get(
            "description",
            ""
        )
    ).lower()


    garden_terms = [
        "garden",
        "landscape",
        "garden beds",
        "backdrop",
        "ornamental"
    ]


    if any(
        term in description
        for term in garden_terms
    ):

        return {
            "label":
                "Suitable for garden / ornamental use",

            "explanation":
                (
                    "The reference description "
                    "presents this species as a "
                    "plant used in gardens or "
                    "landscapes."
                ),

            "derived":
                True
        }


    return {
        "label":
            "No explicit garden use identified",

        "explanation":
            (
                "The available reference description "
                "does not explicitly identify a "
                "garden or ornamental role."
            ),

        "derived":
            True
    }


def derive_management_guidance(
    details
):

    plant_type = str(
        details.get(
            "type",
            ""
        )
    ).lower()


    propagation = [
        str(item).lower()
        for item in (
            details.get(
                "propagation"
            )
            or []
        )
    ]


    invasive = bool(
        details.get(
            "invasive",
            False
        )
    )


    guidance = []


    if invasive:

        guidance.append(
            (
                "The reference database flags this "
                "species as invasive. Avoid allowing "
                "it to spread beyond the intended "
                "growing area and check local control "
                "recommendations."
            )
        )

    else:

        guidance.append(
            (
                "The reference database does not "
                "flag this species as invasive."
            )
        )


    if plant_type == "fern":

        guidance.append(
            (
                "If the plant is unwanted, remove "
                "the crown and as much of the "
                "underground root/rhizome system "
                "as practical."
            )
        )


    if any(
        "spore" in method
        for method in propagation
    ):

        guidance.append(
            (
                "Because spore propagation is listed, "
                "removing mature fertile fronds before "
                "spore release can help reduce further "
                "spread."
            )
        )


    if any(
        "division" in method
        for method in propagation
    ):

        guidance.append(
            (
                "Because division is a listed "
                "propagation method, inspect the area "
                "for remaining crowns or root sections "
                "and remove regrowth if it appears."
            )
        )


    guidance.append(
        (
            "Monitor the area after removal because "
            "regrowth can occur from material left "
            "in the soil."
        )
    )


    return {
        "title":
            "If unwanted",

        "steps":
            guidance,

        "derived":
            True,

        "note":
            (
                "General management guidance derived "
                "from the species type and propagation "
                "information. It is not a direct field "
                "returned by Perenual."
            )
    }


# ============================================================
# SEARCH
# ============================================================

def search_species(
    scientific_name
):

    if not API_KEY:

        raise RuntimeError(
            "PERENUAL_API_KEY is missing."
        )


    response = requests.get(
        f"{BASE_URL}/species-list",
        params={
            "key":
                API_KEY,

            "q":
                scientific_name
        },
        timeout=20
    )


    response.raise_for_status()


    data = response.json().get(
        "data",
        []
    )


    if not data:

        return None


    requested = (
        scientific_name
        .strip()
        .lower()
    )


    # Prefer exact scientific-name match
    for plant in data:

        candidate_names = (
            plant.get(
                "scientific_name"
            )
            or []
        )


        if isinstance(
            candidate_names,
            str
        ):

            candidate_names = [
                candidate_names
            ]


        for candidate in (
            candidate_names
        ):

            if (
                str(candidate)
                .strip()
                .lower()
                == requested
            ):

                return plant


    # Otherwise use first search result
    return data[0]


# ============================================================
# DETAILS
# ============================================================

def get_species_details(
    plant_id
):

    response = requests.get(
        (
            f"{BASE_URL}/species/details/"
            f"{plant_id}"
        ),
        params={
            "key":
                API_KEY
        },
        timeout=20
    )


    response.raise_for_status()

    return response.json()


# ============================================================
# COMPLETE REFERENCE PROFILE
# ============================================================

def get_plant_reference(
    scientific_name
):

    search_result = search_species(
        scientific_name
    )


    if search_result is None:

        return {
            "available":
                False,

            "source":
                "Perenual",

            "query":
                scientific_name
        }


    plant_id = search_result[
        "id"
    ]


    details = get_species_details(
        plant_id
    )


    profile = {

        "available":
            True,

        "source":
            "Perenual",

        "source_type":
            "botanical reference data",

        "perenual_id":
            plant_id,

        "query":
            scientific_name,


        # ----------------------------------------------------
        # IDENTITY
        # ----------------------------------------------------

        "identity": {

            "common_name":
                clean_value(
                    details.get(
                        "common_name"
                    )
                ),

            "scientific_name":
                normalize_scientific_name(
                    details.get(
                        "scientific_name"
                    )
                ),

            "family":
                clean_value(
                    details.get(
                        "family"
                    )
                ),

            "genus":
                clean_value(
                    details.get(
                        "genus"
                    )
                ),

            "type":
                clean_value(
                    details.get(
                        "type"
                    )
                ),

            "cycle":
                clean_value(
                    details.get(
                        "cycle"
                    )
                ),

            "origin":
                clean_value(
                    details.get(
                        "origin"
                    )
                )
        },


        # ----------------------------------------------------
        # GROWING CONDITIONS
        # ----------------------------------------------------

        "growing_conditions": {

            "sunlight":
                clean_value(
                    details.get(
                        "sunlight"
                    )
                ),

            "watering":
                clean_value(
                    details.get(
                        "watering"
                    )
                ),

            "watering_benchmark":
                clean_value(
                    details.get(
                        "watering_general_benchmark"
                    )
                ),

            "soil":
                clean_value(
                    details.get(
                        "soil"
                    )
                ),

            "hardiness":
                clean_value(
                    details.get(
                        "hardiness"
                    )
                ),

            "drought_tolerant":
                details.get(
                    "drought_tolerant"
                ),

            "indoor":
                details.get(
                    "indoor"
                )
        },


        # ----------------------------------------------------
        # GROWTH / CARE
        # ----------------------------------------------------

        "growth_and_care": {

            "size":
                format_dimensions(
                    details.get(
                        "dimensions"
                    )
                ),

            "growth_rate":
                clean_value(
                    details.get(
                        "growth_rate"
                    )
                ),

            "maintenance":
                clean_value(
                    details.get(
                        "maintenance"
                    )
                ),

            "care_level":
                clean_value(
                    details.get(
                        "care_level"
                    )
                ),

            "pruning_month":
                clean_value(
                    details.get(
                        "pruning_month"
                    )
                ),

            "propagation":
                clean_value(
                    details.get(
                        "propagation"
                    )
                )
        },


        # ----------------------------------------------------
        # SAFETY / ECOLOGY
        # ----------------------------------------------------

        "ecology": {

            "invasive":
                details.get(
                    "invasive"
                ),

            "poisonous_to_humans":
                details.get(
                    "poisonous_to_humans"
                ),

            "poisonous_to_pets":
                details.get(
                    "poisonous_to_pets"
                ),

            "flowers":
                details.get(
                    "flowers"
                ),

            "flowering_season":
                clean_value(
                    details.get(
                        "flowering_season"
                    )
                )
        },


        # ----------------------------------------------------
        # DESCRIPTION
        # ----------------------------------------------------

        "description":
            clean_value(
                details.get(
                    "description"
                )
            ),


        # ----------------------------------------------------
        # DERIVED APP GUIDANCE
        # ----------------------------------------------------

        "garden_use":
            derive_garden_use(
                details
            ),

        "management":
            derive_management_guidance(
                details
            )
    }


    return profile


# ============================================================
# LOCAL TEST
# ============================================================

if __name__ == "__main__":

    species = (
        "Dryopteris filix-mas"
    )


    result = get_plant_reference(
        species
    )


    print(
        "\n================================"
    )

    print(
        "FIELDTRAIT REFERENCE PROFILE"
    )

    print(
        "================================\n"
    )


    print(
        "Query:",
        species
    )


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
        "\nGarden use:"
    )

    print(
        result.get(
            "garden_use"
        )
    )


    print(
        "\nManagement:"
    )

    print(
        result.get(
            "management"
        )
    )
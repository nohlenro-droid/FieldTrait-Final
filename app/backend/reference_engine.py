from copy import deepcopy

try:
    from .candidate_reference import get_candidate_preview
    from .plant_reference import get_plant_reference
    from .trefle_reference import get_trefle_reference

    from .reference_cache import (
        get_cached_reference,
        save_reference,
    )

except ImportError:
    from candidate_reference import get_candidate_preview
    from plant_reference import get_plant_reference
    from trefle_reference import get_trefle_reference

    from reference_cache import (
        get_cached_reference,
        save_reference,
    )


# ============================================================
# CONFIG
# ============================================================

MERGE_VERSION = 1


# ============================================================
# HELPERS
# ============================================================

def first_value(
    *values
):

    for value in values:

        if value is not None:

            if isinstance(
                value,
                str
            ):

                if value.strip():
                    return value

            else:
                return value

    return None


def ensure_dict(
    parent,
    key
):

    value = parent.get(
        key
    )

    if not isinstance(
        value,
        dict
    ):

        value = {}

        parent[
            key
        ] = value

    return value


# ============================================================
# BASIC REFERENCE STRUCTURE
# ============================================================

def build_basic_reference(
    scientific_name,
    candidate,
):

    return {
        "available":
            True,

        "reference_level":
            "basic",

        "identity": {
            "common_name":
                candidate.get(
                    "common_name"
                ),

            "scientific_name":
                candidate.get(
                    "scientific_name"
                )
                or
                scientific_name,

            "family":
                candidate.get(
                    "family"
                ),

            "genus":
                candidate.get(
                    "genus"
                ),

            "type":
                None,

            "cycle":
                None,

            "origin":
                None,
        },

        "growing_conditions": {
            "sunlight":
                None,

            "watering":
                None,

            "watering_benchmark":
                None,

            "soil":
                None,

            "hardiness":
                None,

            "drought_tolerant":
                None,

            "indoor":
                None,
        },

        "growth_and_care": {
            "size":
                None,

            "growth_rate":
                None,

            "maintenance":
                None,

            "care_level":
                None,

            "pruning_month":
                None,

            "propagation":
                None,
        },

        "ecology": {
            "invasive":
                None,

            "poisonous_to_humans":
                None,

            "poisonous_to_pets":
                None,

            "flowers":
                None,

            "flowering_season":
                None,
        },

        "description":
            candidate.get(
                "wikipedia_description"
            ),

        "garden_use": {
            "label":
                None,

            "explanation":
                None,

            "derived":
                False,
        },

        "management": {
            "title":
                None,

            "steps":
                [],

            "derived":
                False,

            "note":
                None,
        },
    }


# ============================================================
# MERGE
# ============================================================

def merge_references(
    scientific_name,
    candidate,
    perenual,
    trefle,
):

    # --------------------------------------------------------
    # START WITH PERENUAL WHEN AVAILABLE
    # --------------------------------------------------------

    if (
        perenual
        and
        perenual.get(
            "available"
        )
    ):

        merged = deepcopy(
            perenual
        )

    else:

        merged = build_basic_reference(
            scientific_name,
            candidate,
        )


    # --------------------------------------------------------
    # ENSURE EXPECTED SECTIONS EXIST
    # --------------------------------------------------------

    identity = ensure_dict(
        merged,
        "identity"
    )

    growing = ensure_dict(
        merged,
        "growing_conditions"
    )

    care = ensure_dict(
        merged,
        "growth_and_care"
    )

    ecology = ensure_dict(
        merged,
        "ecology"
    )


    # ========================================================
    # CANONICAL TAXONOMY
    #
    # GBIF / candidate_reference has priority.
    # Trefle taxonomy is kept only as provenance.
    # ========================================================

    identity[
        "scientific_name"
    ] = first_value(
        candidate.get(
            "scientific_name"
        ),
        identity.get(
            "scientific_name"
        ),
        scientific_name,
    )


    identity[
        "family"
    ] = first_value(
        candidate.get(
            "family"
        ),
        identity.get(
            "family"
        ),
    )


    identity[
        "genus"
    ] = first_value(
        candidate.get(
            "genus"
        ),
        identity.get(
            "genus"
        ),
    )


    identity[
        "common_name"
    ] = first_value(
        candidate.get(
            "common_name"
        ),
        identity.get(
            "common_name"
        ),
        (
            trefle
            .get(
                "identity",
                {}
            )
            .get(
                "common_name"
            )
            if trefle
            else None
        ),
    )


    # ========================================================
    # TREFLE SUPPLEMENT
    # ========================================================

    trefle_available = bool(
        trefle
        and
        trefle.get(
            "available"
        )
    )


    if trefle_available:

        trefle_identity = (
            trefle.get(
                "identity",
                {}
            )
        )

        trefle_growing = (
            trefle.get(
                "growing_conditions",
                {}
            )
        )

        trefle_care = (
            trefle.get(
                "growth_and_care",
                {}
            )
        )

        trefle_ecology = (
            trefle.get(
                "ecology",
                {}
            )
        )

        trefle_distribution = (
            trefle.get(
                "distribution",
                {}
            )
        )


        # ----------------------------------------------------
        # IDENTITY SUPPLEMENT
        # ----------------------------------------------------

        identity[
            "author"
        ] = first_value(
            identity.get(
                "author"
            ),
            trefle_identity.get(
                "author"
            ),
        )


        identity[
            "taxonomic_status"
        ] = first_value(
            identity.get(
                "taxonomic_status"
            ),
            trefle_identity.get(
                "status"
            ),
        )


        # Keep Trefle family only for audit/provenance.
        identity[
            "trefle_reported_family"
        ] = trefle_identity.get(
            "trefle_family"
        )


        # ----------------------------------------------------
        # pH
        # ----------------------------------------------------

        ph_min = trefle_growing.get(
            "ph_minimum"
        )

        ph_max = trefle_growing.get(
            "ph_maximum"
        )


        if (
            ph_min is not None
            or
            ph_max is not None
        ):

            growing[
                "soil_ph"
            ] = {
                "min":
                    ph_min,

                "max":
                    ph_max,

                "source":
                    "Trefle",
            }


        # ----------------------------------------------------
        # RAW ECOLOGICAL INDICES
        #
        # We deliberately do NOT translate these yet.
        # ----------------------------------------------------

        growing[
            "trefle_indices"
        ] = {
            "light":
                trefle_growing.get(
                    "light_index"
                ),

            "atmospheric_humidity":
                trefle_growing.get(
                    "atmospheric_humidity_index"
                ),

            "soil_humidity":
                trefle_growing.get(
                    "soil_humidity_index"
                ),

            "soil_nutriments":
                trefle_growing.get(
                    "soil_nutriments_index"
                ),

            "soil_salinity":
                trefle_growing.get(
                    "soil_salinity_index"
                ),
        }


        # ----------------------------------------------------
        # HEIGHT
        # ----------------------------------------------------

        care[
            "average_height_cm"
        ] = trefle_care.get(
            "average_height_cm"
        )


        care[
            "maximum_height_cm"
        ] = trefle_care.get(
            "maximum_height_cm"
        )


        # ----------------------------------------------------
        # PHENOLOGY
        # ----------------------------------------------------

        care[
            "growth_months"
        ] = trefle_care.get(
            "growth_months"
        )


        care[
            "bloom_months"
        ] = trefle_care.get(
            "bloom_months"
        )


        care[
            "fruit_months"
        ] = trefle_care.get(
            "fruit_months"
        )


        # ----------------------------------------------------
        # PLANT FORM
        # ----------------------------------------------------

        care[
            "biological_type"
        ] = trefle_care.get(
            "biological_type"
        )


        care[
            "growth_habit"
        ] = trefle_care.get(
            "growth_habit"
        )


        # Use Trefle growth rate only if Perenual
        # does not already provide one.
        care[
            "growth_rate"
        ] = first_value(
            care.get(
                "growth_rate"
            ),
            trefle_care.get(
                "growth_rate"
            ),
        )


        # ----------------------------------------------------
        # ECOLOGY
        # ----------------------------------------------------

        ecology[
            "edible"
        ] = trefle_ecology.get(
            "edible"
        )


        ecology[
            "edible_part"
        ] = trefle_ecology.get(
            "edible_part"
        )


        ecology[
            "trefle_toxicity"
        ] = trefle_ecology.get(
            "toxicity"
        )


        # ----------------------------------------------------
        # DISTRIBUTION
        # ----------------------------------------------------

        merged[
            "distribution"
        ] = {
            "native":
                trefle_distribution.get(
                    "native"
                ),

            "introduced":
                trefle_distribution.get(
                    "introduced"
                ),

            "observation_summary":
                trefle_distribution.get(
                    "observation_summary"
                ),

            "source":
                "Trefle",
        }


    # ========================================================
    # METADATA / PROVENANCE
    # ========================================================

    merged[
        "available"
    ] = True


    merged[
        "merge_version"
    ] = MERGE_VERSION


    merged[
        "reference_level"
    ] = (
        "detailed_merged"
        if (
            perenual
            and
            perenual.get(
                "available"
            )
            and
            trefle_available
        )
        else (
            "detailed"
            if (
                perenual
                and
                perenual.get(
                    "available"
                )
            )
            else (
                "supplementary"
                if trefle_available
                else "basic"
            )
        )
    )


    merged[
        "provenance"
    ] = {
        "canonical_taxonomy":
            "GBIF",

        "reference_image":
            candidate.get(
                "image_source"
            ),

        "perenual":
            bool(
                perenual
                and
                perenual.get(
                    "available"
                )
            ),

        "trefle":
            trefle_available,

        "wikipedia":
            bool(
                candidate.get(
                    "wikipedia_title"
                )
                or
                candidate.get(
                    "wikipedia_description"
                )
            ),
    }


    return merged


# ============================================================
# COMPLETE REFERENCE ENGINE
# ============================================================

def get_merged_reference(
    scientific_name
):

    scientific_name = (
        scientific_name.strip()
    )


    # --------------------------------------------------------
    # 1. CANONICAL / VISUAL REFERENCE
    # --------------------------------------------------------

    candidate = get_candidate_preview(
        scientific_name
    )


    # --------------------------------------------------------
    # 2. CHECK PERSISTENT CACHE
    # --------------------------------------------------------

    cached_entry = get_cached_reference(
        scientific_name
    )


    cached_reference = None


    if cached_entry:

        cached_reference = (
            cached_entry.get(
                "plant_reference"
            )
        )


        # Already upgraded to current merge version:
        # no external detail APIs needed.
        if (
            cached_reference
            and
            cached_reference.get(
                "merge_version"
            )
            == MERGE_VERSION
        ):

            return {
                "scientific_name":
                    scientific_name,

                "reference_status":
                    "cached_merged",

                "reference_cache":
                    True,

                "plant_reference":
                    cached_reference,

                "candidate_reference":
                    candidate,
            }


    # --------------------------------------------------------
    # 3. PERENUAL
    #
    # Existing old cache entry can be used as our
    # Perenual base, so we do not call the API again.
    # --------------------------------------------------------

    perenual = None
    perenual_error = None


    if (
        cached_reference
        and
        cached_reference.get(
            "available"
        )
    ):

        perenual = deepcopy(
            cached_reference
        )

    else:

        try:

            perenual = get_plant_reference(
                scientific_name
            )

        except Exception as error:

            perenual_error = str(
                error
            )


    # --------------------------------------------------------
    # 4. TREFLE
    # --------------------------------------------------------

    trefle = get_trefle_reference(
        scientific_name
    )


    # --------------------------------------------------------
    # 5. MERGE
    # --------------------------------------------------------

    merged = merge_references(
        scientific_name,
        candidate,
        perenual,
        trefle,
    )


    # --------------------------------------------------------
    # 6. CACHE COMPLETE MERGED RESULT
    #
    # Only permanently cache if Perenual was available.
    # This avoids permanently storing a temporary
    # rate-limit fallback as the final record.
    # --------------------------------------------------------

    saved_to_cache = False


    if (
        perenual
        and
        perenual.get(
            "available"
        )
    ):

        saved_to_cache = save_reference(
            scientific_name,
            merged,
            source=(
                "FieldTrait merged reference: "
                "GBIF + Perenual + Trefle + Wikimedia"
            ),
        )


    return {
        "scientific_name":
            scientific_name,

        "reference_status":
            merged.get(
                "reference_level"
            ),

        "reference_cache":
            False,

        "saved_to_cache":
            saved_to_cache,

        "perenual_error":
            perenual_error,

        "plant_reference":
            merged,

        "candidate_reference":
            candidate,
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    query = (
        "Dryopteris filix-mas"
    )


    result = get_merged_reference(
        query
    )


    reference = (
        result[
            "plant_reference"
        ]
    )


    print(
        "\n================================"
    )

    print(
        "FIELDTRAIT MERGED REFERENCE"
    )

    print(
        "================================\n"
    )


    print(
        "Reference status:",
        result.get(
            "reference_status"
        )
    )

    print(
        "Loaded from cache:",
        result.get(
            "reference_cache"
        )
    )

    print(
        "Saved to cache:",
        result.get(
            "saved_to_cache"
        )
    )


    print(
        "\nCanonical identity:"
    )

    print(
        reference.get(
            "identity"
        )
    )


    print(
        "\nGrowing conditions:"
    )

    print(
        reference.get(
            "growing_conditions"
        )
    )


    print(
        "\nGrowth and care:"
    )

    print(
        reference.get(
            "growth_and_care"
        )
    )


    print(
        "\nDistribution summary:"
    )

    distribution = (
        reference.get(
            "distribution",
            {}
        )
    )


    native = (
        distribution.get(
            "native"
        )
        or []
    )


    introduced = (
        distribution.get(
            "introduced"
        )
        or []
    )


    print(
        "Native regions:",
        len(native)
    )

    print(
        "Introduced regions:",
        len(introduced)
    )


    print(
        "\nProvenance:"
    )

    print(
        reference.get(
            "provenance"
        )
    )
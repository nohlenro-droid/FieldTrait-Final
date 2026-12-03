from pathlib import Path
import sys

import requests

try:
    from .personal_memory import (
        initialize_database,
        get_species_by_scientific_name,
        get_species_by_gbif_key,
    )

except ImportError:
    from personal_memory import (
        initialize_database,
        get_species_by_scientific_name,
        get_species_by_gbif_key,
    )


# ============================================================
# GBIF
# ============================================================

GBIF_BASE = (
    "https://api.gbif.org/v1"
)

TIMEOUT = 30


# ============================================================
# HELPERS
# ============================================================

def clean_text(
    value
):

    if value is None:
        return None

    value = str(
        value
    ).strip()

    return (
        value
        if value
        else None
    )


def normalized_text(
    value
):

    value = clean_text(
        value
    )

    if value is None:
        return None

    return value.casefold()


def is_plant(
    data
):

    kingdom = normalized_text(
        data.get(
            "kingdom"
        )
    )

    return (
        kingdom == "plantae"
    )


def get_vernacular_names(
    usage_key
):

    if usage_key is None:
        return []


    try:

        response = requests.get(
            (
                f"{GBIF_BASE}"
                f"/species/{usage_key}"
                "/vernacularNames"
            ),
            timeout=TIMEOUT,
        )

        response.raise_for_status()

        data = response.json()

    except Exception:

        return []


    names = []


    for item in data.get(
        "results",
        []
    ):

        name = clean_text(
            item.get(
                "vernacularName"
            )
        )

        if (
            name
            and
            name.casefold()
            not in {
                existing.casefold()
                for existing in names
            }
        ):

            names.append(
                name
            )


    return names


# ============================================================
# CANONICAL GBIF RECORD
# ============================================================

def get_usage(
    usage_key
):

    response = requests.get(
        (
            f"{GBIF_BASE}"
            f"/species/{usage_key}"
        ),
        timeout=TIMEOUT,
    )

    response.raise_for_status()

    return response.json()


def canonicalize_usage(
    usage_key
):

    usage = get_usage(
        usage_key
    )


    # --------------------------------------------------------
    # IF SYNONYM -> FOLLOW ACCEPTED TAXON
    # --------------------------------------------------------

    accepted_key = (
        usage.get(
            "acceptedKey"
        )
        or
        usage.get(
            "acceptedUsageKey"
        )
    )


    taxonomic_status = (
        usage.get(
            "taxonomicStatus"
        )
        or
        usage.get(
            "status"
        )
    )


    if (
        accepted_key
        and
        str(
            accepted_key
        )
        !=
        str(
            usage_key
        )
    ):

        accepted_usage = get_usage(
            accepted_key
        )

    else:

        accepted_usage = usage
        accepted_key = usage_key


    scientific_name = (
        accepted_usage.get(
            "canonicalName"
        )
        or
        accepted_usage.get(
            "scientificName"
        )
    )


    full_scientific_name = (
        accepted_usage.get(
            "scientificName"
        )
        or
        scientific_name
    )


    common_names = (
        get_vernacular_names(
            accepted_key
        )
    )


    return {
        "gbif_key":
            accepted_key,

        "scientific_name":
            clean_text(
                scientific_name
            ),

        "full_scientific_name":
            clean_text(
                full_scientific_name
            ),

        "common_name":
            (
                common_names[0]
                if common_names
                else None
            ),

        "common_names":
            common_names,

        "family":
            clean_text(
                accepted_usage.get(
                    "family"
                )
            ),

        "genus":
            clean_text(
                accepted_usage.get(
                    "genus"
                )
            ),

        "kingdom":
            clean_text(
                accepted_usage.get(
                    "kingdom"
                )
            ),

        "rank":
            clean_text(
                accepted_usage.get(
                    "rank"
                )
            ),

        "taxonomic_status":
            clean_text(
                accepted_usage.get(
                    "taxonomicStatus"
                )
                or
                accepted_usage.get(
                    "status"
                )
            ),

        "matched_original_key":
            usage_key,

        "matched_original_status":
            clean_text(
                taxonomic_status
            ),
    }


# ============================================================
# SCIENTIFIC NAME MATCH
# ============================================================

def scientific_name_match(
    query
):

    try:

        response = requests.get(
            (
                f"{GBIF_BASE}"
                "/species/match"
            ),
            params={
                "name":
                    query,

                "kingdom":
                    "Plantae",

                "verbose":
                    "true",
            },
            timeout=TIMEOUT,
        )

        response.raise_for_status()

        data = response.json()

    except Exception as error:

        return {
            "available":
                False,

            "error":
                str(error),
        }


    match_type = (
        data.get(
            "matchType"
        )
        or
        ""
    )


    usage_key = (
        data.get(
            "usageKey"
        )
    )


    confidence = (
        data.get(
            "confidence"
        )
    )


    rank = (
        data.get(
            "rank"
        )
    )


    if (
        not usage_key
        or
        str(
            match_type
        ).upper()
        == "NONE"
    ):

        return {
            "available":
                True,

            "matched":
                False,
        }


    # Do not silently accept genus/family-level matches.
    if (
        str(
            rank
        ).upper()
        != "SPECIES"
    ):

        return {
            "available":
                True,

            "matched":
                False,

            "rejected_reason":
                (
                    "GBIF match was not "
                    "at species level."
                ),

            "rank":
                rank,

            "confidence":
                confidence,
        }


    # Fuzzy weak matches should not become automatic identities.
    if (
        confidence is not None
        and
        confidence < 80
    ):

        return {
            "available":
                True,

            "matched":
                False,

            "rejected_reason":
                (
                    "GBIF scientific-name "
                    "match confidence was low."
                ),

            "confidence":
                confidence,
        }


    try:

        canonical = (
            canonicalize_usage(
                usage_key
            )
        )

    except Exception as error:

        return {
            "available":
                False,

            "error":
                str(error),
        }


    return {
        "available":
            True,

        "matched":
            True,

        "match_type":
            match_type,

        "confidence":
            confidence,

        "candidate":
            canonical,
    }


# ============================================================
# COMMON / VERNACULAR NAME SEARCH
# ============================================================

def vernacular_name_search(
    query,
    limit=10,
):

    try:

        response = requests.get(
            (
                f"{GBIF_BASE}"
                "/species/search"
            ),
            params={
                "q":
                    query,

                "qField":
                    "VERNACULAR",

                "rank":
                    "SPECIES",

                "limit":
                    limit,
            },
            timeout=TIMEOUT,
        )

        response.raise_for_status()

        data = response.json()

    except Exception as error:

        return {
            "available":
                False,

            "error":
                str(error),

            "candidates":
                [],
        }


    candidates = []

    seen_keys = set()


    for result in data.get(
        "results",
        []
    ):

        if not is_plant(
            result
        ):

            continue


        usage_key = (
            result.get(
                "nubKey"
            )
            or
            result.get(
                "key"
            )
        )


        if usage_key is None:

            continue


        try:

            canonical = (
                canonicalize_usage(
                    usage_key
                )
            )

        except Exception:

            continue


        canonical_key = (
            canonical.get(
                "gbif_key"
            )
        )


        if canonical_key in seen_keys:

            continue


        common_names = (
            canonical.get(
                "common_names"
            )
            or []
        )


        exact_common_name_match = any(
            normalized_text(
                name
            )
            ==
            normalized_text(
                query
            )
            for name in common_names
        )


        canonical[
            "exact_common_name_match"
        ] = exact_common_name_match


        seen_keys.add(
            canonical_key
        )


        candidates.append(
            canonical
        )


    # Exact common-name matches first.
    candidates.sort(
        key=lambda item: (
            not item.get(
                "exact_common_name_match"
            ),
            item.get(
                "scientific_name"
            )
            or "",
        )
    )


    return {
        "available":
            True,

        "candidates":
            candidates,
    }


# ============================================================
# LOCAL MEMORY CHECK
# ============================================================

def add_local_memory_status(
    candidate
):

    local = None


    gbif_key = candidate.get(
        "gbif_key"
    )


    if gbif_key is not None:

        local = (
            get_species_by_gbif_key(
                gbif_key
            )
        )


    if local is None:

        scientific_name = (
            candidate.get(
                "scientific_name"
            )
        )


        if scientific_name:

            local = (
                get_species_by_scientific_name(
                    scientific_name
                )
            )


    candidate[
        "already_in_personal_memory"
    ] = (
        local is not None
    )


    candidate[
        "local_species_id"
    ] = (
        local.get(
            "id"
        )
        if local
        else None
    )


    return candidate


# ============================================================
# RESOLVE USER INPUT
# ============================================================

def resolve_identity(
    query
):

    query = clean_text(
        query
    )


    if not query:

        return {
            "query":
                query,

            "status":
                "invalid",

            "message":
                "A plant name is required.",

            "candidates":
                [],
        }


    initialize_database()


    # --------------------------------------------------------
    # 1. SCIENTIFIC NAME MATCH
    # --------------------------------------------------------

    scientific = (
        scientific_name_match(
            query
        )
    )


    candidates = []

    seen_keys = set()


    if scientific.get(
        "matched"
    ):

        candidate = scientific[
            "candidate"
        ]


        candidate[
            "match_reason"
        ] = "scientific_name"


        candidate[
            "gbif_match_confidence"
        ] = scientific.get(
            "confidence"
        )


        candidate = (
            add_local_memory_status(
                candidate
            )
        )


        candidates.append(
            candidate
        )


        seen_keys.add(
            candidate.get(
                "gbif_key"
            )
        )


    # --------------------------------------------------------
    # 2. COMMON NAME SEARCH
    # --------------------------------------------------------

    vernacular = (
        vernacular_name_search(
            query
        )
    )


    for candidate in vernacular.get(
        "candidates",
        []
    ):

        gbif_key = (
            candidate.get(
                "gbif_key"
            )
        )


        if gbif_key in seen_keys:

            continue


        candidate[
            "match_reason"
        ] = (
            "exact_common_name"
            if candidate.get(
                "exact_common_name_match"
            )
            else "common_name_search"
        )


        candidate = (
            add_local_memory_status(
                candidate
            )
        )


        candidates.append(
            candidate
        )


        seen_keys.add(
            gbif_key
        )


    # --------------------------------------------------------
    # RESULT STATUS
    # --------------------------------------------------------

    if len(
        candidates
    ) == 0:

        status = (
            "unresolved"
        )

        message = (
            "No reliable GBIF species "
            "identity was found."
        )


    elif len(
        candidates
    ) == 1:

        status = (
            "single_candidate"
        )

        message = (
            "One canonical GBIF "
            "species candidate was found."
        )


    else:

        status = (
            "multiple_candidates"
        )

        message = (
            "Multiple possible canonical "
            "species were found. "
            "User confirmation is required."
        )


    return {
        "query":
            query,

        "status":
            status,

        "message":
            message,

        "candidate_count":
            len(
                candidates
            ),

        "candidates":
            candidates,
    }


# ============================================================
# PRINT
# ============================================================

def print_resolution(
    result
):

    print(
        "\n================================"
    )

    print(
        "FIELDTRAIT IDENTITY RESOLUTION"
    )

    print(
        "================================\n"
    )


    print(
        "Query:",
        result.get(
            "query"
        )
    )

    print(
        "Status:",
        result.get(
            "status"
        )
    )

    print(
        "Message:",
        result.get(
            "message"
        )
    )

    print(
        "Candidates:",
        result.get(
            "candidate_count",
            0
        )
    )


    for index, candidate in enumerate(
        result.get(
            "candidates",
            []
        ),
        start=1,
    ):

        print(
            "\n--------------------------------"
        )

        print(
            f"Candidate {index}"
        )

        print(
            "--------------------------------"
        )

        print(
            "Scientific name:",
            candidate.get(
                "scientific_name"
            )
        )

        print(
            "Common name:",
            candidate.get(
                "common_name"
            )
        )

        print(
            "Family:",
            candidate.get(
                "family"
            )
        )

        print(
            "Genus:",
            candidate.get(
                "genus"
            )
        )

        print(
            "GBIF key:",
            candidate.get(
                "gbif_key"
            )
        )

        print(
            "Status:",
            candidate.get(
                "taxonomic_status"
            )
        )

        print(
            "Match reason:",
            candidate.get(
                "match_reason"
            )
        )

        print(
            "Already in personal memory:",
            candidate.get(
                "already_in_personal_memory"
            )
        )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    if len(
        sys.argv
    ) > 1:

        queries = [
            " ".join(
                sys.argv[1:]
            )
        ]

    else:

        queries = [
            "Dryopteris filix-mas",
            "Lucky bamboo",
            "FieldTrait imaginary plant xyz",
        ]


    for query in queries:

        result = (
            resolve_identity(
                query
            )
        )

        print_resolution(
            result
        )
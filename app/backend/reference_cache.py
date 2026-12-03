import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


# ============================================================
# PATHS
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parent

CACHE_DIR = (
    BACKEND_DIR
    / "cache"
)

CACHE_FILE = (
    CACHE_DIR
    / "plant_reference_cache.json"
)

CACHE_VERSION = 1


# ============================================================
# THREAD SAFETY
# ============================================================

_cache_lock = Lock()


# ============================================================
# HELPERS
# ============================================================

def normalize_cache_key(
    scientific_name
):

    return (
        scientific_name
        .strip()
        .lower()
    )


def empty_cache():

    return {
        "version":
            CACHE_VERSION,

        "entries":
            {},
    }


# ============================================================
# LOAD CACHE FILE
# ============================================================

def load_cache():

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    if not CACHE_FILE.exists():

        return empty_cache()


    try:

        with CACHE_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(
                file
            )


        if not isinstance(
            data,
            dict,
        ):

            return empty_cache()


        if (
            data.get(
                "version"
            )
            != CACHE_VERSION
        ):

            return empty_cache()


        if not isinstance(
            data.get(
                "entries"
            ),
            dict,
        ):

            return empty_cache()


        return data


    except Exception:

        # A damaged cache must never stop
        # the FieldTrait application.
        return empty_cache()


# ============================================================
# ATOMIC SAVE
# ============================================================

def write_cache(
    cache_data
):

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    temporary_file = (
        CACHE_FILE.with_suffix(
            ".tmp"
        )
    )


    with temporary_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            cache_data,
            file,
            indent=2,
            ensure_ascii=False,
        )


    temporary_file.replace(
        CACHE_FILE
    )


# ============================================================
# GET
# ============================================================

def get_cached_reference(
    scientific_name
):

    key = normalize_cache_key(
        scientific_name
    )


    with _cache_lock:

        cache_data = load_cache()

        entry = (
            cache_data[
                "entries"
            ]
            .get(
                key
            )
        )


        if entry is None:

            return None


        return deepcopy(
            entry
        )


# ============================================================
# SAVE
# ============================================================

def save_reference(
    scientific_name,
    plant_reference,
    source="unknown",
):

    if not isinstance(
        plant_reference,
        dict,
    ):

        return False


    # --------------------------------------------------------
    # NEVER PERSIST TEMPORARY FAILURE FALLBACKS
    # --------------------------------------------------------

    reference_level = (
        plant_reference.get(
            "reference_level"
        )
    )


    if reference_level in {
        "basic",
        "temporary_fallback",
    }:

        return False


    if not plant_reference.get(
        "available",
        False,
    ):

        return False


    key = normalize_cache_key(
        scientific_name
    )


    entry = {
        "scientific_name":
            scientific_name,

        "cached_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "source":
            source,

        "plant_reference":
            deepcopy(
                plant_reference
            ),
    }


    with _cache_lock:

        cache_data = load_cache()

        cache_data[
            "entries"
        ][key] = entry

        write_cache(
            cache_data
        )


    return True


# ============================================================
# DELETE SINGLE ENTRY
# ============================================================

def delete_cached_reference(
    scientific_name
):

    key = normalize_cache_key(
        scientific_name
    )


    with _cache_lock:

        cache_data = load_cache()


        if (
            key
            not in cache_data[
                "entries"
            ]
        ):

            return False


        del cache_data[
            "entries"
        ][key]


        write_cache(
            cache_data
        )


    return True


# ============================================================
# CACHE STATS
# ============================================================

def cache_stats():

    with _cache_lock:

        cache_data = load_cache()


    return {
        "cache_file":
            str(
                CACHE_FILE
            ),

        "version":
            cache_data.get(
                "version"
            ),

        "entries":
            len(
                cache_data.get(
                    "entries",
                    {}
                )
            ),
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    stats = cache_stats()


    print(
        "\n================================"
    )

    print(
        "FIELDTRAIT REFERENCE CACHE"
    )

    print(
        "================================\n"
    )

    print(
        "Cache file:",
        stats[
            "cache_file"
        ]
    )

    print(
        "Cache version:",
        stats[
            "version"
        ]
    )

    print(
        "Stored species:",
        stats[
            "entries"
        ]
    )

    print(
        "\nCACHE MODULE READY"
    )
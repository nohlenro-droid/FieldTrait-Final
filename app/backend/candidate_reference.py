import requests


# ============================================================
# API ENDPOINTS
# ============================================================

WIKIPEDIA_API = (
    "https://en.wikipedia.org/w/api.php"
)

GBIF_BASE_URL = (
    "https://api.gbif.org/v1"
)

USER_AGENT = (
    "FieldTrait/1.0 "
    "(academic course project)"
)


# ============================================================
# WIKIPEDIA / WIKIMEDIA
# ============================================================

def get_wikipedia_reference(
    scientific_name
):

    try:

        response = requests.get(
            WIKIPEDIA_API,
            params={
                "action":
                    "query",

                "format":
                    "json",

                "redirects":
                    1,

                "prop":
                    "pageimages|description",

                "titles":
                    scientific_name,

                "piprop":
                    "thumbnail|original",

                "pithumbsize":
                    600,
            },
            headers={
                "User-Agent":
                    USER_AGENT
            },
            timeout=15,
        )


        response.raise_for_status()

        data = response.json()


        pages = (
            data.get(
                "query",
                {}
            )
            .get(
                "pages",
                {}
            )
        )


        if not pages:
            return None


        page = next(
            iter(
                pages.values()
            )
        )


        if "missing" in page:
            return None


        thumbnail = (
            page.get(
                "thumbnail",
                {}
            )
            .get(
                "source"
            )
        )


        original = (
            page.get(
                "original",
                {}
            )
            .get(
                "source"
            )
        )


        return {
            "image_url":
                thumbnail
                or original,

            "page_title":
                page.get(
                    "title"
                ),

            "description":
                page.get(
                    "description"
                ),
        }


    except Exception:

        return None


# ============================================================
# GBIF TAXONOMY MATCH
# ============================================================

def get_gbif_match(
    scientific_name
):

    try:

        response = requests.get(
            (
                GBIF_BASE_URL
                + "/species/match"
            ),
            params={
                "name":
                    scientific_name,

                "kingdom":
                    "Plantae",
            },
            headers={
                "User-Agent":
                    USER_AGENT
            },
            timeout=15,
        )


        response.raise_for_status()

        data = response.json()


        usage_key = (
            data.get(
                "usageKey"
            )
            or
            data.get(
                "acceptedUsageKey"
            )
        )


        return {
            "usage_key":
                usage_key,

            "scientific_name":
                data.get(
                    "canonicalName"
                )
                or
                scientific_name,

            "family":
                data.get(
                    "family"
                ),

            "genus":
                data.get(
                    "genus"
                ),

            "rank":
                data.get(
                    "rank"
                ),

            "status":
                data.get(
                    "status"
                ),

            "confidence":
                data.get(
                    "confidence"
                ),
        }


    except Exception:

        return None


# ============================================================
# GBIF COMMON NAME
# ============================================================

def get_gbif_common_name(
    usage_key
):

    if not usage_key:
        return None


    try:

        response = requests.get(
            (
                GBIF_BASE_URL
                + f"/species/{usage_key}"
                + "/vernacularNames"
            ),
            headers={
                "User-Agent":
                    USER_AGENT
            },
            timeout=15,
        )


        response.raise_for_status()

        data = response.json()


        results = (
            data.get(
                "results",
                []
            )
        )


        if not results:
            return None


        # Prefer an English common name.
        for item in results:

            language = str(
                item.get(
                    "language",
                    ""
                )
            ).lower()


            if language in {
                "eng",
                "en",
                "english",
            }:

                name = item.get(
                    "vernacularName"
                )

                if name:
                    return name


        # If language metadata is absent,
        # use the first available vernacular name.
        for item in results:

            name = item.get(
                "vernacularName"
            )

            if name:
                return name


        return None


    except Exception:

        return None


# ============================================================
# COMPLETE CANDIDATE PREVIEW
# ============================================================

def get_candidate_preview(
    scientific_name
):

    # --------------------------------------------------------
    # GBIF TAXONOMY
    # --------------------------------------------------------

    gbif = get_gbif_match(
        scientific_name
    )


    common_name = None
    family = None
    genus = None
    gbif_key = None
    accepted_name = scientific_name


    if gbif:

        gbif_key = gbif.get(
            "usage_key"
        )

        family = gbif.get(
            "family"
        )

        genus = gbif.get(
            "genus"
        )

        accepted_name = (
            gbif.get(
                "scientific_name"
            )
            or
            scientific_name
        )


        common_name = (
            get_gbif_common_name(
                gbif_key
            )
        )


    # --------------------------------------------------------
    # WIKIPEDIA IMAGE
    # --------------------------------------------------------

    wiki = get_wikipedia_reference(
        scientific_name
    )


    image_url = (
        wiki.get(
            "image_url"
        )
        if wiki
        else None
    )


    return {
        "available":
            bool(
                gbif
                or wiki
            ),

        "query":
            scientific_name,

        "scientific_name":
            accepted_name,

        "common_name":
            common_name,

        "family":
            family,

        "genus":
            genus,

        "gbif_key":
            gbif_key,

        "image_url":
            image_url,

        "image_source":
            (
                "Wikipedia/Wikimedia"
                if image_url
                else None
            ),

        "wikipedia_title":
            (
                wiki.get(
                    "page_title"
                )
                if wiki
                else None
            ),

        "wikipedia_description":
            (
                wiki.get(
                    "description"
                )
                if wiki
                else None
            ),
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    candidates = [
        "Dryopteris filix-mas",
        "Nephrolepis cordifolia",
        "Dryopteris affinis",
        "Osmunda claytoniana",
        "Acacia dealbata",
    ]


    print(
        "\n================================"
    )

    print(
        "TOP-5 VISUAL CANDIDATE TEST"
    )

    print(
        "================================\n"
    )


    for index, species in enumerate(
        candidates,
        start=1
    ):

        preview = (
            get_candidate_preview(
                species
            )
        )


        print(
            f"{index}. {species}"
        )

        print(
            "   Common name:",
            preview.get(
                "common_name"
            )
        )

        print(
            "   Scientific name:",
            preview.get(
                "scientific_name"
            )
        )

        print(
            "   Family:",
            preview.get(
                "family"
            )
        )

        print(
            "   GBIF key:",
            preview.get(
                "gbif_key"
            )
        )

        print(
            "   Image source:",
            preview.get(
                "image_source"
            )
        )

        print(
            "   Image:",
            preview.get(
                "image_url"
            )
        )

        print()
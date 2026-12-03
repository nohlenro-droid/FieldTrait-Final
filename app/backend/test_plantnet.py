from pathlib import Path
import mimetypes
import os
import sys

import requests
from dotenv import load_dotenv


# ============================================================
# PATHS / ENV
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

PLANTNET_API_KEY = os.getenv(
    "PLANTNET_API_KEY"
)


if not PLANTNET_API_KEY:

    raise RuntimeError(
        "PLANTNET_API_KEY not found in .env"
    )


# ============================================================
# API
# ============================================================

PLANTNET_URL = (
    "https://my-api.plantnet.org"
    "/v2/identify/all"
)


# ============================================================
# HELPERS
# ============================================================

def get_family_name(
    species
):

    family = species.get(
        "family"
    )


    if isinstance(
        family,
        dict
    ):

        return family.get(
            "scientificNameWithoutAuthor"
        )


    return family


def get_genus_name(
    species
):

    genus = species.get(
        "genus"
    )


    if isinstance(
        genus,
        dict
    ):

        return genus.get(
            "scientificNameWithoutAuthor"
        )


    return genus


def get_image_url(
    image
):

    if not isinstance(
        image,
        dict
    ):

        return None


    url_data = (
        image.get(
            "url"
        )
        or
        image.get(
            "urls"
        )
    )


    if isinstance(
        url_data,
        str
    ):

        return url_data


    if isinstance(
        url_data,
        dict
    ):

        preferred_keys = [
            "m",
            "medium",
            "o",
            "original",
            "s",
            "small",
        ]


        for key in preferred_keys:

            value = url_data.get(
                key
            )

            if value:
                return value


    return None


# ============================================================
# IDENTIFICATION
# ============================================================

def identify_plant(
    image_path
):

    image_path = Path(
        image_path
    )


    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )


    if (
        image_path.suffix.lower()
        not in {
            ".jpg",
            ".jpeg",
            ".png",
        }
    ):

        raise ValueError(
            "Pl@ntNet test requires JPG or PNG."
        )


    mime_type = (
        mimetypes.guess_type(
            image_path.name
        )[0]
        or
        "image/jpeg"
    )


    with image_path.open(
        "rb"
    ) as image_file:

        files = [
            (
                "images",
                (
                    image_path.name,
                    image_file,
                    mime_type,
                ),
            )
        ]


        response = requests.post(
            PLANTNET_URL,
            params={
                "api-key":
                    PLANTNET_API_KEY,

                "lang":
                    "en",

                "include-related-images":
                    "true",

                "nb-results":
                    5,
            },
            files=files,
            timeout=60,
        )


    print(
        "\nHTTP status:",
        response.status_code
    )


    if response.status_code != 200:

        print(
            "\nResponse:"
        )

        print(
            response.text
        )

        response.raise_for_status()


    return response.json()


# ============================================================
# OUTPUT
# ============================================================

def print_results(
    data
):

    print(
        "\n================================"
    )

    print(
        "PL@NTNET FALLBACK TEST"
    )

    print(
        "================================\n"
    )


    print(
        "Best match:",
        data.get(
            "bestMatch"
        )
    )

    print(
        "Model version:",
        data.get(
            "version"
        )
    )

    print(
        "Remaining daily requests:",
        data.get(
            "remainingIdentificationRequests"
        )
    )


    predicted_organs = (
        data.get(
            "predictedOrgans"
        )
        or []
    )


    if predicted_organs:

        print(
            "Predicted organ(s):",
            predicted_organs
        )


    results = (
        data.get(
            "results"
        )
        or []
    )


    print(
        "\nCandidates returned:",
        len(results)
    )


    for index, result in enumerate(
        results[:5],
        start=1
    ):

        score = (
            result.get(
                "score"
            )
            or 0
        )


        species = (
            result.get(
                "species"
            )
            or {}
        )


        scientific_name = (
            species.get(
                "scientificNameWithoutAuthor"
            )
        )


        full_scientific_name = (
            species.get(
                "scientificName"
            )
            or scientific_name
        )


        common_names = (
            species.get(
                "commonNames"
            )
            or []
        )


        family = get_family_name(
            species
        )


        genus = get_genus_name(
            species
        )


        gbif = (
            species.get(
                "gbif"
            )
            or {}
        )


        images = (
            result.get(
                "images"
            )
            or []
        )


        image_url = None
        image_author = None
        image_license = None
        image_citation = None


        if images:

            first_image = images[0]

            image_url = get_image_url(
                first_image
            )

            image_author = (
                first_image.get(
                    "author"
                )
            )

            image_license = (
                first_image.get(
                    "license"
                )
            )

            image_citation = (
                first_image.get(
                    "citation"
                )
            )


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
            "Score:",
            f"{score * 100:.1f}%"
        )

        print(
            "Common name(s):",
            (
                ", ".join(
                    common_names
                )
                if common_names
                else "None"
            )
        )

        print(
            "Scientific name:",
            scientific_name
        )

        print(
            "Full scientific name:",
            full_scientific_name
        )

        print(
            "Genus:",
            genus
        )

        print(
            "Family:",
            family
        )

        print(
            "GBIF ID:",
            gbif.get(
                "id"
            )
        )

        print(
            "Related images:",
            len(images)
        )

        print(
            "Example image:",
            image_url
        )

        print(
            "Image author:",
            image_author
        )

        print(
            "Image license:",
            image_license
        )

        print(
            "Image citation:",
            image_citation
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            "\nUsage:"
        )

        print(
            "python test_plantnet.py "
            "\"C:\\path\\to\\plant.jpg\""
        )

        raise SystemExit(
            1
        )


    image_path = sys.argv[1]


    print(
        "\nTesting image:"
    )

    print(
        image_path
    )


    result = identify_plant(
        image_path
    )


    print_results(
        result
    )
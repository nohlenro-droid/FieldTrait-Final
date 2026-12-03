from pathlib import Path
import mimetypes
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

PLANTNET_API_KEY = os.getenv(
    "PLANTNET_API_KEY"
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

def get_nested_name(
    value
):

    if isinstance(
        value,
        dict
    ):

        return (
            value.get(
                "scientificNameWithoutAuthor"
            )
            or
            value.get(
                "scientificName"
            )
        )

    return value


def get_best_image(
    images
):

    if not images:

        return {
            "url":
                None,

            "author":
                None,

            "license":
                None,

            "citation":
                None,
        }


    image = images[0]


    url_data = (
        image.get(
            "url"
        )
        or
        image.get(
            "urls"
        )
    )


    image_url = None


    if isinstance(
        url_data,
        str
    ):

        image_url = url_data


    elif isinstance(
        url_data,
        dict
    ):

        for key in [
            "m",
            "medium",
            "o",
            "original",
            "s",
            "small",
        ]:

            value = url_data.get(
                key
            )

            if value:

                image_url = value
                break


    return {
        "url":
            image_url,

        "author":
            image.get(
                "author"
            ),

        "license":
            image.get(
                "license"
            ),

        "citation":
            image.get(
                "citation"
            ),
    }


# ============================================================
# IDENTIFICATION
# ============================================================

def identify_with_plantnet(
    image_paths,
    top_k=5,
):

    if not PLANTNET_API_KEY:

        raise RuntimeError(
            "PLANTNET_API_KEY not found in .env"
        )


    if not isinstance(
        image_paths,
        list
    ):

        image_paths = [
            image_paths
        ]


    if len(image_paths) == 0:

        raise ValueError(
            "At least one image is required."
        )


    if len(image_paths) > 5:

        raise ValueError(
            "Pl@ntNet accepts a maximum of 5 images."
        )


    opened_files = []
    multipart_files = []


    try:

        for image_path in image_paths:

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
                    "Pl@ntNet requires JPG or PNG images."
                )


            mime_type = (
                mimetypes.guess_type(
                    image_path.name
                )[0]
                or
                "image/jpeg"
            )


            image_file = image_path.open(
                "rb"
            )

            opened_files.append(
                image_file
            )


            multipart_files.append(
                (
                    "images",
                    (
                        image_path.name,
                        image_file,
                        mime_type,
                    ),
                )
            )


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
                    top_k,
            },
            files=multipart_files,
            timeout=60,
        )


        response.raise_for_status()

        raw = response.json()


    finally:

        for file in opened_files:

            file.close()


    # ========================================================
    # NORMALIZE RESPONSE
    # ========================================================

    normalized_results = []


    for rank, result in enumerate(
        raw.get(
            "results",
            []
        )[:top_k],
        start=1,
    ):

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
            or
            species.get(
                "scientificName"
            )
        )


        full_name = (
            species.get(
                "scientificName"
            )
            or
            scientific_name
        )


        common_names = (
            species.get(
                "commonNames"
            )
            or []
        )


        image = get_best_image(
            result.get(
                "images"
            )
            or []
        )


        normalized_results.append(
            {
                "rank":
                    rank,

                "score":
                    float(
                        result.get(
                            "score"
                        )
                        or 0
                    ),

                "scientific_name":
                    scientific_name,

                "full_scientific_name":
                    full_name,

                "common_names":
                    common_names,

                "primary_common_name":
                    (
                        common_names[0]
                        if common_names
                        else None
                    ),

                "genus":
                    get_nested_name(
                        species.get(
                            "genus"
                        )
                    ),

                "family":
                    get_nested_name(
                        species.get(
                            "family"
                        )
                    ),

                "reference_image":
                    image,
            }
        )


    return {
        "source":
            "Pl@ntNet",

        "best_match":
            raw.get(
                "bestMatch"
            ),

        "model_version":
            raw.get(
                "version"
            ),

        "remaining_identification_requests":
            raw.get(
                "remainingIdentificationRequests"
            ),

        "predicted_organs":
            raw.get(
                "predictedOrgans"
            )
            or [],

        "results":
            normalized_results,
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    import sys


    if len(
        sys.argv
    ) < 2:

        print(
            "Usage:"
        )

        print(
            "python plantnet_reference.py "
            "\"C:\\path\\to\\plant.jpg\""
        )

        raise SystemExit(
            1
        )


    result = identify_with_plantnet(
        [
            sys.argv[1]
        ],
        top_k=5,
    )


    print(
        "\n================================"
    )

    print(
        "NORMALIZED PL@NTNET RESULT"
    )

    print(
        "================================\n"
    )


    print(
        "Best match:",
        result[
            "best_match"
        ]
    )

    print(
        "Model version:",
        result[
            "model_version"
        ]
    )

    print(
        "Remaining requests:",
        result[
            "remaining_identification_requests"
        ]
    )


    for candidate in result[
        "results"
    ]:

        print(
            "\n--------------------------------"
        )

        print(
            "Rank:",
            candidate[
                "rank"
            ]
        )

        print(
            "Score:",
            round(
                candidate[
                    "score"
                ]
                * 100,
                1,
            ),
            "%"
        )

        print(
            "Common name:",
            candidate[
                "primary_common_name"
            ]
        )

        print(
            "Scientific name:",
            candidate[
                "scientific_name"
            ]
        )

        print(
            "Family:",
            candidate[
                "family"
            ]
        )

        print(
            "Image:",
            candidate[
                "reference_image"
            ][
                "url"
            ]
        )

        print(
            "Citation:",
            candidate[
                "reference_image"
            ][
                "citation"
            ]
        )
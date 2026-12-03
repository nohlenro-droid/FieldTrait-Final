from pathlib import Path

try:
    from .personal_memory import (
        initialize_database,
        get_connection,
    )

    from .visual_memory import (
        extract_embedding_from_image,
        blob_to_embedding,
        cosine_similarity,
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DIMENSION,
    )

except ImportError:
    from personal_memory import (
        initialize_database,
        get_connection,
    )

    from visual_memory import (
        extract_embedding_from_image,
        blob_to_embedding,
        cosine_similarity,
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DIMENSION,
    )


# ============================================================
# CONFIG
# ============================================================

MAX_PREVIEW_IMAGES = 4


# ============================================================
# LOAD PERSONAL PROTOTYPES
# ============================================================

def load_personal_prototypes():

    initialize_database()

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT
                s.id AS species_id,
                s.scientific_name,
                s.accepted_scientific_name,
                s.common_name,
                s.family,
                s.genus,
                s.gbif_key,
                s.personal_only,

                p.embedding_model,
                p.embedding_dimension,
                p.embedding_blob,
                p.observation_count,
                p.updated_at

            FROM visual_prototypes AS p

            JOIN canonical_species AS s
                ON s.id = p.species_id

            ORDER BY s.id ASC
            """
        ).fetchall()


        return [
            dict(row)
            for row in rows
        ]


    finally:

        connection.close()


# ============================================================
# CONFIRMED OBSERVATION PREVIEWS
# ============================================================

def get_confirmed_image_previews(
    species_id,
    limit=MAX_PREVIEW_IMAGES,
):

    connection = get_connection()


    try:

        rows = connection.execute(
            """
            SELECT
                id,
                created_at

            FROM observations

            WHERE species_id = ?

            ORDER BY id DESC

            LIMIT ?
            """,
            (
                species_id,
                limit,
            ),
        ).fetchall()


        count_row = connection.execute(
            """
            SELECT
                COUNT(*) AS total

            FROM observations

            WHERE species_id = ?
            """,
            (
                species_id,
            ),
        ).fetchone()


    finally:

        connection.close()


    images = []


    for row in rows:

        observation_id = (
            row[
                "id"
            ]
        )


        images.append(
            {
                "observation_id":
                    observation_id,

                "image_url":
                    (
                        "/memory/"
                        "observation-image/"
                        f"{observation_id}"
                    ),

                "created_at":
                    row[
                        "created_at"
                    ],
            }
        )


    total = (
        count_row[
            "total"
        ]
        if count_row
        else 0
    )


    return {

        "images":
            images,

        "total":
            total,

        "remaining":
            max(
                total
                - len(images),
                0,
            ),
    }


# ============================================================
# SEARCH PERSONAL MEMORY
# ============================================================

def search_personal_memory(
    image_path,
    top_k=5,
):

    query_embedding = (
        extract_embedding_from_image(
            image_path
        )
    )


    prototypes = (
        load_personal_prototypes()
    )


    results = []


    for item in prototypes:

        if (
            item[
                "embedding_dimension"
            ]
            !=
            EMBEDDING_DIMENSION
        ):

            continue


        if (
            item[
                "embedding_model"
            ]
            !=
            EMBEDDING_MODEL_NAME
        ):

            continue


        prototype = (
            blob_to_embedding(
                item[
                    "embedding_blob"
                ]
            )
        )


        similarity = (
            cosine_similarity(
                query_embedding,
                prototype,
            )
        )


        previews = (
            get_confirmed_image_previews(
                item[
                    "species_id"
                ]
            )
        )


        results.append(
            {
                "species_id":
                    item[
                        "species_id"
                    ],

                "scientific_name":
                    item[
                        "scientific_name"
                    ],

                "accepted_scientific_name":
                    item[
                        "accepted_scientific_name"
                    ],

                "common_name":
                    item[
                        "common_name"
                    ],

                "family":
                    item[
                        "family"
                    ],

                "genus":
                    item[
                        "genus"
                    ],

                "gbif_key":
                    item[
                        "gbif_key"
                    ],

                "personal_only":
                    bool(
                        item[
                            "personal_only"
                        ]
                    ),

                "similarity":
                    float(
                        similarity
                    ),

                "observation_count":
                    item[
                        "observation_count"
                    ],

                "embedding_model":
                    item[
                        "embedding_model"
                    ],

                "confirmed_images":
                    previews[
                        "images"
                    ],

                "confirmed_image_count":
                    previews[
                        "total"
                    ],

                "remaining_image_count":
                    previews[
                        "remaining"
                    ],
            }
        )


    results.sort(

        key=lambda item:
            item[
                "similarity"
            ],

        reverse=True,
    )


    return {

        "query_image":
            str(
                Path(
                    image_path
                )
            ),

        "prototype_count":
            len(
                prototypes
            ),

        "matches":
            results[
                :top_k
            ],
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    import sys


    if len(sys.argv) < 2:

        print(
            "Usage:"
        )

        print(
            "python personal_search.py "
            "\"C:\\path\\to\\plant.jpg\""
        )

        raise SystemExit(
            1
        )


    image_path = (
        sys.argv[1]
    )


    result = (
        search_personal_memory(
            image_path,
            top_k=5,
        )
    )


    print(
        "\n================================"
    )

    print(
        "FIELDTRAIT PERSONAL VISUAL SEARCH"
    )

    print(
        "================================\n"
    )


    print(
        "Query image:",
        result[
            "query_image"
        ]
    )


    print(
        "Personal prototypes:",
        result[
            "prototype_count"
        ]
    )


    if not result[
        "matches"
    ]:

        print(
            "\nNo personal visual "
            "prototypes found."
        )

        raise SystemExit(
            0
        )


    for rank, match in enumerate(
        result[
            "matches"
        ],
        start=1,
    ):

        print(
            "\n--------------------------------"
        )

        print(
            "Rank:",
            rank
        )

        print(
            "Common name:",
            match[
                "common_name"
            ]
        )

        print(
            "Scientific name:",
            match[
                "scientific_name"
            ]
        )

        print(
            "Similarity:",
            round(
                match[
                    "similarity"
                ],
                4,
            )
        )

        print(
            "Observations:",
            match[
                "observation_count"
            ]
        )

        print(
            "Preview images:",
            len(
                match[
                    "confirmed_images"
                ]
            )
        )

        print(
            "Personal-only species:",
            match[
                "personal_only"
            ]
        )


        for image in match[
            "confirmed_images"
        ]:

            print(
                "  ",
                image[
                    "image_url"
                ]
            )
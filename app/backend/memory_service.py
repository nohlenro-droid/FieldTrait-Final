from pathlib import Path
from shutil import copy2
from uuid import uuid4
import hashlib

import numpy as np

try:
    from .personal_memory import (
        initialize_database,
        upsert_species,
        add_observation_record,
        get_observations_for_species,
        save_visual_prototype,
        get_connection,
        OBSERVATION_DIR,
    )

    from .visual_memory import (
        extract_embedding_from_image,
        embedding_to_blob,
        blob_to_embedding,
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DIMENSION,
    )

except ImportError:
    from personal_memory import (
        initialize_database,
        upsert_species,
        add_observation_record,
        get_observations_for_species,
        save_visual_prototype,
        get_connection,
        OBSERVATION_DIR,
    )

    from visual_memory import (
        extract_embedding_from_image,
        embedding_to_blob,
        blob_to_embedding,
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DIMENSION,
    )


# ============================================================
# CONFIG
# ============================================================

ALLOWED_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


# ============================================================
# FILE HASH
# ============================================================

def sha256_file(
    file_path,
):

    file_path = Path(
        file_path
    )

    hasher = hashlib.sha256()


    with file_path.open(
        "rb"
    ) as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            hasher.update(
                chunk
            )


    return hasher.hexdigest()


# ============================================================
# REMOVE EXISTING EXACT DUPLICATES
# ============================================================

def clean_duplicate_observations(
    species_id,
):

    connection = get_connection()

    removed = []


    try:

        rows = connection.execute(
            """
            SELECT
                id,
                image_path

            FROM observations

            WHERE species_id = ?

            ORDER BY id ASC
            """,
            (
                species_id,
            ),
        ).fetchall()


        seen_hashes = {}


        for row in rows:

            image_path = Path(
                row[
                    "image_path"
                ]
            )


            if not image_path.exists():

                continue


            image_hash = sha256_file(
                image_path
            )


            if image_hash in seen_hashes:

                connection.execute(
                    """
                    DELETE FROM observations
                    WHERE id = ?
                    """,
                    (
                        row[
                            "id"
                        ],
                    ),
                )


                try:

                    image_path.unlink()

                except OSError:

                    pass


                removed.append(
                    row[
                        "id"
                    ]
                )


            else:

                seen_hashes[
                    image_hash
                ] = row[
                    "id"
                ]


        connection.commit()


    finally:

        connection.close()


    return removed


# ============================================================
# DUPLICATE CHECK
# ============================================================

def find_duplicate_observation(
    species_id,
    source_path,
):

    source_hash = sha256_file(
        source_path
    )


    observations = (
        get_observations_for_species(
            species_id
        )
    )


    for observation in observations:

        stored_path = Path(
            observation[
                "image_path"
            ]
        )


        if not stored_path.exists():

            continue


        if (
            sha256_file(
                stored_path
            )
            ==
            source_hash
        ):

            return observation


    return None


# ============================================================
# IMAGE STORAGE
# ============================================================

def store_observation_image(
    source_path,
    species_id,
):

    source_path = Path(
        source_path
    )


    if not source_path.exists():

        raise FileNotFoundError(
            f"Observation image not found: {source_path}"
        )


    suffix = (
        source_path.suffix.lower()
    )


    if suffix not in ALLOWED_SUFFIXES:

        suffix = ".jpg"


    species_directory = (
        OBSERVATION_DIR
        / str(
            species_id
        )
    )


    species_directory.mkdir(
        parents=True,
        exist_ok=True,
    )


    filename = (
        f"{uuid4().hex}{suffix}"
    )


    destination = (
        species_directory
        / filename
    )


    copy2(
        source_path,
        destination,
    )


    return destination


# ============================================================
# EMBEDDINGS / PROTOTYPE
# ============================================================

def rebuild_visual_prototype(
    species_id,
):

    connection = get_connection()


    try:

        rows = connection.execute(
            """
            SELECT
                id,
                image_path,
                embedding_model,
                embedding_dimension,
                embedding_blob

            FROM observations

            WHERE species_id = ?

            ORDER BY id ASC
            """,
            (
                species_id,
            ),
        ).fetchall()


        embeddings = []


        for row in rows:

            embedding = None


            # ------------------------------------------------
            # EXISTING VALID EMBEDDING
            # ------------------------------------------------

            if (
                row[
                    "embedding_blob"
                ]
                is not None
                and
                row[
                    "embedding_dimension"
                ]
                ==
                EMBEDDING_DIMENSION
            ):

                try:

                    embedding = (
                        blob_to_embedding(
                            row[
                                "embedding_blob"
                            ]
                        )
                    )

                except Exception:

                    embedding = None


            # ------------------------------------------------
            # OLD OBSERVATION WITHOUT EMBEDDING
            # ------------------------------------------------

            if embedding is None:

                image_path = Path(
                    row[
                        "image_path"
                    ]
                )


                if not image_path.exists():

                    continue


                embedding = (
                    extract_embedding_from_image(
                        image_path
                    )
                )


                connection.execute(
                    """
                    UPDATE observations

                    SET
                        embedding_model = ?,
                        embedding_dimension = ?,
                        embedding_blob = ?

                    WHERE id = ?
                    """,
                    (
                        EMBEDDING_MODEL_NAME,

                        EMBEDDING_DIMENSION,

                        embedding_to_blob(
                            embedding
                        ),

                        row[
                            "id"
                        ],
                    ),
                )


            embeddings.append(
                embedding
            )


        connection.commit()


    finally:

        connection.close()


    if not embeddings:

        return {
            "prototype_created":
                False,

            "observation_count":
                0,
        }


    # --------------------------------------------------------
    # MEAN OF ALL CONFIRMED EMBEDDINGS
    # --------------------------------------------------------

    prototype = np.mean(
        np.stack(
            embeddings
        ),
        axis=0,
    ).astype(
        np.float32
    )


    # --------------------------------------------------------
    # NORMALIZE PROTOTYPE
    # --------------------------------------------------------

    norm = np.linalg.norm(
        prototype
    )


    if norm > 0:

        prototype = (
            prototype
            /
            norm
        )


    save_visual_prototype(
        species_id=species_id,

        embedding_model=(
            EMBEDDING_MODEL_NAME
        ),

        embedding_dimension=(
            EMBEDDING_DIMENSION
        ),

        embedding_blob=(
            embedding_to_blob(
                prototype
            )
        ),

        observation_count=(
            len(
                embeddings
            )
        ),
    )


    return {
        "prototype_created":
            True,

        "observation_count":
            len(
                embeddings
            ),

        "embedding_dimension":
            EMBEDDING_DIMENSION,

        "prototype_norm":
            float(
                np.linalg.norm(
                    prototype
                )
            ),
    }


# ============================================================
# CANONICAL SPECIES OBSERVATION
# ============================================================

def save_canonical_observation(
    image_path,
    scientific_name,
    common_name=None,
    family=None,
    genus=None,
    gbif_key=None,
    taxonomic_status=None,
    confirmation_route="manual_identity_resolution",
    identification_confidence=None,
    source_model=None,
    notes=None,
):

    initialize_database()


    species = upsert_species(
        scientific_name=(
            scientific_name
        ),

        accepted_scientific_name=(
            scientific_name
        ),

        common_name=(
            common_name
        ),

        family=(
            family
        ),

        genus=(
            genus
        ),

        gbif_key=(
            gbif_key
        ),

        taxonomic_status=(
            taxonomic_status
        ),

        identity_source="GBIF",

        personal_only=False,
    )


    # --------------------------------------------------------
    # CLEAN OLD DUPLICATES
    #
    # This also fixes the duplicate Lucky-bamboo test entry
    # already present in the database.
    # --------------------------------------------------------

    removed_duplicates = (
        clean_duplicate_observations(
            species[
                "id"
            ]
        )
    )


    # --------------------------------------------------------
    # DO NOT STORE THE SAME IMAGE AGAIN
    # --------------------------------------------------------

    duplicate = (
        find_duplicate_observation(
            species[
                "id"
            ],
            image_path,
        )
    )


    if duplicate:

        prototype = (
            rebuild_visual_prototype(
                species[
                    "id"
                ]
            )
        )


        observations = (
            get_observations_for_species(
                species[
                    "id"
                ]
            )
        )


        return {
            "status":
                "duplicate",

            "saved":
                False,

            "duplicate":
                True,

            "species":
                species,

            "existing_observation_id":
                duplicate[
                    "id"
                ],

            "observation_count":
                len(
                    observations
                ),

            "removed_old_duplicates":
                removed_duplicates,

            "personal_only":
                False,

            "visual_memory":
                prototype,
        }


    # --------------------------------------------------------
    # NEW OBSERVATION
    # --------------------------------------------------------

    stored_image = (
        store_observation_image(
            image_path,
            species[
                "id"
            ],
        )
    )


    # --------------------------------------------------------
    # EMBEDDING
    # --------------------------------------------------------

    embedding = (
        extract_embedding_from_image(
            stored_image
        )
    )


    observation_id = (
        add_observation_record(

            species_id=(
                species[
                    "id"
                ]
            ),

            image_path=(
                stored_image
            ),

            confirmation_route=(
                confirmation_route
            ),

            identification_confidence=(
                identification_confidence
            ),

            source_model=(
                source_model
            ),

            notes=(
                notes
            ),

            embedding_model=(
                EMBEDDING_MODEL_NAME
            ),

            embedding_dimension=(
                EMBEDDING_DIMENSION
            ),

            embedding_blob=(
                embedding_to_blob(
                    embedding
                )
            ),
        )
    )


    prototype = (
        rebuild_visual_prototype(
            species[
                "id"
            ]
        )
    )


    return {
        "status":
            "saved",

        "saved":
            True,

        "duplicate":
            False,

        "species":
            species,

        "observation_id":
            observation_id,

        "image_path":
            str(
                stored_image
            ),

        "observation_count":
            prototype[
                "observation_count"
            ],

        "removed_old_duplicates":
            removed_duplicates,

        "personal_only":
            False,

        "visual_memory":
            prototype,
    }


# ============================================================
# PERSONAL / UNRESOLVED SPECIES
# ============================================================

def save_personal_observation(
    image_path,
    entered_name,
    notes=None,
):

    initialize_database()


    entered_name = (
        entered_name.strip()
    )


    if not entered_name:

        raise ValueError(
            "A plant name is required."
        )


    species = upsert_species(
        scientific_name=(
            entered_name
        ),

        accepted_scientific_name=None,

        common_name=(
            entered_name
        ),

        family=None,

        genus=None,

        gbif_key=None,

        taxonomic_status=(
            "UNRESOLVED"
        ),

        identity_source="user",

        personal_only=True,
    )


    removed_duplicates = (
        clean_duplicate_observations(
            species[
                "id"
            ]
        )
    )


    duplicate = (
        find_duplicate_observation(
            species[
                "id"
            ],
            image_path,
        )
    )


    if duplicate:

        prototype = (
            rebuild_visual_prototype(
                species[
                    "id"
                ]
            )
        )


        observations = (
            get_observations_for_species(
                species[
                    "id"
                ]
            )
        )


        return {
            "status":
                "duplicate",

            "saved":
                False,

            "duplicate":
                True,

            "species":
                species,

            "existing_observation_id":
                duplicate[
                    "id"
                ],

            "observation_count":
                len(
                    observations
                ),

            "removed_old_duplicates":
                removed_duplicates,

            "personal_only":
                True,

            "visual_memory":
                prototype,
        }


    stored_image = (
        store_observation_image(
            image_path,
            species[
                "id"
            ],
        )
    )


    embedding = (
        extract_embedding_from_image(
            stored_image
        )
    )


    observation_id = (
        add_observation_record(

            species_id=(
                species[
                    "id"
                ]
            ),

            image_path=(
                stored_image
            ),

            confirmation_route=(
                "personal_manual_entry"
            ),

            identification_confidence=None,

            source_model=None,

            notes=(
                notes
            ),

            embedding_model=(
                EMBEDDING_MODEL_NAME
            ),

            embedding_dimension=(
                EMBEDDING_DIMENSION
            ),

            embedding_blob=(
                embedding_to_blob(
                    embedding
                )
            ),
        )
    )


    prototype = (
        rebuild_visual_prototype(
            species[
                "id"
            ]
        )
    )


    return {
        "status":
            "saved",

        "saved":
            True,

        "duplicate":
            False,

        "species":
            species,

        "observation_id":
            observation_id,

        "image_path":
            str(
                stored_image
            ),

        "observation_count":
            prototype[
                "observation_count"
            ],

        "removed_old_duplicates":
            removed_duplicates,

        "personal_only":
            True,

        "visual_memory":
            prototype,
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    initialize_database()

    print(
        "\n================================"
    )

    print(
        "FIELDTRAIT MEMORY SERVICE"
    )

    print(
        "================================\n"
    )

    print(
        "Memory service loaded successfully."
    )

    print(
        "Embedding support:",
        EMBEDDING_DIMENSION,
        "dimensions"
    )

"""SQLite storage for confirmed FieldTrait plant observations.

Taxonomically resolved species and user-created personal labels are distinct.
A personal label cannot silently become a GBIF species, or vice versa.
"""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3


BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"
DATABASE_FILE = DATA_DIR / "personal_memory.sqlite3"
OBSERVATION_DIR = DATA_DIR / "observations"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OBSERVATION_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_FILE, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS canonical_species (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scientific_name TEXT NOT NULL UNIQUE,
                accepted_scientific_name TEXT,
                common_name TEXT,
                family TEXT,
                genus TEXT,
                gbif_key INTEGER,
                taxonomic_status TEXT,
                identity_source TEXT NOT NULL DEFAULT 'GBIF',
                personal_only INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                species_id INTEGER NOT NULL,
                image_path TEXT NOT NULL,
                confirmation_route TEXT NOT NULL,
                identification_confidence REAL,
                source_model TEXT,
                notes TEXT,
                embedding_model TEXT,
                embedding_dimension INTEGER,
                embedding_blob BLOB,
                created_at TEXT NOT NULL,
                FOREIGN KEY(species_id)
                    REFERENCES canonical_species(id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS visual_prototypes (
                species_id INTEGER PRIMARY KEY,
                embedding_model TEXT NOT NULL,
                embedding_dimension INTEGER NOT NULL,
                embedding_blob BLOB NOT NULL,
                observation_count INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(species_id)
                    REFERENCES canonical_species(id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_observations_species
                ON observations(species_id);

            CREATE INDEX IF NOT EXISTS idx_species_gbif
                ON canonical_species(gbif_key);
        """)


def get_species_by_scientific_name(scientific_name):
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT *
            FROM canonical_species
            WHERE lower(scientific_name) = lower(?)
            LIMIT 1
            """,
            (str(scientific_name).strip(),),
        ).fetchone()

        return dict(row) if row else None


def get_species_by_gbif_key(gbif_key):
    if gbif_key is None:
        return None

    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT *
            FROM canonical_species
            WHERE gbif_key = ?
            LIMIT 1
            """,
            (gbif_key,),
        ).fetchone()

        return dict(row) if row else None


def _clean(value):
    if value is None:
        return None

    if isinstance(value, str):
        value = value.strip()
        return value or None

    return value


def upsert_species(
    scientific_name,
    accepted_scientific_name=None,
    common_name=None,
    family=None,
    genus=None,
    gbif_key=None,
    taxonomic_status=None,
    identity_source="GBIF",
    personal_only=False,
):
    """
    Insert or update a plant without silently changing identity type.

    Canonical species require a valid GBIF key.
    Personal-only plants must never have one.

    Existing common names are preserved rather than overwritten
    by unrelated vernacular names returned by external services.
    """

    scientific_name = _clean(scientific_name)

    if not scientific_name:
        raise ValueError("A plant name is required.")

    personal_only = bool(personal_only)

    if personal_only:
        if gbif_key is not None:
            raise ValueError(
                "A personal-only plant must not have a GBIF key."
            )

        gbif_key = None
        accepted_scientific_name = None
        family = None
        genus = None
        taxonomic_status = "UNRESOLVED"
        identity_source = "user"
        common_name = _clean(common_name) or scientific_name

    else:
        # FieldTrait stores species-level identities.
        # Kingdom-only results such as Plantae are not species.
        if len(scientific_name.split()) < 2:
            raise ValueError(
                "Canonical identity must be a species-level "
                "scientific name, not a broad taxon such as Plantae."
            )

        try:
            gbif_key = int(gbif_key)

        except (TypeError, ValueError):
            raise ValueError(
                "A confirmed taxonomic species requires a valid "
                "GBIF key. Resolve the species before saving "
                "it as canonical."
            ) from None

        if gbif_key <= 0:
            raise ValueError("GBIF key must be positive.")

        identity_source = "GBIF"

    now = utc_now()
    connection = get_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")

        existing_row = None

        if gbif_key is not None:
            existing_row = connection.execute(
                """
                SELECT *
                FROM canonical_species
                WHERE gbif_key = ?
                LIMIT 1
                """,
                (gbif_key,),
            ).fetchone()

        if existing_row is None:
            existing_row = connection.execute(
                """
                SELECT *
                FROM canonical_species
                WHERE lower(scientific_name) = lower(?)
                LIMIT 1
                """,
                (scientific_name,),
            ).fetchone()

        if existing_row is not None:
            existing = dict(existing_row)

            # Never convert an existing personal plant into
            # a taxonomic species without a dedicated workflow.
            if bool(existing["personal_only"]) != personal_only:
                existing_type = (
                    "a personal label"
                    if existing["personal_only"]
                    else "a GBIF species"
                )

                raise ValueError(
                    "Identity conflict: this name already exists as "
                    + existing_type
                    + ". Explicit identity conversion is required."
                )

            if (
                not personal_only
                and existing["gbif_key"] not in (None, gbif_key)
            ):
                raise ValueError(
                    "Identity conflict: scientific name has "
                    "another GBIF key."
                )

            # Preserve the originally confirmed common name.
            preferred_common_name = (
                _clean(existing["common_name"])
                or _clean(common_name)
                or scientific_name
            )

            accepted_name = (
                None
                if personal_only
                else (
                    _clean(existing["accepted_scientific_name"])
                    or _clean(accepted_scientific_name)
                    or existing["scientific_name"]
                )
            )

            preferred_family = (
                None
                if personal_only
                else _clean(existing["family"]) or _clean(family)
            )

            preferred_genus = (
                None
                if personal_only
                else _clean(existing["genus"]) or _clean(genus)
            )

            preferred_status = (
                "UNRESOLVED"
                if personal_only
                else (
                    _clean(existing["taxonomic_status"])
                    or _clean(taxonomic_status)
                )
            )

            connection.execute(
                """
                UPDATE canonical_species
                SET
                    accepted_scientific_name = ?,
                    common_name = ?,
                    family = ?,
                    genus = ?,
                    gbif_key = ?,
                    taxonomic_status = ?,
                    identity_source = ?,
                    personal_only = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    accepted_name,
                    preferred_common_name,
                    preferred_family,
                    preferred_genus,
                    gbif_key,
                    preferred_status,
                    identity_source,
                    int(personal_only),
                    now,
                    existing["id"],
                ),
            )

            species_id = existing["id"]

        else:
            cursor = connection.execute(
                """
                INSERT INTO canonical_species (
                    scientific_name,
                    accepted_scientific_name,
                    common_name,
                    family,
                    genus,
                    gbif_key,
                    taxonomic_status,
                    identity_source,
                    personal_only,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scientific_name,
                    (
                        None
                        if personal_only
                        else _clean(accepted_scientific_name)
                        or scientific_name
                    ),
                    _clean(common_name) or scientific_name,
                    None if personal_only else _clean(family),
                    None if personal_only else _clean(genus),
                    gbif_key,
                    taxonomic_status,
                    identity_source,
                    int(personal_only),
                    now,
                    now,
                ),
            )

            species_id = cursor.lastrowid

        row = connection.execute(
            """
            SELECT *
            FROM canonical_species
            WHERE id = ?
            """,
            (species_id,),
        ).fetchone()

        connection.commit()
        return dict(row)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def add_observation_record(
    species_id,
    image_path,
    confirmation_route,
    identification_confidence=None,
    source_model=None,
    notes=None,
    embedding_model=None,
    embedding_dimension=None,
    embedding_blob=None,
):
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO observations (
                species_id,
                image_path,
                confirmation_route,
                identification_confidence,
                source_model,
                notes,
                embedding_model,
                embedding_dimension,
                embedding_blob,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                species_id,
                str(image_path),
                confirmation_route,
                identification_confidence,
                source_model,
                notes,
                embedding_model,
                embedding_dimension,
                embedding_blob,
                utc_now(),
            ),
        )

        return cursor.lastrowid


def get_observations_for_species(species_id):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                species_id,
                image_path,
                confirmation_route,
                identification_confidence,
                source_model,
                notes,
                embedding_model,
                embedding_dimension,
                created_at
            FROM observations
            WHERE species_id = ?
            ORDER BY created_at DESC
            """,
            (species_id,),
        ).fetchall()

        return [dict(row) for row in rows]


def save_visual_prototype(
    species_id,
    embedding_model,
    embedding_dimension,
    embedding_blob,
    observation_count,
):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO visual_prototypes (
                species_id,
                embedding_model,
                embedding_dimension,
                embedding_blob,
                observation_count,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?)

            ON CONFLICT(species_id)
            DO UPDATE SET
                embedding_model = excluded.embedding_model,
                embedding_dimension = excluded.embedding_dimension,
                embedding_blob = excluded.embedding_blob,
                observation_count = excluded.observation_count,
                updated_at = excluded.updated_at
            """,
            (
                species_id,
                embedding_model,
                embedding_dimension,
                embedding_blob,
                observation_count,
                utc_now(),
            ),
        )


def get_visual_prototype(species_id):
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT *
            FROM visual_prototypes
            WHERE species_id = ?
            LIMIT 1
            """,
            (species_id,),
        ).fetchone()

        return dict(row) if row else None


def memory_stats():
    with get_connection() as connection:
        species_count = connection.execute(
            "SELECT COUNT(*) FROM canonical_species"
        ).fetchone()[0]

        observation_count = connection.execute(
            "SELECT COUNT(*) FROM observations"
        ).fetchone()[0]

        prototype_count = connection.execute(
            "SELECT COUNT(*) FROM visual_prototypes"
        ).fetchone()[0]

        return {
            "species": species_count,
            "observations": observation_count,
            "visual_prototypes": prototype_count,
            "database": str(DATABASE_FILE),
        }


if __name__ == "__main__":
    initialize_database()

    print(
        "FieldTrait personal memory:",
        memory_stats(),
    )

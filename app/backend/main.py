from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
import os
import shutil
from dotenv import load_dotenv
import tempfile

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from . import models

from .predict import (
    load_species_metadata,
    prepare_image,
    predict_traits,
    predict_species,
)

from .candidate_reference import (
    get_candidate_preview,
)

from .reference_engine import (
    get_merged_reference,
)

from .reference_cache import (
    cache_stats,
)

from .plantnet_reference import (
    identify_with_plantnet,
)

from .identity_resolution import (
    resolve_identity,
)

from .personal_memory import (
    initialize_database,
    memory_stats,
)

from .personal_search import (
    search_personal_memory,
)

from .memory_api import (
    router as memory_router,
)


# ============================================================
# PATHS
# ============================================================

BACKEND_DIR = (
    Path(__file__)
    .resolve()
    .parent
)

PROJECT_ROOT = (
    BACKEND_DIR
    .parent
    .parent
)

FRONTEND_FILE = (
    PROJECT_ROOT
    / "app"
    / "frontend"
    / "index.html"
)


# ============================================================
# GLOBAL STATE
# ============================================================

species_metadata = None

# Load only this installation's optional local configuration. The API
# exposes a boolean, never a key or its value.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def plantnet_configured():
    return bool(os.getenv("PLANTNET_API_KEY", "").strip())


# ============================================================
# CACHED CANDIDATE PREVIEW
# ============================================================

@lru_cache(maxsize=512)
def cached_candidate_preview(
    scientific_name,
):

    return get_candidate_preview(
        scientific_name
    )


# ============================================================
# STARTUP / SHUTDOWN
# ============================================================

@asynccontextmanager
async def lifespan(
    app: FastAPI,
):

    global species_metadata


    print(
        "\n================================"
    )

    print(
        "STARTING FIELDTRAIT"
    )

    print(
        "================================\n"
    )


    # --------------------------------------------------------
    # LOAD SCIENTIFIC MODELS
    # --------------------------------------------------------

    models.load_all_models()


    # --------------------------------------------------------
    # LOAD SPECIES METADATA
    # --------------------------------------------------------

    species_metadata = (
        load_species_metadata()
    )


    print(
        f"\nSpecies metadata loaded: "
        f"{len(species_metadata)} species"
    )


    # --------------------------------------------------------
    # INITIALIZE PERSONAL MEMORY DATABASE
    # --------------------------------------------------------

    initialize_database()


    # --------------------------------------------------------
    # REFERENCE CACHE STATS
    # --------------------------------------------------------

    reference_stats = (
        cache_stats()
    )


    print(
        "Persistent reference cache: "
        f"{reference_stats['entries']} species"
    )


    # --------------------------------------------------------
    # PERSONAL MEMORY STATS
    # --------------------------------------------------------

    personal_stats = (
        memory_stats()
    )


    print(
        "Personal memory species: "
        f"{personal_stats['species']}"
    )


    print(
        "Personal observations: "
        f"{personal_stats['observations']}"
    )


    print(
        "Personal visual prototypes: "
        f"{personal_stats['visual_prototypes']}"
    )


    print(
        "\nFieldTrait ready.\n"
    )


    yield


    print(
        "\nFieldTrait stopped."
    )


# ============================================================
# APP
# ============================================================

app = FastAPI(

    title="FieldTrait API",

    description=(
        "AI-assisted functional plant phenotyping, "
        "species recognition, personal visual memory "
        "and botanical reference information."
    ),

    version="1.9.0",

    lifespan=lifespan,
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=[
        "*"
    ],

    allow_credentials=True,

    allow_methods=[
        "*"
    ],

    allow_headers=[
        "*"
    ],
)


# ============================================================
# PERSONAL MEMORY ROUTER
# ============================================================

app.include_router(
    memory_router
)


# ============================================================
# FRONTEND
# ============================================================

@app.get("/")
def frontend():

    if not FRONTEND_FILE.exists():

        raise HTTPException(

            status_code=404,

            detail=(
                "Frontend index.html not found."
            ),
        )


    return FileResponse(
        FRONTEND_FILE,
        headers={"Cache-Control": "no-store"},
    )


# ============================================================
# API INFO
# ============================================================

@app.get("/api")
def api_info():

    reference_stats = (
        cache_stats()
    )

    personal_stats = (
        memory_stats()
    )


    return {

        "app":
            "FieldTrait",

        "version":
            "1.9.0",

        "status":
            "running",

        "device":
            str(
                models.DEVICE
            ),

        "trait_model":
            (
                "EfficientNet-B0 "
                "multitask regression"
            ),

        "species_model":
            (
                "EfficientNet-B0 "
                "1000-class classification"
            ),

        "personal_visual_memory":
            (
                "EfficientNet-B0 "
                "1280-dimensional embeddings"
            ),

        "fallback_identification":
            "Pl@ntNet",

        "identity_resolution":
            "GBIF canonical taxonomy",

        "candidate_reference":
            (
                "GBIF + "
                "Wikipedia/Wikimedia"
            ),

        "detailed_reference":
            (
                "GBIF + Perenual + "
                "Trefle + Wikimedia"
            ),

        "reference_cache_entries":
            reference_stats[
                "entries"
            ],

        "personal_memory": {

            "species":
                personal_stats[
                    "species"
                ],

            "observations":
                personal_stats[
                    "observations"
                ],

            "visual_prototypes":
                personal_stats[
                    "visual_prototypes"
                ],
        },
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    reference_stats = (
        cache_stats()
    )

    personal_stats = (
        memory_stats()
    )


    return {

        "status":
            "ok",

        "models_loaded":
            (
                models.trait_model
                is not None

                and

                models.species_model
                is not None
            ),

        "species_metadata_loaded":
            (
                species_metadata
                is not None
            ),

        "device":
            str(
                models.DEVICE
            ),

        "reference_cache_entries":
            reference_stats[
                "entries"
            ],

        "personal_memory_species":
            personal_stats[
                "species"
            ],

        "personal_memory_observations":
            personal_stats[
                "observations"
            ],

        "personal_visual_prototypes":
            personal_stats[
                "visual_prototypes"
            ],
    }


# ============================================================
# MANUAL IDENTITY RESOLUTION
# ============================================================

@app.get("/resolve-identity")
def resolve_manual_identity(
    query: str,
):

    query = (
        query.strip()
    )


    if not query:

        raise HTTPException(

            status_code=400,

            detail=(
                "Plant name is required."
            ),
        )


    try:

        result = (
            resolve_identity(
                query
            )
        )


        enriched_candidates = []


        for candidate in result.get(
            "candidates",
            [],
        ):

            scientific_name = (
                candidate.get(
                    "scientific_name"
                )
            )


            preview = {}


            if scientific_name:

                try:

                    preview = (
                        cached_candidate_preview(
                            scientific_name
                        )
                    )

                except Exception as error:

                    preview = {

                        "available":
                            False,

                        "error":
                            str(
                                error
                            ),
                    }


            display_common_name = (

                preview.get(
                    "common_name"
                )

                or

                candidate.get(
                    "common_name"
                )
            )


            enriched_candidates.append(
                {

                    **candidate,

                    "display_common_name":
                        display_common_name,

                    "reference_preview": {

                        "available":
                            preview.get(
                                "available",
                                False,
                            ),

                        "common_name":
                            preview.get(
                                "common_name"
                            ),

                        "scientific_name":
                            preview.get(
                                "scientific_name"
                            ),

                        "family":
                            preview.get(
                                "family"
                            ),

                        "genus":
                            preview.get(
                                "genus"
                            ),

                        "gbif_key":
                            preview.get(
                                "gbif_key"
                            ),

                        "image_url":
                            preview.get(
                                "image_url"
                            ),

                        "image_source":
                            preview.get(
                                "image_source"
                            ),

                        "description":
                            preview.get(
                                "wikipedia_description"
                            ),

                        "wikipedia_title":
                            preview.get(
                                "wikipedia_title"
                            ),
                    },
                }
            )


        return {

            "query":
                result.get(
                    "query"
                ),

            "status":
                result.get(
                    "status"
                ),

            "message":
                result.get(
                    "message"
                ),

            "candidate_count":
                len(
                    enriched_candidates
                ),

            "candidates":
                enriched_candidates,

            "next_action":
                (
                    "confirm_existing_species"

                    if enriched_candidates

                    else

                    "allow_personal_species_creation"
                ),
        }


    except Exception as error:

        raise HTTPException(

            status_code=502,

            detail=(
                "Identity resolution failed: "
                + str(
                    error
                )
            ),
        )


# ============================================================
# BOTANICAL REFERENCE
# ============================================================

@app.get("/reference")
def reference(
    scientific_name: str,
):

    scientific_name = (
        scientific_name.strip()
    )


    if not scientific_name:

        raise HTTPException(

            status_code=400,

            detail=(
                "scientific_name is required."
            ),
        )


    try:

        result = (
            get_merged_reference(
                scientific_name
            )
        )


        result[
            "selection_source"
        ] = (
            "user_confirmed_candidate"
        )


        return result


    except Exception as error:

        raise HTTPException(

            status_code=500,

            detail=(
                "Reference engine failed: "
                + str(
                    error
                )
            ),
        )


# ============================================================
# PLANTNET FALLBACK IDENTIFICATION
# ============================================================

@app.get("/capabilities")
def capabilities():
    return {"plantnet_configured": plantnet_configured()}


@app.post("/identify-fallback")
async def identify_fallback(
    file: UploadFile = File(...),
):
    if not plantnet_configured():
        raise HTTPException(
            status_code=503,
            detail="Pl@ntNet is not configured. Search for a plant by name.",
        )

    allowed_types = {

        "image/jpeg",
        "image/jpg",
        "image/png",
    }


    if (
        file.content_type
        not in allowed_types
    ):

        raise HTTPException(

            status_code=400,

            detail=(
                "Pl@ntNet fallback currently "
                "supports JPEG and PNG images."
            ),
        )


    suffix_map = {

        "image/jpeg":
            ".jpg",

        "image/jpg":
            ".jpg",

        "image/png":
            ".png",
    }


    suffix = (
        suffix_map[
            file.content_type
        ]
    )


    temp_path = None


    try:

        # ----------------------------------------------------
        # TEMP IMAGE
        # ----------------------------------------------------

        with tempfile.NamedTemporaryFile(

            delete=False,

            suffix=suffix,

        ) as temp_file:

            shutil.copyfileobj(

                file.file,

                temp_file,
            )


            temp_path = Path(
                temp_file.name
            )


        # ----------------------------------------------------
        # PLANTNET
        # ----------------------------------------------------

        plantnet_result = (
            identify_with_plantnet(

                [
                    temp_path
                ],

                top_k=5,
            )
        )


        return {

            "filename":
                file.filename,

            "source":
                "Pl@ntNet",

            "identification_stage":
                "fallback",

            "best_match":
                plantnet_result.get(
                    "best_match"
                ),

            "model_version":
                plantnet_result.get(
                    "model_version"
                ),

            "remaining_identification_requests":
                plantnet_result.get(
                    "remaining_identification_requests"
                ),

            "predicted_organs":
                plantnet_result.get(
                    "predicted_organs"
                ),

            "candidates":
                plantnet_result.get(
                    "results"
                ),
        }


    except Exception:
        # External exceptions can contain request URLs or credentials.
        # Do not expose them in responses or exception chaining.
        raise HTTPException(
            status_code=503,
            detail=(
                "Pl@ntNet is not configured or is temporarily unavailable. "
                "You can continue by searching for a plant name."
            ),
        ) from None


    finally:

        if (
            temp_path is not None
            and
            temp_path.exists()
        ):

            temp_path.unlink()


# ============================================================
# PRIMARY ANALYSIS
# ============================================================

@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
):

    # --------------------------------------------------------
    # MODEL CHECK
    # --------------------------------------------------------

    if species_metadata is None:

        raise HTTPException(

            status_code=503,

            detail=(
                "Species metadata not loaded."
            ),
        )


    # --------------------------------------------------------
    # FILE TYPE
    # --------------------------------------------------------

    allowed_types = {

        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
    }


    if (
        file.content_type
        not in allowed_types
    ):

        raise HTTPException(

            status_code=400,

            detail=(
                "Unsupported image format. "
                "Use JPEG, PNG or WEBP."
            ),
        )


    suffix_map = {

        "image/jpeg":
            ".jpg",

        "image/jpg":
            ".jpg",

        "image/png":
            ".png",

        "image/webp":
            ".webp",
    }


    suffix = (
        suffix_map[
            file.content_type
        ]
    )


    temp_path = None


    try:

        # ====================================================
        # TEMP IMAGE
        # ====================================================

        with tempfile.NamedTemporaryFile(

            delete=False,

            suffix=suffix,

        ) as temp_file:

            shutil.copyfileobj(

                file.file,

                temp_file,
            )


            temp_path = Path(
                temp_file.name
            )


        # ====================================================
        # PREPROCESS
        # ====================================================

        image_tensor = (
            prepare_image(
                temp_path
            )
        )


        image_tensor = (
            image_tensor.to(
                models.DEVICE
            )
        )


        # ====================================================
        # TRAIT MODEL
        # ====================================================

        traits = (
            predict_traits(
                image_tensor
            )
        )


        # ====================================================
        # SPECIES MODEL
        # ====================================================

        species = (
            predict_species(

                image_tensor,

                species_metadata,

                top_k=5,
            )
        )


        # ====================================================
        # PERSONAL VISUAL MEMORY
        #
        # Separate from the scientific classifier.
        # Does not retrain or modify the evaluated model.
        # ====================================================

        try:

            personal_memory = (
                search_personal_memory(

                    temp_path,

                    top_k=3,
                )
            )


        except Exception as error:

            personal_memory = {

                "prototype_count":
                    0,

                "matches":
                    [],

                "error":
                    str(
                        error
                    ),
            }


        personal_top_match = None

        personal_match_level = (
            "none"
        )


        if personal_memory.get(
            "matches"
        ):

            personal_top_match = (
                personal_memory[
                    "matches"
                ][0]
            )


            similarity = (
                personal_top_match[
                    "similarity"
                ]
            )


            # ------------------------------------------------
            # PROVISIONAL UI HEURISTICS
            #
            # Not scientifically validated thresholds.
            # ------------------------------------------------

            if similarity >= 0.75:

                personal_match_level = (
                    "strong"
                )


            elif similarity >= 0.50:

                personal_match_level = (
                    "possible"
                )


            else:

                personal_match_level = (
                    "weak"
                )


        # ====================================================
        # PRIMARY CANDIDATE REFERENCES
        # ====================================================

        enriched_species = []


        for candidate in species:

            scientific_name = (
                candidate[
                    "species"
                ]
            )


            try:

                candidate_reference = (
                    cached_candidate_preview(
                        scientific_name
                    )
                )


            except Exception as error:

                candidate_reference = {

                    "available":
                        False,

                    "scientific_name":
                        scientific_name,

                    "common_name":
                        None,

                    "family":
                        candidate.get(
                            "family"
                        ),

                    "image_url":
                        None,

                    "image_source":
                        None,

                    "error":
                        str(
                            error
                        ),
                }


            enriched_species.append(
                {

                    **candidate,

                    "candidate_reference":
                        candidate_reference,
                }
            )


        species = (
            enriched_species
        )


        # ====================================================
        # PRIMARY TOP PREDICTION
        # ====================================================

        top_prediction = (

            species[0]

            if species

            else None
        )


        # ====================================================
        # CLASSIFIER CONFIDENCE
        # ====================================================

        top_confidence = (

            top_prediction[
                "confidence"
            ]

            if top_prediction

            else 0.0
        )


        if top_confidence >= 0.70:

            confidence_level = (
                "high"
            )


        elif top_confidence >= 0.35:

            confidence_level = (
                "medium"
            )


        else:

            confidence_level = (
                "low"
            )


        # ====================================================
        # RESPONSE
        # ====================================================

        return {

            "filename":
                file.filename,

            "device":
                str(
                    models.DEVICE
                ),

            # ------------------------------------------------
            # FUNCTIONAL TRAITS
            # ------------------------------------------------

            "traits":
                traits,

            # ------------------------------------------------
            # SCIENTIFIC CLOSED-SET CLASSIFIER
            # ------------------------------------------------

            "species": {

                "confidence_level":
                    confidence_level,

                "top_prediction":
                    top_prediction,

                "top5":
                    species,
            },

            # ------------------------------------------------
            # PERSONAL VISUAL MEMORY
            # ------------------------------------------------

            "personal_memory": {

                "prototype_count":
                    personal_memory.get(
                        "prototype_count",
                        0,
                    ),

                "match_level":
                    personal_match_level,

                "top_match":
                    personal_top_match,

                "matches":
                    personal_memory.get(
                        "matches",
                        [],
                    ),

                "interpretation_note":
                    (
                        "Personal visual memory is a "
                        "user-specific similarity system. "
                        "It does not modify or retrain "
                        "the scientific species classifier."
                    ),

                "threshold_note":
                    (
                        "Similarity levels are currently "
                        "provisional UI heuristics and "
                        "are not scientifically validated."
                    ),
            },

            # ------------------------------------------------
            # BOTANICAL REFERENCE
            # ------------------------------------------------

            "plant_reference": {

                "available":
                    False,

                "status":
                    (
                        "awaiting_user_confirmation"
                    ),

                "message":
                    (
                        "Detailed botanical information "
                        "will be assembled after the user "
                        "confirms a species."
                    ),
            },
        }


    except HTTPException:

        raise


    except Exception as error:

        raise HTTPException(

            status_code=500,

            detail=str(
                error
            ),
        )


    finally:

        if (
            temp_path is not None
            and
            temp_path.exists()
        ):

            temp_path.unlink()
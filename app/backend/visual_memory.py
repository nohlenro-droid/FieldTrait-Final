from pathlib import Path

import numpy as np
import torch

try:
    from . import models
    from .predict import prepare_image

except ImportError:
    import models
    from predict import prepare_image


# ============================================================
# CONFIG
# ============================================================

EMBEDDING_MODEL_NAME = (
    "FieldTrait EfficientNet-B0 species backbone epoch 8"
)

EMBEDDING_DIMENSION = 1280


# ============================================================
# MODEL CHECK
# ============================================================

def ensure_species_model_loaded():

    if models.species_model is None:

        models.load_all_models()


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

def extract_embedding_from_tensor(
    image_tensor
):

    ensure_species_model_loaded()

    model = models.species_model

    model.eval()


    if image_tensor.ndim == 3:

        image_tensor = (
            image_tensor.unsqueeze(0)
        )


    image_tensor = (
        image_tensor.to(
            models.DEVICE
        )
    )


    with torch.no_grad():

        # ----------------------------------------------------
        # EfficientNet convolutional feature extractor
        # ----------------------------------------------------

        features = (
            model.features(
                image_tensor
            )
        )


        # Expected:
        # [batch, 1280, H, W]
        if features.shape[1] != EMBEDDING_DIMENSION:

            raise RuntimeError(
                "Unexpected EfficientNet feature dimension: "
                f"{features.shape}"
            )


        # ----------------------------------------------------
        # Same global average pooling used by EfficientNet
        # before the classifier
        # ----------------------------------------------------

        pooled = (
            model.avgpool(
                features
            )
        )


        # [batch, 1280, 1, 1]
        # ->
        # [batch, 1280]

        embedding = torch.flatten(
            pooled,
            1
        )


        # ----------------------------------------------------
        # L2 NORMALIZATION
        #
        # Important for cosine similarity later.
        # ----------------------------------------------------

        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1,
        )


    return embedding


# ============================================================
# IMAGE FILE -> EMBEDDING
# ============================================================

def extract_embedding_from_image(
    image_path
):

    image_path = Path(
        image_path
    )


    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )


    image_tensor = prepare_image(
        image_path
    )


    embedding_tensor = (
        extract_embedding_from_tensor(
            image_tensor
        )
    )


    embedding = (
        embedding_tensor[0]
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float32
        )
    )


    if embedding.shape != (
        EMBEDDING_DIMENSION,
    ):

        raise RuntimeError(
            "Embedding has unexpected shape: "
            f"{embedding.shape}"
        )


    return embedding


# ============================================================
# SERIALIZATION
# ============================================================

def embedding_to_blob(
    embedding
):

    embedding = np.asarray(
        embedding,
        dtype=np.float32,
    )


    if embedding.shape != (
        EMBEDDING_DIMENSION,
    ):

        raise ValueError(
            "Embedding must have shape "
            f"({EMBEDDING_DIMENSION},)"
        )


    return embedding.tobytes()


def blob_to_embedding(
    blob
):

    embedding = np.frombuffer(
        blob,
        dtype=np.float32,
    ).copy()


    if embedding.size != EMBEDDING_DIMENSION:

        raise ValueError(
            "Stored embedding has unexpected dimension: "
            f"{embedding.size}"
        )


    return embedding


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(
    embedding_a,
    embedding_b,
):

    a = np.asarray(
        embedding_a,
        dtype=np.float32,
    )

    b = np.asarray(
        embedding_b,
        dtype=np.float32,
    )


    denominator = (
        np.linalg.norm(a)
        *
        np.linalg.norm(b)
    )


    if denominator == 0:

        return 0.0


    return float(
        np.dot(
            a,
            b
        )
        /
        denominator
    )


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
            "python visual_memory.py "
            "\"C:\\path\\to\\plant.jpg\""
        )

        raise SystemExit(
            1
        )


    image_path = (
        sys.argv[1]
    )


    embedding = (
        extract_embedding_from_image(
            image_path
        )
    )


    print(
        "\n================================"
    )

    print(
        "FIELDTRAIT VISUAL EMBEDDING"
    )

    print(
        "================================\n"
    )


    print(
        "Image:",
        image_path
    )

    print(
        "Model:",
        EMBEDDING_MODEL_NAME
    )

    print(
        "Dimension:",
        embedding.shape[0]
    )

    print(
        "Data type:",
        embedding.dtype
    )

    print(
        "L2 norm:",
        float(
            np.linalg.norm(
                embedding
            )
        )
    )

    print(
        "Minimum value:",
        float(
            embedding.min()
        )
    )

    print(
        "Maximum value:",
        float(
            embedding.max()
        )
    )

    print(
        "\nFirst 10 values:"
    )

    print(
        embedding[:10]
    )
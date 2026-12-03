
"""FieldTrait: automatic plant region detection.

YOLO-Worldv2 proposes plant regions.
A confidence fallback supports difficult images.

This detector is separate from the existing FieldTrait
trait regression and species classification models.
"""

import argparse
import json

from functools import lru_cache
from pathlib import Path

import numpy as np

from PIL import (
    Image,
    ImageDraw,
    ImageFont,
    ImageOps,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "documentation"
    / "08_app"
    / "multi_plant_detection_test"
)

MODEL_WEIGHTS = "yolov8s-worldv2.pt"

PLANT_PROMPTS = [
    "potted plant",
    "houseplant",
    "plant",
    "flowering plant",
    "shrub",
    "tree",
    "succulent",
]

LOW_THRESHOLD = 0.05
STRONG_THRESHOLD = 0.16


@lru_cache(maxsize=1)
def get_detector():

    from ultralytics import YOLOWorld

    model = YOLOWorld(MODEL_WEIGHTS)

    model.set_classes(
        PLANT_PROMPTS
    )

    return model


def overlap_metrics(a, b):

    left = max(a[0], b[0])
    top = max(a[1], b[1])

    right = min(a[2], b[2])
    bottom = min(a[3], b[3])

    intersection = (
        max(0, right - left)
        * max(0, bottom - top)
    )

    area_a = (
        max(0, a[2] - a[0])
        * max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0])
        * max(0, b[3] - b[1])
    )

    union = (
        area_a
        + area_b
        - intersection
    )

    smaller = min(
        area_a,
        area_b,
    )

    iou = (
        intersection / union
        if union
        else 0.0
    )

    containment = (
        intersection / smaller
        if smaller
        else 0.0
    )

    return iou, containment


def select_candidates(candidates):

    strong = [
        candidate
        for candidate in candidates
        if candidate["confidence"] >= STRONG_THRESHOLD
    ]

    if len(strong) >= 2:

        pool = strong

        detection_mode = "standard"

    else:

        pool = candidates

        detection_mode = "low_confidence_fallback"

    pool = sorted(
        pool,
        key=lambda item: item["confidence"],
        reverse=True,
    )

    selected = []

    for candidate in pool:

        duplicate = False

        for previous in selected:

            iou, containment = overlap_metrics(
                candidate["box"],
                previous["box"],
            )

            if (
                iou > 0.56
                or containment > 0.90
            ):

                duplicate = True
                break

        if not duplicate:

            selected.append(
                candidate
            )

    return selected, detection_mode


def expanded_crop(
    box,
    width,
    height,
    fraction=0.06,
):

    x1, y1, x2, y2 = box

    dx = round(
        (x2 - x1) * fraction
    )

    dy = round(
        (y2 - y1) * fraction
    )

    return (
        max(0, x1 - dx),
        max(0, y1 - dy),
        min(width, x2 + dx),
        min(height, y2 + dy),
    )


def detect_plant_regions(
    image_path,
    output_dir=None,
    confidence=LOW_THRESHOLD,
):

    source = (
        Path(image_path)
        .expanduser()
        .resolve()
    )

    if not source.is_file():

        raise FileNotFoundError(
            f"Image does not exist: {source}"
        )

    output = (
        Path(output_dir)
        if output_dir
        else DEFAULT_OUTPUT_DIR
    )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    with Image.open(source) as opened:

        picture = (
            ImageOps.exif_transpose(opened)
            .convert("RGB")
        )

    width, height = picture.size

    if width < 80 or height < 80:

        raise ValueError(
            "Image is too small for plant detection."
        )

    # PIL supplies RGB; YOLO expects BGR arrays.

    bgr_image = np.ascontiguousarray(
        np.asarray(picture)[:, :, ::-1]
    )

    model = get_detector()

    prediction = model.predict(
        source=bgr_image,
        imgsz=960,
        conf=confidence,
        iou=0.50,
        max_det=35,
        agnostic_nms=True,
        verbose=False,
    )[0]

    candidates = []

    if prediction.boxes is not None:

        for item in prediction.boxes:

            score = float(
                item.conf[0].item()
            )

            category = int(
                item.cls[0].item()
            )

            coords = [
                float(value)
                for value in item.xyxy[0].tolist()
            ]

            x1 = max(
                0,
                min(
                    width - 1,
                    round(coords[0])
                ),
            )

            y1 = max(
                0,
                min(
                    height - 1,
                    round(coords[1])
                ),
            )

            x2 = max(
                x1 + 1,
                min(
                    width,
                    round(coords[2])
                ),
            )

            y2 = max(
                y1 + 1,
                min(
                    height,
                    round(coords[3])
                ),
            )

            area_fraction = (
                (x2 - x1)
                * (y2 - y1)
                / (width * height)
            )

            if (
                x2 - x1 < 30
                or y2 - y1 < 30
                or area_fraction < 0.009
            ):

                continue

            label = (
                PLANT_PROMPTS[category]
                if category < len(PLANT_PROMPTS)
                else "plant"
            )

            candidates.append({
                "label": label,
                "confidence": round(score, 4),
                "box": [
                    x1,
                    y1,
                    x2,
                    y2,
                ],
            })

    selected, detection_mode = (
        select_candidates(
            candidates
        )
    )

    # Stable visual numbering.

    selected.sort(
        key=lambda item: (
            item["box"][1]
            // max(1, height // 5),
            item["box"][0],
        )
    )

    selected = selected[:12]

    preview = picture.copy()

    drawer = ImageDraw.Draw(
        preview
    )

    font = ImageFont.load_default()

    stroke = max(
        3,
        round(min(width, height) / 250),
    )

    regions = []

    for index, candidate in enumerate(
        selected,
        start=1,
    ):

        box = candidate["box"]

        crop_box = expanded_crop(
            box,
            width,
            height,
        )

        crop_file = (
            output
            / f"{source.stem}_plant_{index}.jpg"
        )

        picture.crop(
            crop_box
        ).save(
            crop_file,
            "JPEG",
            quality=93,
        )

        label_text = (
            f"Plant {index}  "
            f"{candidate['confidence']:.0%}"
        )

        text_bbox = drawer.textbbox(
            (0, 0),
            label_text,
            font=font,
        )

        label_width = (
            text_bbox[2]
            - text_bbox[0]
            + 14
        )

        label_height = (
            text_bbox[3]
            - text_bbox[1]
            + 12
        )

        label_top = max(
            0,
            box[1] - label_height,
        )

        drawer.rectangle(
            box,
            outline=(30, 195, 77),
            width=stroke,
        )

        drawer.rectangle(
            (
                box[0],
                label_top,
                min(
                    width,
                    box[0] + label_width
                ),
                label_top + label_height,
            ),
            fill=(17, 85, 42),
        )

        drawer.text(
            (
                box[0] + 7,
                label_top + 6,
            ),
            label_text,
            fill="white",
            font=font,
        )

        regions.append({
            "id": index,

            "label": (
                f"Plant {index}"
            ),

            "detector_class": (
                candidate["label"]
            ),

            "confidence": (
                candidate["confidence"]
            ),

            "box_xyxy": box,

            "box_normalized": [
                round(box[0] / width, 5),
                round(box[1] / height, 5),
                round(box[2] / width, 5),
                round(box[3] / height, 5),
            ],

            "crop_xyxy": list(
                crop_box
            ),

            "crop_path": str(
                crop_file
            ),
        })

    preview_file = (
        output
        / f"{source.stem}_detected.jpg"
    )

    preview.save(
        preview_file,
        "JPEG",
        quality=92,
    )

    return {
        "source": str(source),

        "detector": (
            "YOLO-Worldv2 open-vocabulary "
            "object detection"
        ),

        "detection_mode": (
            detection_mode
        ),

        "image_width": width,

        "image_height": height,

        "region_count": len(
            regions
        ),

        "regions": regions,

        "preview_path": str(
            preview_file
        ),

        "note": (
            "Detected regions are proposals, "
            "not confirmed individual plants. "
            "Manual selection is recommended "
            "for overlapping vegetation."
        ),
    }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Detect multiple plants "
            "in a photograph."
        )
    )

    parser.add_argument(
        "image",
        help="JPEG, PNG or WebP image",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=LOW_THRESHOLD,
    )

    args = parser.parse_args()

    result = detect_plant_regions(
        args.image,
        confidence=args.confidence,
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\nAnnotated preview:",
        result["preview_path"],
    )


if __name__ == "__main__":
    main()

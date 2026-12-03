from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import re


# ==================================================
# SETTINGS
# ==================================================

# Fixed baseline at upper pot rim / soil level
BASELINE_Y = 1810

# Manual QC only if the detected plant height
# becomes clearly smaller than the previous valid day.
DECREASE_PIXEL_THRESHOLD = 50
DECREASE_PERCENT_THRESHOLD = 8.0


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = (
    PROJECT_ROOT
    / "Panicoid_Phenomap-1"
)

DATASET_DIR = (
    DATA_ROOT
    / "UNL_PGCDataset"
)

SUBSET_FILE = (
    CSV_DIR
    / "development_subset.csv"
)

METADATA_FILE = (
    CSV_DIR
    / "development_metadata.csv"
)

HEIGHT_OUTPUT_FILE = (
    CSV_DIR
    / "development_metadata_with_height.csv"
)

QC_OUTPUT_FILE = (
    CSV_DIR
    / "height_quality_control_refined.csv"
)

QC_DIR = (
    PROJECT_ROOT
    / "results"
    / "height_quality_control"
)

QC_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# CLEAN OLD QC IMAGES
#
# Prevent old flagged images from remaining in folder.
# ==================================================

for old_file in QC_DIR.glob("*_CHECK.png"):
    old_file.unlink()


# ==================================================
# STEP 1
# RECREATE DEVELOPMENT METADATA IF NECESSARY
# ==================================================

if not METADATA_FILE.exists():

    print(
        "development_metadata.csv not found."
    )

    print(
        "Recreating metadata from development_subset.csv..."
    )

    if not SUBSET_FILE.exists():
        raise FileNotFoundError(
            "development_subset.csv is missing."
        )

    subset_df = pd.read_csv(
        SUBSET_FILE
    )

    metadata_rows = []

    for _, plant_row in subset_df.iterrows():

        plant_id = plant_row[
            "plant_id"
        ]

        genotype = int(
            plant_row["genotype"]
        )

        split = plant_row[
            "split"
        ]

        plant_dir = (
            DATASET_DIR
            / plant_id
        )

        sideview_dir = (
            plant_dir
            / "SideView0"
        )


        # ----------------------------------------------
        # Read greenhouse position
        # ----------------------------------------------

        greenhouse_row = None
        greenhouse_column = None

        notes_file = (
            plant_dir
            / "plant_notes.txt"
        )

        if notes_file.exists():

            with open(
                notes_file,
                "r",
                encoding="utf-8",
                errors="ignore"
            ) as file:

                notes = file.read()

            position_match = re.search(
                r"Greenhouse Position:\s*Row\s*(\d+)\s*Column\s*(\d+)",
                notes
            )

            if position_match:

                greenhouse_row = int(
                    position_match.group(1)
                )

                greenhouse_column = int(
                    position_match.group(2)
                )


        # ----------------------------------------------
        # Day 1 to Day 26
        # ----------------------------------------------

        for day in range(1, 27):

            image_path = (
                sideview_dir
                / f"Day_{day:03d}.png"
            )

            if not image_path.exists():

                print(
                    f"WARNING: Missing image: "
                    f"{plant_id} Day {day}"
                )

                continue

            metadata_rows.append({

                "plant_id": plant_id,

                "genotype": genotype,

                "split": split,

                "day": day,

                "view": "SideView0",

                "greenhouse_row":
                    greenhouse_row,

                "greenhouse_column":
                    greenhouse_column,

                "image_path":
                    image_path.relative_to(PROJECT_ROOT).as_posix()
            })


    metadata_df = pd.DataFrame(
        metadata_rows
    )

    metadata_df = metadata_df.sort_values(
        [
            "plant_id",
            "day"
        ]
    ).reset_index(
        drop=True
    )

    metadata_df.to_csv(
        METADATA_FILE,
        index=False
    )

    print(
        "Metadata recreated:"
    )

    print(
        len(metadata_df),
        "images"
    )

else:

    print(
        "development_metadata.csv found."
    )


# ==================================================
# HEIGHT EXTRACTION FUNCTION
# ==================================================

def extract_plant_height(
    image,
    baseline_y
):

    image_height, image_width = (
        image.shape[:2]
    )

    baseline_y = min(
        baseline_y,
        image_height - 1
    )


    # ==================================================
    # CENTRAL SEARCH REGION
    #
    # Ignore side rails.
    # ==================================================

    search_x_min = int(
        image_width * 0.20
    )

    search_x_max = int(
        image_width * 0.80
    )

    search_image = image[
        0:baseline_y + 1,
        search_x_min:search_x_max + 1
    ]


    # ==================================================
    # PASS 1
    # Coarse green segmentation
    # ==================================================

    hsv = cv2.cvtColor(
        search_image,
        cv2.COLOR_BGR2HSV
    )

    lower_green_coarse = np.array(
        [25, 35, 25]
    )

    upper_green_coarse = np.array(
        [100, 255, 255]
    )

    coarse_mask = cv2.inRange(
        hsv,
        lower_green_coarse,
        upper_green_coarse
    )


    # ----------------------------------------------
    # Morphological cleaning
    # ----------------------------------------------

    kernel_coarse = np.ones(
        (5, 5),
        np.uint8
    )

    coarse_mask = cv2.morphologyEx(
        coarse_mask,
        cv2.MORPH_OPEN,
        kernel_coarse
    )

    coarse_mask = cv2.morphologyEx(
        coarse_mask,
        cv2.MORPH_CLOSE,
        kernel_coarse
    )


    # ==================================================
    # CONNECTED COMPONENTS
    # ==================================================

    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            coarse_mask,
            connectivity=8
        )
    )

    if num_labels <= 1:
        return None


    candidate_labels = []

    for label in range(
        1,
        num_labels
    ):

        area = stats[
            label,
            cv2.CC_STAT_AREA
        ]

        if area >= 150:

            candidate_labels.append(
                label
            )


    if len(candidate_labels) == 0:
        return None


    # ----------------------------------------------
    # Combine coarse green regions
    # ----------------------------------------------

    clean_coarse_mask = np.zeros_like(
        coarse_mask
    )

    for label in candidate_labels:

        clean_coarse_mask[
            labels == label
        ] = 255


    coarse_y, coarse_x = np.where(
        clean_coarse_mask > 0
    )

    if len(coarse_y) == 0:
        return None


    # ==================================================
    # COARSE BOUNDING BOX
    # ==================================================

    coarse_x_min = int(
        coarse_x.min()
    )

    coarse_x_max = int(
        coarse_x.max()
    )

    coarse_y_min = int(
        coarse_y.min()
    )

    coarse_y_max = int(
        coarse_y.max()
    )

    coarse_width = (
        coarse_x_max
        - coarse_x_min
        + 1
    )

    coarse_height = (
        coarse_y_max
        - coarse_y_min
        + 1
    )


    # Very small detections are treated as
    # "no visible plant yet".
    if coarse_height < 80:
        return None


    # ==================================================
    # EXPAND REGION OF INTEREST
    # ==================================================

    horizontal_margin = int(
        coarse_width * 0.15
    )

    top_margin = int(
        coarse_height * 0.25
    )


    roi_x_min_local = max(
        0,
        coarse_x_min
        - horizontal_margin
    )

    roi_x_max_local = min(
        search_image.shape[1] - 1,
        coarse_x_max
        + horizontal_margin
    )

    roi_y_min = max(
        0,
        coarse_y_min
        - top_margin
    )

    roi_y_max = (
        baseline_y
    )


    # ==================================================
    # CROP
    # ==================================================

    crop = image[
        roi_y_min:roi_y_max + 1,
        search_x_min + roi_x_min_local:
        search_x_min + roi_x_max_local + 1
    ]


    # ==================================================
    # PASS 2
    # Sensitive detailed segmentation
    # ==================================================

    crop_hsv = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2HSV
    )

    lower_green_detail = np.array(
        [20, 20, 10]
    )

    upper_green_detail = np.array(
        [110, 255, 255]
    )

    detail_mask = cv2.inRange(
        crop_hsv,
        lower_green_detail,
        upper_green_detail
    )


    kernel_detail = np.ones(
        (3, 3),
        np.uint8
    )

    detail_mask = cv2.morphologyEx(
        detail_mask,
        cv2.MORPH_CLOSE,
        kernel_detail
    )


    # ==================================================
    # LARGEST CONNECTED COMPONENT
    #
    # Removes background fragments.
    # ==================================================

    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            detail_mask,
            connectivity=8
        )
    )

    if num_labels <= 1:
        return None


    component_areas = stats[
        1:,
        cv2.CC_STAT_AREA
    ]

    largest_component = (
        np.argmax(
            component_areas
        )
        + 1
    )

    largest_area = stats[
        largest_component,
        cv2.CC_STAT_AREA
    ]


    if largest_area < 300:
        return None


    plant_mask = np.zeros_like(
        detail_mask
    )

    plant_mask[
        labels == largest_component
    ] = 255


    # ==================================================
    # FIND HIGHEST PLANT PIXEL
    # ==================================================

    plant_y, plant_x = np.where(
        plant_mask > 0
    )

    if len(plant_y) == 0:
        return None


    top_y_original = (
        roi_y_min
        + int(
            plant_y.min()
        )
    )


    final_x_min = (
        search_x_min
        + roi_x_min_local
        + int(
            plant_x.min()
        )
    )

    final_x_max = (
        search_x_min
        + roi_x_min_local
        + int(
            plant_x.max()
        )
    )


    # ==================================================
    # FIXED-BASELINE HEIGHT
    # ==================================================

    plant_height = (
        baseline_y
        - top_y_original
        + 1
    )


    if plant_height < 80:
        return None


    return {

        "height":
            plant_height,

        "top_y":
            top_y_original,

        "x_min":
            final_x_min,

        "x_max":
            final_x_max,

        "area":
            largest_area
    }


# ==================================================
# STEP 2
# LOAD METADATA
# ==================================================

metadata_df = pd.read_csv(
    METADATA_FILE
)

print()

print(
    "Images to process:",
    len(metadata_df)
)


# ==================================================
# STEP 3
# MEASURE ALL IMAGES
# ==================================================

measurement_rows = []


for index, row in metadata_df.iterrows():

    image_path = PROJECT_ROOT / Path(row["image_path"].replace(chr(92), "/"))

    image = cv2.imread(
        str(
            image_path
        )
    )

    result_row = (
        row.to_dict()
    )


    # ----------------------------------------------
    # Image loading failed
    # ----------------------------------------------

    if image is None:

        result_row[
            "plant_height_px"
        ] = np.nan

        result_row[
            "detection_success"
        ] = False

        result_row[
            "top_y"
        ] = np.nan

        result_row[
            "plant_area_px"
        ] = np.nan


    else:

        measurement = (
            extract_plant_height(
                image,
                BASELINE_Y
            )
        )


        # ------------------------------------------
        # No plant detected
        # ------------------------------------------

        if measurement is None:

            result_row[
                "plant_height_px"
            ] = np.nan

            result_row[
                "detection_success"
            ] = False

            result_row[
                "top_y"
            ] = np.nan

            result_row[
                "plant_area_px"
            ] = np.nan


        # ------------------------------------------
        # Plant detected
        # ------------------------------------------

        else:

            result_row[
                "plant_height_px"
            ] = measurement[
                "height"
            ]

            result_row[
                "detection_success"
            ] = True

            result_row[
                "top_y"
            ] = measurement[
                "top_y"
            ]

            result_row[
                "plant_area_px"
            ] = measurement[
                "area"
            ]


    measurement_rows.append(
        result_row
    )


    # ----------------------------------------------
    # Progress
    # ----------------------------------------------

    if (
        (index + 1) % 50 == 0

        or

        index + 1
        == len(metadata_df)
    ):

        print(
            f"Processed "
            f"{index + 1} / "
            f"{len(metadata_df)} images"
        )


# ==================================================
# CREATE HEIGHT DATAFRAME
# ==================================================

height_df = pd.DataFrame(
    measurement_rows
)

height_df = height_df.sort_values(
    [
        "plant_id",
        "day"
    ]
).reset_index(
    drop=True
)


# ==================================================
# SAVE HEIGHT CSV
# ==================================================

height_df.to_csv(
    HEIGHT_OUTPUT_FILE,
    index=False
)


# ==================================================
# STEP 4
# QUALITY CONTROL
# ==================================================

height_df[
    "qc_status"
] = "ok"

height_df[
    "manual_check"
] = False

height_df[
    "qc_reason"
] = ""

height_df[
    "previous_valid_height_px"
] = np.nan

height_df[
    "height_change_px"
] = np.nan

height_df[
    "height_change_percent"
] = np.nan


# ==================================================
# CHECK EACH PLANT SEPARATELY
# ==================================================

for plant_id in height_df[
    "plant_id"
].unique():

    plant_indices = height_df[
        height_df[
            "plant_id"
        ] == plant_id
    ].sort_values(
        "day"
    ).index.tolist()


    # ----------------------------------------------
    # Find first successful detection
    # ----------------------------------------------

    valid_indices = [

        idx

        for idx in plant_indices

        if not pd.isna(
            height_df.loc[
                idx,
                "plant_height_px"
            ]
        )
    ]


    # ----------------------------------------------
    # Plant never detected at all
    # ----------------------------------------------

    if len(valid_indices) == 0:

        for idx in plant_indices:

            height_df.loc[
                idx,
                "qc_status"
            ] = "no_plant_detected"

        continue


    first_valid_day = int(
        height_df.loc[
            valid_indices[0],
            "day"
        ]
    )


    previous_valid_height = None


    # ==================================================
    # LOOP THROUGH DAYS
    # ==================================================

    for idx in plant_indices:

        day = int(
            height_df.loc[
                idx,
                "day"
            ]
        )

        current_height = (
            height_df.loc[
                idx,
                "plant_height_px"
            ]
        )


        # ==================================================
        # NO PLANT YET
        #
        # Normal.
        # No warning.
        # ==================================================

        if (
            pd.isna(
                current_height
            )

            and

            day
            < first_valid_day
        ):

            height_df.loc[
                idx,
                "qc_status"
            ] = "pre_emergence"

            continue


        # ==================================================
        # DETECTION FAILED AFTER EMERGENCE
        #
        # Manual check.
        # ==================================================

        if pd.isna(
            current_height
        ):

            height_df.loc[
                idx,
                "qc_status"
            ] = "check"

            height_df.loc[
                idx,
                "manual_check"
            ] = True

            height_df.loc[
                idx,
                "qc_reason"
            ] = (
                "Detection failed after "
                "plant was already visible"
            )

            continue


        # ==================================================
        # FIRST VALID MEASUREMENT
        # ==================================================

        current_height = float(
            current_height
        )

        if previous_valid_height is None:

            previous_valid_height = (
                current_height
            )

            continue


        # ==================================================
        # DAILY HEIGHT CHANGE
        # ==================================================

        change_px = (
            current_height
            - previous_valid_height
        )

        change_percent = (
            change_px
            / previous_valid_height
            * 100
        )


        height_df.loc[
            idx,
            "previous_valid_height_px"
        ] = previous_valid_height

        height_df.loc[
            idx,
            "height_change_px"
        ] = change_px

        height_df.loc[
            idx,
            "height_change_percent"
        ] = change_percent


        # ==================================================
        # ONLY FLAG CLEAR HEIGHT DECREASES
        #
        # Positive growth is NEVER flagged.
        # ==================================================

        if (
            change_px
            < -DECREASE_PIXEL_THRESHOLD

            and

            change_percent
            < -DECREASE_PERCENT_THRESHOLD
        ):

            height_df.loc[
                idx,
                "qc_status"
            ] = "check"

            height_df.loc[
                idx,
                "manual_check"
            ] = True

            height_df.loc[
                idx,
                "qc_reason"
            ] = (
                f"Plant height decreased by "
                f"{abs(change_percent):.1f}% "
                f"({abs(change_px):.0f} px)"
            )


        # ==================================================
        # Always update previous valid measurement
        # ==================================================

        previous_valid_height = (
            current_height
        )


# ==================================================
# SAVE REFINED QC CSV
# ==================================================

height_df.to_csv(
    QC_OUTPUT_FILE,
    index=False
)


# ==================================================
# MANUAL CHECK TABLE
# ==================================================

check_df = height_df[
    height_df[
        "manual_check"
    ] == True
].copy()


# ==================================================
# STEP 5
# CREATE QC OVERLAY IMAGES
# ==================================================

for _, row in check_df.iterrows():

    image_path = PROJECT_ROOT / Path(row["image_path"].replace(chr(92), "/"))

    image = cv2.imread(
        str(
            image_path
        )
    )

    if image is None:
        continue


    overlay = image.copy()

    image_height, image_width = (
        image.shape[:2]
    )


    # ----------------------------------------------
    # Fixed baseline
    # ----------------------------------------------

    cv2.line(
        overlay,

        (0, BASELINE_Y),

        (
            image_width - 1,
            BASELINE_Y
        ),

        (0, 255, 255),

        5
    )


    # ----------------------------------------------
    # Re-run measurement for visualization
    # ----------------------------------------------

    measurement = (
        extract_plant_height(
            image,
            BASELINE_Y
        )
    )


    if measurement is not None:

        cv2.rectangle(
            overlay,

            (
                measurement[
                    "x_min"
                ],
                measurement[
                    "top_y"
                ]
            ),

            (
                measurement[
                    "x_max"
                ],
                BASELINE_Y
            ),

            (0, 0, 255),

            6
        )


        cv2.putText(
            overlay,

            (
                f"Height: "
                f"{measurement['height']} px"
            ),

            (
                measurement[
                    "x_min"
                ],

                max(
                    measurement[
                        "top_y"
                    ] - 20,
                    40
                )
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            1.2,

            (0, 0, 255),

            3
        )


    else:

        cv2.putText(
            overlay,

            "NO PLANT DETECTED",

            (650, 150),

            cv2.FONT_HERSHEY_SIMPLEX,

            2,

            (0, 0, 255),

            5
        )


    # ----------------------------------------------
    # Manual check marker
    # ----------------------------------------------

    cv2.putText(
        overlay,

        "MANUAL CHECK",

        (50, 80),

        cv2.FONT_HERSHEY_SIMPLEX,

        1.7,

        (0, 0, 255),

        5
    )


    output_name = (
        f"{row['plant_id']}"
        f"_Day_{int(row['day']):03d}"
        f"_CHECK.png"
    )


    cv2.imwrite(
        str(
            QC_DIR
            / output_name
        ),
        overlay
    )


# ==================================================
# FINAL REPORT
# ==================================================

print(
    "\n================================"
)

print(
    "HEIGHT EXTRACTION + QC COMPLETE"
)

print(
    "================================"
)


print(
    "\nTotal images:",
    len(height_df)
)


print(
    "Successful detections:",
    int(
        height_df[
            "detection_success"
        ].sum()
    )
)


print(
    "Failed detections:",
    int(
        (
            height_df[
                "detection_success"
            ] == False
        ).sum()
    )
)


print(
    "\nQC status counts:"
)

print(
    height_df[
        "qc_status"
    ].value_counts()
)


print(
    "\nManual checks required:",
    len(check_df)
)


# ==================================================
# PRINT MANUAL CHECK LIST
# ==================================================

if len(check_df) == 0:

    print(
        "\nNo measurements require manual inspection."
    )

else:

    print(
        "\nPLEASE MANUALLY CHECK:\n"
    )

    for _, row in check_df.iterrows():

        if pd.isna(
            row[
                "plant_height_px"
            ]
        ):

            height_text = (
                "No height detected"
            )

        else:

            height_text = (
                f"{row['plant_height_px']:.0f} px"
            )


        print(
            f"{row['plant_id']} | "
            f"Day {int(row['day']):02d} | "
            f"{height_text} | "
            f"{row['qc_reason']}"
        )


# ==================================================
# FILE LOCATIONS
# ==================================================

print(
    "\nHeight measurements saved to:"
)

print(
    HEIGHT_OUTPUT_FILE
)


print(
    "\nRefined QC saved to:"
)

print(
    QC_OUTPUT_FILE
)


print(
    "\nQC images saved to:"
)

print(
    QC_DIR
)
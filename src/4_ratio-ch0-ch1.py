"""
Measure how much conceptual channel 1 (FC) occupies conceptual channel 0 (DFC).

Designed for the masks saved by:
    FBL_10results_SAVE_CH0_SPATIAL_MASKS.py
    RPA_10results_SAVE_CH1_SPATIAL_MASKS.py

The same spatial-analysis script can also be used for another dataset as long as
its two segmentation scripts save masks into the same conceptual folders:
    summary_calculations/spatial_masks/ch0/
    summary_calculations/spatial_masks/ch1/

Biological interpretation for the current 10_results dataset:
    ch0 = FBL / DFC mask
    ch1 = RPA194 / FC mask

For each ch1 object:
    fraction_inside_ch0 =
        pixels of that ch1 object overlapping its best ch0 object
        ---------------------------------------------------------
                     total pixels in that ch1 object

Only ch1 objects meeting MIN_CH1_FRACTION_INSIDE_CH0 are included.

For each ch0 object:
    fraction_occupied_by_ch1 =
        unique pixels from INCLUDED ch1 objects inside that ch0 object
        --------------------------------------------------------------
                         pixels in that ch0 object

Per cell:
    overall_ch0_fraction_occupied_by_ch1 =
        unique included ch1 pixels inside any ch0 object in that nucleus
        ----------------------------------------------------------------
                  total ch0-mask pixels in that nucleus

IMPORTANT:
The segmentation scripts also save the exact filtered nucleus-label image used
for each channel. Therefore this script can distinguish:
    - a true zero-object cell
from
    - a cell excluded from one channel analysis by saturation/QC.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger


logger.info("import ok")


# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------

# Change only this when switching datasets.
ROOT_FOLDER = "10_results/"

SUMMARY_FOLDER = os.path.join(
    ROOT_FOLDER,
    "summary_calculations",
)

NUCLEUS_MASK_FOLDER = os.path.join(
    ROOT_FOLDER,
    "napari_masking",
)

CH0_MASK_FOLDER = os.path.join(
    SUMMARY_FOLDER,
    "spatial_masks",
    "ch0",
)

CH1_MASK_FOLDER = os.path.join(
    SUMMARY_FOLDER,
    "spatial_masks",
    "ch1",
)

OUTPUT_FOLDER = os.path.join(
    SUMMARY_FOLDER,
    "spatial_overlap",
)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# A ch1/FC object must have at least this fraction of its area inside ONE ch0/DFC
# object to count as "inside".
#
# 0.50 = majority of the ch1 object is inside ch0
# 0.90 = nearly fully contained
# 1.00 = strict complete containment
MIN_CH1_FRACTION_INSIDE_CH0 = 0.90

# Recommended: do not report occupancy as a biological zero when the cell was
# excluded from either upstream channel analysis.
REQUIRE_CELL_VALID_IN_BOTH = True


# -----------------------------------------------------------------------------
# OUTPUTS
# -----------------------------------------------------------------------------

CH1_ALL_OBJECTS_CSV = os.path.join(
    OUTPUT_FOLDER,
    "ch1_all_objects_ch0_assignment.csv",
)

CH1_INSIDE_ONLY_CSV = os.path.join(
    OUTPUT_FOLDER,
    "ch1_objects_inside_ch0_only.csv",
)

CH0_OBJECT_OCCUPANCY_CSV = os.path.join(
    OUTPUT_FOLDER,
    "ch0_objects_occupied_by_ch1.csv",
)

PERCELL_SPATIAL_CSV = os.path.join(
    OUTPUT_FOLDER,
    "percell_ch0_ch1_spatial_occupancy.csv",
)

MERGED_PERCELL_INPUT = os.path.join(
    SUMMARY_FOLDER,
    "percell_channel0_channel1_merged.csv",
)

MERGED_WITH_SPATIAL_OUTPUT = os.path.join(
    SUMMARY_FOLDER,
    "percell_channel0_channel1_merged_with_spatial.csv",
)


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------

def condition_from_image_name(image_name):
    """
    Auto-parse both naming schemes already used in this project.

    20_results:
        A11_... -> A11

    10_results:
        C020 Male-PM_fbl-555... -> C020 Male
        F059-PM_fbl-555... -> F059
        G001_Control-fbl-555... -> G001_Control
        HWS-control_fbl-555... -> HWS-control
    """
    base = os.path.splitext(
        os.path.basename(str(image_name))
    )[0]

    # 20_results well/index naming.
    m = re.match(r"^([A-Ha-h]\d{2})_", base)
    if m:
        return m.group(1)

    # 10_results condition naming.
    condition = re.split(
        r"[_-]fbl-555",
        base,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    condition = re.sub(
        r"[-_ ]*PM$",
        "",
        condition,
        flags=re.IGNORECASE,
    )

    return condition.strip()


def majority_nonzero_label(values):
    """
    Return the most common non-zero integer label.
    Returns 0 when no non-zero labels are present.
    """
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    values = values.astype(np.int64, copy=False)
    values = values[values > 0]

    if values.size == 0:
        return 0

    labels, counts = np.unique(
        values,
        return_counts=True,
    )

    return int(labels[np.argmax(counts)])


def load_saved_role_masks(folder):
    """
    Read:
        <image>_labels.npy
        <image>_nuclei_used.npy

    Returns:
        dict[image_name] = {
            "labels_path": ...,
            "nuclei_used_path": ...
        }
    """
    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(
            f"Spatial-mask folder does not exist: {folder}"
        )

    labels = {}
    nuclei = {}

    for path in folder.glob("*_labels.npy"):
        name = path.name.removesuffix("_labels.npy")
        labels[name] = path

    for path in folder.glob("*_nuclei_used.npy"):
        name = path.name.removesuffix("_nuclei_used.npy")
        nuclei[name] = path

    names = sorted(
        set(labels) & set(nuclei)
    )

    missing_nuclei = sorted(
        set(labels) - set(nuclei)
    )

    missing_labels = sorted(
        set(nuclei) - set(labels)
    )

    if missing_nuclei:
        logger.warning(
            f"{len(missing_nuclei)} label image(s) in {folder} "
            "have no matching nuclei_used file."
        )

    if missing_labels:
        logger.warning(
            f"{len(missing_labels)} nuclei_used image(s) in {folder} "
            "have no matching label file."
        )

    if not names:
        raise FileNotFoundError(
            f"No matched *_labels.npy + *_nuclei_used.npy pairs found in {folder}"
        )

    return {
        name: {
            "labels_path": labels[name],
            "nuclei_used_path": nuclei[name],
        }
        for name in names
    }


def load_original_nucleus_masks(folder):
    """
    Read the original Napari nucleus masks:
        <image>_mask.npy
    """
    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(
            f"Nucleus mask folder does not exist: {folder}"
        )

    out = {}

    for path in folder.glob("*_mask.npy"):
        name = path.name.removesuffix("_mask.npy")
        out[name] = path

    if not out:
        raise FileNotFoundError(
            f"No *_mask.npy files found in {folder}"
        )

    return out



def load_nucleus_label_plane(path):
    """
    Load one Napari mask file and return ONLY the 2D nucleus-label plane.

    Your Napari mask files are stored as:
        mask_stack[0] = cell labels
        mask_stack[1] = nucleus labels

    Therefore a raw mask has shape like:
        (2, 1024, 1024)

    while the saved ch0/ch1 spatial masks are already 2D:
        (1024, 1024)

    This helper converts the original mask stack to the same 2D shape.
    """
    arr = np.load(
        path,
        allow_pickle=True,
    )

    if arr.ndim == 2:
        # Already a 2D nucleus-label image.
        return arr

    if arr.ndim == 3 and arr.shape[0] >= 2:
        # Existing pipeline convention:
        #   index 0 = cell mask
        #   index 1 = nucleus mask
        return arr[1]

    raise ValueError(
        f"Unexpected original mask shape for {path}: {arr.shape}. "
        "Expected (Y, X) or (2, Y, X)."
    )


def best_ch0_parent_for_ch1(ch1_object_mask, ch0_labels):
    """
    Find the ch0 object with the greatest pixel overlap with one ch1 object.
    """
    overlapping = ch0_labels[ch1_object_mask]
    overlapping = overlapping[overlapping > 0]

    if overlapping.size == 0:
        return 0, 0

    labels, counts = np.unique(
        overlapping,
        return_counts=True,
    )

    best_idx = int(np.argmax(counts))

    return (
        int(labels[best_idx]),
        int(counts[best_idx]),
    )


# -----------------------------------------------------------------------------
# IMAGE ANALYSIS
# -----------------------------------------------------------------------------

def analyze_image(
    image_name,
    ch0_labels,
    ch1_labels,
    original_nuclei,
    ch0_nuclei_used,
    ch1_nuclei_used,
):
    """
    Return:
        ch1_rows
        ch0_rows
        percell_rows
    """
    arrays = [
        ch0_labels,
        ch1_labels,
        original_nuclei,
        ch0_nuclei_used,
        ch1_nuclei_used,
    ]

    shapes = {
        tuple(arr.shape)
        for arr in arrays
    }

    if len(shapes) != 1:
        raise ValueError(
            f"{image_name}: mask shapes do not match: {sorted(shapes)}"
        )

    condition = condition_from_image_name(
        image_name
    )

    original_nucleus_ids = (
        np.unique(original_nuclei)
    )
    original_nucleus_ids = original_nucleus_ids[
        original_nucleus_ids > 0
    ]

    valid_ch0_nuclei = set(
        int(x)
        for x in np.unique(ch0_nuclei_used)
        if x > 0
    )

    valid_ch1_nuclei = set(
        int(x)
        for x in np.unique(ch1_nuclei_used)
        if x > 0
    )

    # -------------------------------------------------------------------------
    # ch1 -> ch0 object assignment
    # -------------------------------------------------------------------------

    ch1_rows = []

    ch1_ids = np.unique(ch1_labels)
    ch1_ids = ch1_ids[ch1_ids > 0]

    for ch1_id in ch1_ids:

        ch1_mask = (
            ch1_labels == ch1_id
        )

        ch1_area = int(
            np.count_nonzero(ch1_mask)
        )

        nucleus_number = majority_nonzero_label(
            original_nuclei[ch1_mask]
        )

        parent_ch0_id, overlap_px = (
            best_ch0_parent_for_ch1(
                ch1_mask,
                ch0_labels,
            )
        )

        fraction_inside = (
            float(overlap_px / ch1_area)
            if ch1_area > 0
            else np.nan
        )

        valid_in_ch0 = (
            nucleus_number in valid_ch0_nuclei
        )

        valid_in_ch1 = (
            nucleus_number in valid_ch1_nuclei
        )

        cell_valid_in_both = (
            valid_in_ch0
            and valid_in_ch1
        )

        passes_containment = (
            parent_ch0_id > 0
            and np.isfinite(fraction_inside)
            and fraction_inside
            >= MIN_CH1_FRACTION_INSIDE_CH0
        )

        included = (
            passes_containment
            and (
                cell_valid_in_both
                or not REQUIRE_CELL_VALID_IN_BOTH
            )
        )

        ch1_rows.append({
            "image_name": image_name,
            "condition": condition,
            "nucleus_number": nucleus_number,
            "ch1_object_id": int(ch1_id),
            "parent_ch0_object_id": int(parent_ch0_id),
            "ch1_area_px": ch1_area,
            "ch1_area_inside_best_ch0_px": int(overlap_px),
            "ch1_fraction_inside_ch0": fraction_inside,
            "ch1_percent_inside_ch0": 100.0 * fraction_inside,
            "passes_containment_threshold": bool(passes_containment),
            "included_in_ch0_occupancy": bool(included),
            "cell_valid_in_ch0_analysis": bool(valid_in_ch0),
            "cell_valid_in_ch1_analysis": bool(valid_in_ch1),
            "cell_valid_in_both": bool(cell_valid_in_both),
        })

    ch1_df = pd.DataFrame(ch1_rows)

    if ch1_df.empty:
        included_ch1_df = pd.DataFrame(
            columns=[
                "ch1_object_id",
                "parent_ch0_object_id",
                "nucleus_number",
            ]
        )
    else:
        included_ch1_df = ch1_df[
            ch1_df["included_in_ch0_occupancy"]
        ].copy()

    # -------------------------------------------------------------------------
    # Per-ch0 object occupancy
    # -------------------------------------------------------------------------

    ch0_rows = []

    ch0_ids = np.unique(ch0_labels)
    ch0_ids = ch0_ids[ch0_ids > 0]

    for ch0_id in ch0_ids:

        ch0_mask = (
            ch0_labels == ch0_id
        )

        ch0_area = int(
            np.count_nonzero(ch0_mask)
        )

        nucleus_number = majority_nonzero_label(
            original_nuclei[ch0_mask]
        )

        valid_in_ch0 = (
            nucleus_number in valid_ch0_nuclei
        )

        valid_in_ch1 = (
            nucleus_number in valid_ch1_nuclei
        )

        cell_valid_in_both = (
            valid_in_ch0
            and valid_in_ch1
        )

        if included_ch1_df.empty:
            assigned_ids = []
        else:
            assigned_ids = (
                included_ch1_df.loc[
                    included_ch1_df[
                        "parent_ch0_object_id"
                    ] == ch0_id,
                    "ch1_object_id",
                ]
                .astype(int)
                .tolist()
            )

        # Union of included ch1 pixels assigned to this ch0 object.
        ch1_union = np.zeros_like(
            ch0_mask,
            dtype=bool,
        )

        for ch1_id in assigned_ids:
            ch1_union |= (
                ch1_labels == ch1_id
            )

        union_inside_ch0 = (
            ch1_union
            & ch0_mask
        )

        occupied_px = int(
            np.count_nonzero(
                union_inside_ch0
            )
        )

        if (
            REQUIRE_CELL_VALID_IN_BOTH
            and not cell_valid_in_both
        ):
            fraction_occupied = np.nan
            percent_occupied = np.nan
        else:
            fraction_occupied = (
                float(occupied_px / ch0_area)
                if ch0_area > 0
                else np.nan
            )
            percent_occupied = (
                100.0 * fraction_occupied
                if np.isfinite(fraction_occupied)
                else np.nan
            )

        ch0_rows.append({
            "image_name": image_name,
            "condition": condition,
            "nucleus_number": nucleus_number,
            "ch0_object_id": int(ch0_id),
            "ch0_area_px": ch0_area,
            "n_ch1_objects_inside_ch0": int(len(assigned_ids)),
            "ch1_union_area_inside_ch0_px": occupied_px,
            "ch0_fraction_occupied_by_ch1": fraction_occupied,
            "ch0_percent_occupied_by_ch1": percent_occupied,
            "cell_valid_in_ch0_analysis": bool(valid_in_ch0),
            "cell_valid_in_ch1_analysis": bool(valid_in_ch1),
            "cell_valid_in_both": bool(cell_valid_in_both),
        })

    ch0_df = pd.DataFrame(ch0_rows)

    # -------------------------------------------------------------------------
    # Per-cell occupancy
    # -------------------------------------------------------------------------

    percell_rows = []

    for nucleus_number in original_nucleus_ids:

        nucleus_number = int(
            nucleus_number
        )

        nucleus_mask = (
            original_nuclei
            == nucleus_number
        )

        valid_in_ch0 = (
            nucleus_number in valid_ch0_nuclei
        )

        valid_in_ch1 = (
            nucleus_number in valid_ch1_nuclei
        )

        cell_valid_in_both = (
            valid_in_ch0
            and valid_in_ch1
        )

        ch0_in_nucleus = (
            (ch0_labels > 0)
            & nucleus_mask
        )

        ch0_area_total = int(
            np.count_nonzero(
                ch0_in_nucleus
            )
        )

        ch0_object_ids = np.unique(
            ch0_labels[nucleus_mask]
        )
        ch0_object_ids = ch0_object_ids[
            ch0_object_ids > 0
        ]

        # All ch1 objects in the nucleus, before containment filtering.
        ch1_object_ids_total = np.unique(
            ch1_labels[nucleus_mask]
        )
        ch1_object_ids_total = ch1_object_ids_total[
            ch1_object_ids_total > 0
        ]

        if included_ch1_df.empty:
            included_ids = []
        else:
            included_ids = (
                included_ch1_df.loc[
                    included_ch1_df[
                        "nucleus_number"
                    ] == nucleus_number,
                    "ch1_object_id",
                ]
                .astype(int)
                .tolist()
            )

        included_union = np.zeros_like(
            nucleus_mask,
            dtype=bool,
        )

        for ch1_id in included_ids:
            included_union |= (
                ch1_labels == ch1_id
            )

        included_inside_ch0 = (
            included_union
            & ch0_in_nucleus
        )

        ch1_inside_area_total = int(
            np.count_nonzero(
                included_inside_ch0
            )
        )

        if (
            REQUIRE_CELL_VALID_IN_BOTH
            and not cell_valid_in_both
        ):
            overall_fraction = np.nan
            overall_percent = np.nan
        else:
            overall_fraction = (
                float(
                    ch1_inside_area_total
                    / ch0_area_total
                )
                if ch0_area_total > 0
                else np.nan
            )

            overall_percent = (
                100.0 * overall_fraction
                if np.isfinite(overall_fraction)
                else np.nan
            )

        if ch0_df.empty:
            object_occ = np.array(
                [],
                dtype=float,
            )
        else:
            object_occ = (
                ch0_df.loc[
                    ch0_df[
                        "nucleus_number"
                    ] == nucleus_number,
                    "ch0_percent_occupied_by_ch1",
                ]
                .dropna()
                .to_numpy(dtype=float)
            )

        percell_rows.append({
            "image_name": image_name,
            "condition": condition,
            "nucleus_number": nucleus_number,
            "cell_valid_in_ch0_analysis": bool(valid_in_ch0),
            "cell_valid_in_ch1_analysis": bool(valid_in_ch1),
            "cell_valid_in_both": bool(cell_valid_in_both),
            "n_ch0_objects": int(len(ch0_object_ids)),
            "n_ch1_objects_total": int(len(ch1_object_ids_total)),
            "n_ch1_objects_inside_ch0": int(len(included_ids)),
            "n_ch1_objects_excluded_from_ch0": int(
                len(ch1_object_ids_total)
                - len(included_ids)
            ),
            "total_ch0_area_px": ch0_area_total,
            "total_included_ch1_area_inside_ch0_px": ch1_inside_area_total,
            "overall_ch0_fraction_occupied_by_ch1": overall_fraction,
            "overall_ch0_percent_occupied_by_ch1": overall_percent,
            "mean_ch0_percent_occupied_by_ch1": (
                float(np.mean(object_occ))
                if object_occ.size
                else np.nan
            ),
            "median_ch0_percent_occupied_by_ch1": (
                float(np.median(object_occ))
                if object_occ.size
                else np.nan
            ),
            "max_ch0_percent_occupied_by_ch1": (
                float(np.max(object_occ))
                if object_occ.size
                else np.nan
            ),
        })

    percell_df = pd.DataFrame(
        percell_rows
    )

    return (
        ch1_df,
        ch0_df,
        percell_df,
    )


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    logger.info(
        f"ch0 mask folder: {CH0_MASK_FOLDER}"
    )
    logger.info(
        f"ch1 mask folder: {CH1_MASK_FOLDER}"
    )

    ch0_files = load_saved_role_masks(
        CH0_MASK_FOLDER
    )

    ch1_files = load_saved_role_masks(
        CH1_MASK_FOLDER
    )

    original_nucleus_files = (
        load_original_nucleus_masks(
            NUCLEUS_MASK_FOLDER
        )
    )

    matched_names = sorted(
        set(ch0_files)
        & set(ch1_files)
        & set(original_nucleus_files)
    )

    if not matched_names:
        raise FileNotFoundError(
            "No image names were shared by ch0 masks, "
            "ch1 masks, and original nucleus masks."
        )

    missing_ch0 = sorted(
        set(ch1_files)
        - set(ch0_files)
    )

    missing_ch1 = sorted(
        set(ch0_files)
        - set(ch1_files)
    )

    if missing_ch0:
        logger.warning(
            f"{len(missing_ch0)} image(s) have ch1 masks but no ch0 masks."
        )

    if missing_ch1:
        logger.warning(
            f"{len(missing_ch1)} image(s) have ch0 masks but no ch1 masks."
        )

    logger.info(
        f"Analyzing {len(matched_names)} matched image(s)."
    )

    all_ch1 = []
    all_ch0 = []
    all_percell = []

    for image_name in matched_names:

        logger.info(
            f"spatial overlap: {image_name}"
        )

        ch0_labels = np.load(
            ch0_files[image_name]["labels_path"]
        )

        ch1_labels = np.load(
            ch1_files[image_name]["labels_path"]
        )

        ch0_nuclei_used = np.load(
            ch0_files[image_name]["nuclei_used_path"]
        )

        ch1_nuclei_used = np.load(
            ch1_files[image_name]["nuclei_used_path"]
        )

        original_nuclei = load_nucleus_label_plane(
            original_nucleus_files[image_name]
        )

        ch1_df, ch0_df, percell_df = (
            analyze_image(
                image_name=image_name,
                ch0_labels=ch0_labels,
                ch1_labels=ch1_labels,
                original_nuclei=original_nuclei,
                ch0_nuclei_used=ch0_nuclei_used,
                ch1_nuclei_used=ch1_nuclei_used,
            )
        )

        if not ch1_df.empty:
            all_ch1.append(ch1_df)

        if not ch0_df.empty:
            all_ch0.append(ch0_df)

        if not percell_df.empty:
            all_percell.append(percell_df)

    ch1_all_df = (
        pd.concat(
            all_ch1,
            ignore_index=True,
        )
        if all_ch1
        else pd.DataFrame()
    )

    ch0_all_df = (
        pd.concat(
            all_ch0,
            ignore_index=True,
        )
        if all_ch0
        else pd.DataFrame()
    )

    percell_all_df = pd.concat(
        all_percell,
        ignore_index=True,
    )

    ch1_all_df.to_csv(
        CH1_ALL_OBJECTS_CSV,
        index=False,
    )

    if ch1_all_df.empty:
        ch1_inside_df = (
            ch1_all_df.copy()
        )
    else:
        ch1_inside_df = (
            ch1_all_df.loc[
                ch1_all_df[
                    "included_in_ch0_occupancy"
                ]
            ]
            .copy()
        )

    ch1_inside_df.to_csv(
        CH1_INSIDE_ONLY_CSV,
        index=False,
    )

    ch0_all_df.to_csv(
        CH0_OBJECT_OCCUPANCY_CSV,
        index=False,
    )

    percell_all_df.to_csv(
        PERCELL_SPATIAL_CSV,
        index=False,
    )

    logger.info(
        f"Saved all ch1 assignments -> {CH1_ALL_OBJECTS_CSV}"
    )

    logger.info(
        f"Saved included ch1-only table -> {CH1_INSIDE_ONLY_CSV}"
    )

    logger.info(
        f"Saved ch0 occupancy table -> {CH0_OBJECT_OCCUPANCY_CSV}"
    )

    logger.info(
        f"Saved per-cell spatial table -> {PERCELL_SPATIAL_CSV}"
    )

    # -------------------------------------------------------------------------
    # Optional: attach spatial metrics to the existing merged per-cell table.
    # -------------------------------------------------------------------------

    if os.path.exists(
        MERGED_PERCELL_INPUT
    ):
        merged = pd.read_csv(
            MERGED_PERCELL_INPUT
        )

        spatial_cols = [
            c
            for c in percell_all_df.columns
            if c
            not in {
                "condition",
            }
        ]

        merged_with_spatial = (
            merged.merge(
                percell_all_df[
                    spatial_cols
                ],
                on=[
                    "image_name",
                    "nucleus_number",
                ],
                how="outer",
                validate="one_to_one",
            )
        )

        # Ensure condition exists even for cells that were only recovered
        # from the original nucleus mask.
        if "condition" not in merged_with_spatial.columns:
            merged_with_spatial[
                "condition"
            ] = merged_with_spatial[
                "image_name"
            ].apply(
                condition_from_image_name
            )
        else:
            missing_condition = (
                merged_with_spatial[
                    "condition"
                ].isna()
            )

            merged_with_spatial.loc[
                missing_condition,
                "condition",
            ] = (
                merged_with_spatial.loc[
                    missing_condition,
                    "image_name",
                ]
                .apply(
                    condition_from_image_name
                )
            )

        merged_with_spatial.to_csv(
            MERGED_WITH_SPATIAL_OUTPUT,
            index=False,
        )

        logger.info(
            "Saved existing per-cell table + spatial metrics -> "
            f"{MERGED_WITH_SPATIAL_OUTPUT}"
        )

    else:
        logger.warning(
            "Existing merged per-cell CSV was not found, so only the "
            "standalone spatial CSVs were written."
        )

    logger.info("spatial overlap analysis complete.")
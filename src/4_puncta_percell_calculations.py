"""
Generic two-channel per-cell aggregation + merge.

Designed for two related datasets where the BIOLOGICAL MARKER on channel 1
changes, but the channel roles stay the same.

Examples
--------
Dataset A:
    channel 0 = FBL
    channel 1 = NOP

Dataset B:
    channel 0 = FBL
    channel 1 = RPA

You should only need to change INPUT_FOLDER.

The script:
1. Finds the Otsu/larger-object feature CSV (conceptual ch0).
2. Finds the percentile/puncta feature CSV (conceptual ch1).
3. Reads the actual biological marker names from segmentation_channel_name.
4. Aggregates each object table to one row per image_name + nucleus_number.
5. Prefixes output columns with BOTH channel number and biological marker name.
6. Outer-merges channel 0 and channel 1 per-cell tables.

Stable outputs:
    percell_channel0.csv
    percell_channel1.csv
    percell_channel0_channel1_merged.csv

Example column prefixes:
    ch0_fbl_555_...
    ch1_nop_488_...

or:
    ch0_fbl_555_...
    ch1_rpa_488_...

Important limitation
--------------------
If a nucleus/cell has ZERO segmented objects in BOTH upstream object-level CSVs,
it cannot be reconstructed from those two CSVs alone.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger


logger.info("import ok")


# -----------------------------------------------------------------------------
# ONLY THING YOU SHOULD NORMALLY CHANGE
# -----------------------------------------------------------------------------

INPUT_FOLDER = "10_results/summary_calculations/"
OUTPUT_FOLDER = INPUT_FOLDER

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# -----------------------------------------------------------------------------
# CHANNEL ROLES
# -----------------------------------------------------------------------------
# IMPORTANT: ch0/ch1 below are CONCEPTUAL ANALYSIS ROLES, not necessarily the
# literal array indices stored in segmentation_channel_idx.
#
# ch0 = the Otsu / larger-object (nucleolar) segmentation output
# ch1 = the percentile / small-puncta segmentation output
#
# This lets the same merge script work when the actual image-stack indices are:
#   dataset A: FBL=1, NOP=2
#   dataset B: FBL=0, RPA=1
# or any other arrangement.
OBJECT_KIND_BY_CHANNEL = {
    0: "nucleoli",
    1: "puncta",
}


# -----------------------------------------------------------------------------
# OUTPUTS
# -----------------------------------------------------------------------------

CHANNEL0_OUTPUT = os.path.join(
    OUTPUT_FOLDER,
    "percell_channel0.csv",
)

CHANNEL1_OUTPUT = os.path.join(
    OUTPUT_FOLDER,
    "percell_channel1.csv",
)

MERGED_OUTPUT = os.path.join(
    OUTPUT_FOLDER,
    "percell_channel0_channel1_merged.csv",
)


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------

def sanitize_label(value):
    """
    Convert a marker/channel name into a safe lowercase column prefix.

    Examples:
        'fbl-555' -> 'fbl_555'
        'RPA-488' -> 'rpa_488'
    """
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = value.strip("_")
    return value or "unknown"


def normalize_condition_from_image_name(image_name: str) -> str:
    """
    Automatically parse condition/sample labels for BOTH naming schemes.

    20_results examples:
        A11_HWS Control Fibrillarin-555 Nopp140-488 DAPI-04
            -> A11
        B11_G001 Control_Fibrillarin-555 Nopp140-488 DAPI-01
            -> B11
        C11_C0200 PMFibrillarin-555 Nopp140-488 DAPI-02
            -> C11
        D11_F059 PMFibrillarin-555 Nopp140-488 DAPI-06
            -> D11

    10_results examples:
        C020 Male-PM_fbl-555_RPA194-488-01
            -> C020 Male
        F059-PM_fbl-555_RPA194-488-01
            -> F059
        G001_Control-fbl-555_RPA194-488-01
            -> G001_Control
        HWS-control_fbl-555_RPA194-488-01
            -> HWS-control

    Auto-detection:
      - If the basename starts with a 20_results well token such as A11_,
        use that first underscore-delimited token.
      - Otherwise use the 10_results parser.
    """
    base = os.path.splitext(os.path.basename(str(image_name)))[0]

    # 20_results naming: A11_..., B11_..., C11_..., etc.
    m = re.match(r"^([A-Ha-h]\d{2})_", base)
    if m:
        return m.group(1)

    # 10_results naming: condition text appears before the FBL channel token.
    condition = re.split(
        r"[_-]fbl-555",
        base,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    # Remove a trailing PM token when present.
    condition = re.sub(
        r"[-_ ]*PM$",
        "",
        condition,
        flags=re.IGNORECASE,
    )

    return condition.strip()

def inspect_candidate_csv(path):
    """
    Inspect a CSV and identify whether it is an upstream object-level feature table.

    We DO NOT use segmentation_channel_idx to decide conceptual ch0 vs ch1 because
    the literal stack indices differ between datasets.
    """
    try:
        header = pd.read_csv(path, nrows=50)
    except Exception:
        return None

    required = {
        "image_name",
        "nucleus_number",
    }

    if not required.issubset(header.columns):
        return None

    if "segmentation_channel_name" in header.columns:
        names = (
            header["segmentation_channel_name"]
            .dropna()
            .astype(str)
            .str.strip()
        )
        names = names[names != ""].unique().tolist()
    else:
        names = []

    channel_name = names[0] if names else "unknown"

    return {
        "path": str(path),
        "channel_name": channel_name,
        "columns": set(header.columns),
    }


def find_channel_inputs(folder):
    """
    Find the two upstream object-level CSVs by ANALYSIS ROLE rather than literal
    segmentation_channel_idx.

    Conceptual ch0:
        Otsu/larger-object output. Prefer filenames containing
        'nucleoli_features' and NOT 'puncta'.

    Conceptual ch1:
        percentile/small-puncta output. Prefer filenames containing
        'puncta_features'.

    Marker identity is read later from segmentation_channel_name, so the same
    script works for FBL+NOP and FBL+RPA simply by changing INPUT_FOLDER.
    """
    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(f"Input folder does not exist: {folder}")

    ch0_candidates = []
    ch1_candidates = []

    for path in sorted(folder.glob("*.csv")):
        lower = path.name.lower()

        # Ignore downstream/diagnostic CSVs.
        if "percell" in lower:
            continue
        if "merged" in lower:
            continue
        if "grid_search" in lower:
            continue
        if "combination_summary" in lower:
            continue

        info = inspect_candidate_csv(path)
        if info is None:
            continue

        # Role 1: small-puncta / percentile output.
        if "puncta_features" in lower:
            ch1_candidates.append(info)
            continue

        # Role 0: larger-object / nucleolar Otsu output.
        if "nucleoli_features" in lower:
            ch0_candidates.append(info)
            continue

    if len(ch0_candidates) == 0:
        raise FileNotFoundError(
            f"Could not find the conceptual channel-0/Otsu feature CSV in {folder}.\n\n"
            "Expected an object-level CSV whose filename contains 'nucleoli_features'.\n"
            "Examples:\n"
            "  nucleoli_features.csv\n"
            "  fbl_nucleoli_features.csv\n"
        )

    if len(ch1_candidates) == 0:
        raise FileNotFoundError(
            f"Could not find the conceptual channel-1/puncta feature CSV in {folder}.\n\n"
            "Expected an object-level CSV whose filename contains 'puncta_features'.\n"
            "Examples:\n"
            "  rpa_puncta_features.csv\n"
            "  nop_puncta_features.csv\n"
        )

    if len(ch0_candidates) > 1:
        names = "\n  - ".join(item["path"] for item in ch0_candidates)
        raise RuntimeError(
            "Found MULTIPLE possible channel-0/Otsu feature CSVs:\n  - " + names +
            "\n\nMove/archive the extra old output so the script does not guess."
        )

    if len(ch1_candidates) > 1:
        names = "\n  - ".join(item["path"] for item in ch1_candidates)
        raise RuntimeError(
            "Found MULTIPLE possible channel-1/puncta feature CSVs:\n  - " + names +
            "\n\nMove/archive the extra old output so the script does not guess."
        )

    return ch0_candidates[0], ch1_candidates[0]


def require_columns(df, path):
    required = {
        "image_name",
        "nucleus_number",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{os.path.basename(path)} is missing required column(s): "
            + ", ".join(sorted(missing))
        )


def get_marker_name(df, channel_idx):
    """
    Read the biological marker name from the upstream table.
    """
    if "segmentation_channel_name" not in df.columns:
        return f"channel_{channel_idx}"

    values = (
        df["segmentation_channel_name"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    values = values[values != ""].unique().tolist()

    if not values:
        return f"channel_{channel_idx}"

    if len(values) > 1:
        raise ValueError(
            f"Channel {channel_idx} CSV contains multiple segmentation_channel_name "
            f"values: {values}"
        )

    return values[0]


def clean_feature_name(col, object_kind):
    """
    Both upstream scripts historically use nucleoli_* internally.

    For channel 1, translate that prefix to puncta_* in the final per-cell table.
    """
    if object_kind == "puncta" and col.startswith("nucleoli_"):
        return "puncta_" + col.removeprefix("nucleoli_")

    return col


def aggregate_channel_to_per_cell(
    df,
    *,
    channel_idx,
    marker_name,
    object_kind,
):
    """
    Collapse one object-level table to one row per image + nucleus.

    Output columns are prefixed with:
        ch{channel_idx}_{marker_name}_

    Examples:
        ch0_fbl_555_n_nucleoli
        ch1_nop_488_n_puncta
        ch1_rpa_488_n_puncta
    """
    df = df.copy()

    keys = [
        "image_name",
        "nucleus_number",
    ]

    marker_slug = sanitize_label(marker_name)
    prefix = f"ch{channel_idx}_{marker_slug}"

    # -------------------------------------------------------------------------
    # Nucleus-level values repeated across every object row
    # -------------------------------------------------------------------------

    nucleus_first_cols = [
        c for c in [
            "nucleus_size",
            "nucleus_std",
            "nucleus_cv",
            "nucleus_skew",
            "nucleus_coi1_intensity_mean",
            "nucleus_coi2_intensity_mean",
            "segmentation_channel_idx",
            "primary_measure_channel_idx",
            "secondary_measure_channel_idx",
            "segmentation_channel_name",
            "primary_measure_channel_name",
            "secondary_measure_channel_name",
        ]
        if c in df.columns
    ]

    if nucleus_first_cols:
        first_df = (
            df.groupby(keys, as_index=False)[nucleus_first_cols]
            .first()
        )
    else:
        first_df = df[keys].drop_duplicates().copy()

    first_df = first_df.rename(
        columns={
            c: f"{prefix}_{c}"
            for c in nucleus_first_cols
        }
    )

    # -------------------------------------------------------------------------
    # Mean of all numeric object-level features
    # -------------------------------------------------------------------------

    numeric_cols = (
        df.select_dtypes(include="number")
        .columns
        .tolist()
    )

    excluded_numeric = {
        "nucleus_number",
        "nucleoli_label",
        "segmentation_channel_idx",
        "primary_measure_channel_idx",
        "secondary_measure_channel_idx",
    }

    excluded_numeric.update(
        c
        for c in nucleus_first_cols
        if c in df.columns
        and pd.api.types.is_numeric_dtype(df[c])
    )

    object_numeric_cols = [
        c
        for c in numeric_cols
        if c not in excluded_numeric
        and "coords" not in c.lower()
    ]

    if object_numeric_cols:
        means = (
            df.groupby(keys, as_index=False)[object_numeric_cols]
            .mean()
        )

        means = means.rename(
            columns={
                c: (
                    f"{prefix}_"
                    f"{clean_feature_name(c, object_kind)}_mean"
                )
                for c in object_numeric_cols
            }
        )

        per_cell = first_df.merge(
            means,
            on=keys,
            how="outer",
            validate="one_to_one",
        )
    else:
        per_cell = first_df

    # -------------------------------------------------------------------------
    # Object count per nucleus
    # -------------------------------------------------------------------------

    count_col = (
        f"{prefix}_n_nucleoli"
        if object_kind == "nucleoli"
        else f"{prefix}_n_puncta"
    )

    counts = (
        df.groupby(keys)
        .size()
        .reset_index(name=count_col)
    )

    per_cell = per_cell.merge(
        counts,
        on=keys,
        how="outer",
        validate="one_to_one",
    )

    # -------------------------------------------------------------------------
    # Additional summaries matching your previous per-nucleus quant workflow
    # -------------------------------------------------------------------------

    summary_specs = {
        "nucleoli_area": [
            "sum",
            "median",
            "max",
            "std",
        ],
        "nucleoli_intensity_mean": [
            "median",
            "max",
        ],
        "nucleoli_intensity_mean_in_coi2": [
            "median",
            "max",
        ],
        "nucleoli_mass_coi1": [
            "sum",
            "median",
            "max",
        ],
        "nucleoli_cv": [
            "median",
            "max",
        ],
        "nucleoli_skew": [
            "median",
            "max",
        ],
    }

    for raw_col, funcs in summary_specs.items():

        if raw_col not in df.columns:
            continue

        tmp = (
            df.groupby(keys)[raw_col]
            .agg(funcs)
            .reset_index()
        )

        pretty_name = clean_feature_name(
            raw_col,
            object_kind,
        )

        rename = {}

        for func in funcs:
            suffix = "sd" if func == "std" else func

            rename[func] = (
                f"{prefix}_{pretty_name}_{suffix}"
            )

        tmp = tmp.rename(columns=rename)

        per_cell = per_cell.merge(
            tmp,
            on=keys,
            how="left",
            validate="one_to_one",
        )

    return per_cell, count_col, prefix


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    channel0_info, channel1_info = find_channel_inputs(
        INPUT_FOLDER
    )

    logger.info(
        f"CHANNEL 0 input -> {channel0_info['path']}"
    )
    logger.info(
        f"CHANNEL 1 input -> {channel1_info['path']}"
    )

    ch0_obj = pd.read_csv(
        channel0_info["path"]
    )

    ch1_obj = pd.read_csv(
        channel1_info["path"]
    )

    require_columns(
        ch0_obj,
        channel0_info["path"],
    )

    require_columns(
        ch1_obj,
        channel1_info["path"],
    )

    ch0_name = get_marker_name(
        ch0_obj,
        0,
    )

    ch1_name = get_marker_name(
        ch1_obj,
        1,
    )

    logger.info(
        f"Detected channel 0 biological marker: {ch0_name}"
    )

    logger.info(
        f"Detected channel 1 biological marker: {ch1_name}"
    )

    logger.info(
        f"Channel 0 object rows: {len(ch0_obj):,}"
    )

    logger.info(
        f"Channel 1 object rows: {len(ch1_obj):,}"
    )

    # -------------------------------------------------------------------------
    # Aggregate each channel independently to per-cell
    # -------------------------------------------------------------------------

    ch0_cell, ch0_count_col, ch0_prefix = (
        aggregate_channel_to_per_cell(
            ch0_obj,
            channel_idx=0,
            marker_name=ch0_name,
            object_kind=OBJECT_KIND_BY_CHANNEL[0],
        )
    )

    ch1_cell, ch1_count_col, ch1_prefix = (
        aggregate_channel_to_per_cell(
            ch1_obj,
            channel_idx=1,
            marker_name=ch1_name,
            object_kind=OBJECT_KIND_BY_CHANNEL[1],
        )
    )

    ch0_cell.to_csv(
        CHANNEL0_OUTPUT,
        index=False,
    )

    ch1_cell.to_csv(
        CHANNEL1_OUTPUT,
        index=False,
    )

    logger.info(
        f"Saved channel 0 per-cell table -> {CHANNEL0_OUTPUT}"
    )

    logger.info(
        f"Saved channel 1 per-cell table -> {CHANNEL1_OUTPUT}"
    )

    # -------------------------------------------------------------------------
    # Merge exact same nucleus/cell across the two channel analyses
    # -------------------------------------------------------------------------

    keys = [
        "image_name",
        "nucleus_number",
    ]

    ch0_keys = set(
        map(
            tuple,
            ch0_cell[keys].to_numpy(),
        )
    )

    ch1_keys = set(
        map(
            tuple,
            ch1_cell[keys].to_numpy(),
        )
    )

    logger.info(
        f"Channel 0 nuclei/cells: {len(ch0_keys):,}"
    )

    logger.info(
        f"Channel 1 nuclei/cells: {len(ch1_keys):,}"
    )

    logger.info(
        f"Present in BOTH: {len(ch0_keys & ch1_keys):,}"
    )

    logger.info(
        f"Channel 0 only: {len(ch0_keys - ch1_keys):,}"
    )

    logger.info(
        f"Channel 1 only: {len(ch1_keys - ch0_keys):,}"
    )

    merged = ch0_cell.merge(
        ch1_cell,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    merged["present_in_channel0_output"] = (
        merged["_merge"]
        .isin(["both", "left_only"])
    )

    merged["present_in_channel1_output"] = (
        merged["_merge"]
        .isin(["both", "right_only"])
    )

    merged = merged.drop(
        columns="_merge"
    )

    # A cell present in one object table but absent from the other has
    # zero segmented objects in the absent channel.
    merged[ch0_count_col] = (
        merged[ch0_count_col]
        .fillna(0)
        .astype(int)
    )

    merged[ch1_count_col] = (
        merged[ch1_count_col]
        .fillna(0)
        .astype(int)
    )

    merged["condition"] = (
        merged["image_name"]
        .apply(normalize_condition_from_image_name)
    )

    merged["total_segmented_objects"] = (
        merged[ch0_count_col]
        + merged[ch1_count_col]
    )

    # Store marker identities explicitly in every row for traceability.
    merged["channel0_marker"] = ch0_name
    merged["channel1_marker"] = ch1_name

    # -------------------------------------------------------------------------
    # Put identifying columns first
    # -------------------------------------------------------------------------

    front = [
        "image_name",
        "nucleus_number",
        "condition",
        "channel0_marker",
        "channel1_marker",
        "present_in_channel0_output",
        "present_in_channel1_output",
        ch0_count_col,
        ch1_count_col,
        "total_segmented_objects",
    ]

    front = [
        c
        for c in front
        if c in merged.columns
    ]

    rest = [
        c
        for c in merged.columns
        if c not in front
    ]

    merged = merged[
        front + rest
    ]

    merged = (
        merged.sort_values(
            [
                "image_name",
                "nucleus_number",
            ]
        )
        .reset_index(drop=True)
    )

    merged.to_csv(
        MERGED_OUTPUT,
        index=False,
    )

    logger.info(
        f"Saved merged per-cell table -> {MERGED_OUTPUT}"
    )

    logger.info(
        f"Final merged nuclei/cells: {len(merged):,}"
    )

    logger.info(
        f"Final marker pairing: "
        f"channel 0 = {ch0_name} | "
        f"channel 1 = {ch1_name}"
    )

    logger.info("pipeline complete.")
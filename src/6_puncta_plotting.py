"""
Plot the merged per-cell output from the generic two-analysis pipeline.

Works for either:
    FBL + NOP
or:
    FBL + RPA

Normally only change ROOT_FOLDER.
"""

import os
import re
import itertools

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from loguru import logger
from scipy import stats

logger.info("import ok")

plt.rcParams.update({"font.size": 14})
sns.set_palette("Paired")


# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------

ROOT_FOLDER = "20_results/"

input_folder = os.path.join(ROOT_FOLDER, "summary_calculations")
output_folder = os.path.join(ROOT_FOLDER, "plotting")
os.makedirs(output_folder, exist_ok=True)

INPUT_CSV = os.path.join(
    input_folder,
    "percell_channel0_channel1_merged_with_spatial.csv",
)

PLOT_DIR = os.path.join(
    output_folder,
    "percell_channel0_channel1_selected_features_with_spatial",
)
os.makedirs(PLOT_DIR, exist_ok=True)


# -----------------------------------------------------------------------------
# CONDITION LABELING
# -----------------------------------------------------------------------------

# Usually leave empty. Add entries only if you want prettier labels.
CONDITION_MAP = {}

# None = preserve the order conditions appear in the CSV.
CONDITION_ORDER = None


# -----------------------------------------------------------------------------
# FEATURE SELECTION
# -----------------------------------------------------------------------------
#
# THIS IS THE MAIN MODULAR SECTION.
#
# Delete/comment out any lines you do NOT want plotted.
#
# Selectors are generic, so the same script works for:
#     10_results: ch0 = FBL, ch1 = RPA
#     20_results: ch0 = FBL, ch1 = NOP
#
# "ch0:..." automatically resolves to the actual ch0 marker prefix.
# "ch1:..." automatically resolves to the actual ch1 marker prefix.
# "spatial:..." refers to the spatial-occupancy columns directly.
# "combined:..." refers to non-channel-specific merged columns.
#
# -----------------------------------------------------------------------------


FEATURES_TO_PLOT = [

    # =========================================================================
    # CH0 — NUCLEUS-LEVEL FEATURES
    # =========================================================================
    "ch0:nucleus_size",
    "ch0:nucleus_std",
    "ch0:nucleus_cv",
    "ch0:nucleus_skew",
    "ch0:nucleus_coi1_intensity_mean",
    "ch0:nucleus_coi2_intensity_mean",


    # =========================================================================
    # CH0 — OBJECT COUNT
    # =========================================================================
    "ch0:n_nucleoli",


    # =========================================================================
    # CH0 — OBJECT MORPHOLOGY: MEAN PER CELL
    # =========================================================================
    "ch0:nucleoli_area_mean",
    "ch0:nucleoli_eccentricity_mean",
    "ch0:nucleoli_major_axis_length_mean",
    "ch0:nucleoli_minor_axis_length_mean",
    "ch0:nucleoli_orientation_mean",
    "ch0:nucleoli_perimeter_mean",
    "ch0:nucleoli_perimeter_crofton_mean",
    "ch0:nucleoli_solidity_mean",
    "ch0:nucleoli_convex_area_mean",
    "ch0:nucleoli_bbox_area_mean",
    "ch0:nucleoli_extent_mean",
    "ch0:nucleoli_aspect_ratio_mean",
    "ch0:nucleoli_circularity_mean",
    "ch0:nucleoli_compactness_mean",
    "ch0:nucleoli_equiv_diameter_mean",
    "ch0:nucleoli_perimeter_ratio_mean",


    # =========================================================================
    # CH0 — OBJECT INTENSITY / HETEROGENEITY: MEAN PER CELL
    # =========================================================================
    # NOTE: "...intensity_mean_mean" is not a typo.
    # The first "mean" is the object metric, the second is averaging objects/cell.
    "ch0:nucleoli_intensity_mean_mean",
    "ch0:nucleoli_intensity_mean_in_coi2_mean",
    "ch0:nucleoli_cv_mean",
    "ch0:nucleoli_skew_mean",
    "ch0:coi1_partition_coeff_mean",
    "ch0:coi2_partition_coeff_mean",
    "ch0:nucleoli_enrichment_coi1_mean",
    "ch0:nucleoli_mass_coi1_mean",
    "ch0:nucleoli_area_fraction_of_nucleus_mean",


    # =========================================================================
    # CH0 — DISTRIBUTION SUMMARIES ACROSS OBJECTS IN EACH CELL
    # =========================================================================
    "ch0:nucleoli_area_sum",
    "ch0:nucleoli_area_median",
    "ch0:nucleoli_area_max",
    "ch0:nucleoli_area_sd",

    "ch0:nucleoli_intensity_mean_median",
    "ch0:nucleoli_intensity_mean_max",

    "ch0:nucleoli_intensity_mean_in_coi2_median",
    "ch0:nucleoli_intensity_mean_in_coi2_max",

    "ch0:nucleoli_mass_coi1_sum",
    "ch0:nucleoli_mass_coi1_median",
    "ch0:nucleoli_mass_coi1_max",

    "ch0:nucleoli_cv_median",
    "ch0:nucleoli_cv_max",

    "ch0:nucleoli_skew_median",
    "ch0:nucleoli_skew_max",


    # =========================================================================
    # CH0 — HU MOMENT / SHAPE DESCRIPTORS
    # =========================================================================
    # "ch0:nucleoli_moments_hu-0_mean",
    # "ch0:nucleoli_moments_hu-1_mean",
    # "ch0:nucleoli_moments_hu-2_mean",
    # "ch0:nucleoli_moments_hu-3_mean",
    # "ch0:nucleoli_moments_hu-4_mean",
    # "ch0:nucleoli_moments_hu-5_mean",
    # "ch0:nucleoli_moments_hu-6_mean",

    # "ch0:nucleoli_moments_hu-0_log_mean",
    # "ch0:nucleoli_moments_hu-1_log_mean",
    # "ch0:nucleoli_moments_hu-2_log_mean",
    # "ch0:nucleoli_moments_hu-3_log_mean",
    # "ch0:nucleoli_moments_hu-4_log_mean",
    # "ch0:nucleoli_moments_hu-5_log_mean",
    # "ch0:nucleoli_moments_hu-6_log_mean",

    # "ch0:nucleoli_hu_log_norm_mean",


    # =========================================================================
    # CH0 — BOUNDING-BOX POSITION FEATURES
    # Usually not biologically useful, but these ARE available.
    # Delete these first if you do not care about object position.
    # =========================================================================
    # "ch0:nucleoli_bbox-0_mean",
    # "ch0:nucleoli_bbox-1_mean",
    # "ch0:nucleoli_bbox-2_mean",
    # "ch0:nucleoli_bbox-3_mean",


    # =========================================================================
    # CH1 — NUCLEUS-LEVEL FEATURES
    # =========================================================================
    "ch1:nucleus_size",
    "ch1:nucleus_std",
    "ch1:nucleus_cv",
    "ch1:nucleus_skew",
    "ch1:nucleus_coi1_intensity_mean",
    "ch1:nucleus_coi2_intensity_mean",


    # =========================================================================
    # CH1 — OBJECT COUNT
    # =========================================================================
    "ch1:n_puncta",


    # =========================================================================
    # CH1 — OBJECT MORPHOLOGY: MEAN PER CELL
    # =========================================================================
    "ch1:puncta_area_mean",
    "ch1:puncta_eccentricity_mean",
    "ch1:puncta_major_axis_length_mean",
    "ch1:puncta_minor_axis_length_mean",
    "ch1:puncta_orientation_mean",
    "ch1:puncta_perimeter_mean",
    "ch1:puncta_perimeter_crofton_mean",
    "ch1:puncta_solidity_mean",
    "ch1:puncta_convex_area_mean",
    "ch1:puncta_bbox_area_mean",
    "ch1:puncta_extent_mean",
    "ch1:puncta_aspect_ratio_mean",
    "ch1:puncta_circularity_mean",
    "ch1:puncta_compactness_mean",
    "ch1:puncta_equiv_diameter_mean",
    "ch1:puncta_perimeter_ratio_mean",


    # =========================================================================
    # CH1 — OBJECT INTENSITY / HETEROGENEITY: MEAN PER CELL
    # =========================================================================
    "ch1:puncta_intensity_mean_mean",
    "ch1:puncta_intensity_mean_in_coi2_mean",
    "ch1:puncta_cv_mean",
    "ch1:puncta_skew_mean",
    "ch1:coi1_partition_coeff_mean",
    "ch1:coi2_partition_coeff_mean",
    "ch1:puncta_enrichment_coi1_mean",
    "ch1:puncta_mass_coi1_mean",
    "ch1:puncta_area_fraction_of_nucleus_mean",


    # =========================================================================
    # CH1 — DISTRIBUTION SUMMARIES ACROSS OBJECTS IN EACH CELL
    # =========================================================================
    "ch1:puncta_area_sum",
    "ch1:puncta_area_median",
    "ch1:puncta_area_max",
    "ch1:puncta_area_sd",

    "ch1:puncta_intensity_mean_median",
    "ch1:puncta_intensity_mean_max",

    "ch1:puncta_intensity_mean_in_coi2_median",
    "ch1:puncta_intensity_mean_in_coi2_max",

    "ch1:puncta_mass_coi1_sum",
    "ch1:puncta_mass_coi1_median",
    "ch1:puncta_mass_coi1_max",

    "ch1:puncta_cv_median",
    "ch1:puncta_cv_max",

    "ch1:puncta_skew_median",
    "ch1:puncta_skew_max",


    # =========================================================================
    # CH1 — HU MOMENT / SHAPE DESCRIPTORS
    # =========================================================================
    # "ch1:puncta_moments_hu-0_mean",
    # "ch1:puncta_moments_hu-1_mean",
    # "ch1:puncta_moments_hu-2_mean",
    # "ch1:puncta_moments_hu-3_mean",
    # "ch1:puncta_moments_hu-4_mean",
    # "ch1:puncta_moments_hu-5_mean",
    # "ch1:puncta_moments_hu-6_mean",

    # "ch1:puncta_moments_hu-0_log_mean",
    # "ch1:puncta_moments_hu-1_log_mean",
    # "ch1:puncta_moments_hu-2_log_mean",
    # "ch1:puncta_moments_hu-3_log_mean",
    # "ch1:puncta_moments_hu-4_log_mean",
    # "ch1:puncta_moments_hu-5_log_mean",
    # "ch1:puncta_moments_hu-6_log_mean",

    # "ch1:puncta_hu_log_norm_mean",


    # =========================================================================
    # CH1 — BOUNDING-BOX POSITION FEATURES
    # =========================================================================
    # "ch1:puncta_bbox-0_mean",
    # "ch1:puncta_bbox-1_mean",
    # "ch1:puncta_bbox-2_mean",
    # "ch1:puncta_bbox-3_mean",


    # =========================================================================
    # SPATIAL OCCUPANCY — KEEP THESE
    # =========================================================================
    # Counts:
    "spatial:n_ch0_objects",
    "spatial:n_ch1_objects_total",
    "spatial:n_ch1_objects_inside_ch0",
    "spatial:n_ch1_objects_excluded_from_ch0",

    # Total pixel areas:
    "spatial:total_ch0_area_px",
    "spatial:total_included_ch1_area_inside_ch0_px",

    # MAIN PER-CELL OCCUPANCY READOUT:
    "spatial:overall_ch0_fraction_occupied_by_ch1",
    "spatial:overall_ch0_percent_occupied_by_ch1",

    # Summaries across individual ch0 objects within each cell:
    "spatial:mean_ch0_percent_occupied_by_ch1",
    "spatial:median_ch0_percent_occupied_by_ch1",
    "spatial:max_ch0_percent_occupied_by_ch1",


    # =========================================================================
    # OPTIONAL COMBINED METRIC
    # =========================================================================
    "combined:total_segmented_objects",
]


# If True, print every numeric column actually present in the CSV to the console.
PRINT_AVAILABLE_NUMERIC_COLUMNS = True


# -----------------------------------------------------------------------------
# NUMERIC COLUMN INVENTORY FILTERS
# -----------------------------------------------------------------------------
# These only control the optional printed inventory of numeric columns.
# They do NOT change FEATURES_TO_PLOT.

EXCLUDE_EXACT = {
    "nucleus_number",
    "present_in_channel0_output",
    "present_in_channel1_output",
    "total_segmented_objects",
}

EXCLUDE_CONTAINS = [
    "segmentation_channel_idx",
    "primary_measure_channel_idx",
    "secondary_measure_channel_idx",
]


# -----------------------------------------------------------------------------
# STATS CONFIG
# -----------------------------------------------------------------------------

ANNOTATE_STATS = True
STAT_TEST = "mannwhitney"
P_ADJ_METHOD = "fdr_bh"
MAX_PAIRS_TO_SHOW = 3
HIDE_NS = False
MIN_N_PER_GROUP = 2

USE_CUSTOM_COMPARISONS = False
CUSTOM_COMPARISONS = [
    # ("control", "treated"),
]


# -----------------------------------------------------------------------------
# PLOT STYLE
# -----------------------------------------------------------------------------

PLOT_TYPE = "violin"
SHOW_POINTS = True
POINT_SIZE = 5
POINT_ALPHA = 0.45
POINT_JITTER = 0.25
SHOW_OUTLIERS = False
FIGSIZE = (8, 5)
DPI = 300


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------

def sanitize_filename(s):
    s = str(s).strip()
    s = re.sub(r"[^\w\-_\. ]", "_", s)
    return s.replace(" ", "_")[:180]


def condition_from_image_name(image_name):
    """
    Automatically parse condition/sample labels for BOTH datasets.

    20_results:
        A11_HWS Control Fibrillarin-555 Nopp140-488 DAPI-04 -> A11
        B11_G001 Control_Fibrillarin-555 Nopp140-488 DAPI-01 -> B11
        C11_C0200 PMFibrillarin-555 Nopp140-488 DAPI-02 -> C11
        D11_F059 PMFibrillarin-555 Nopp140-488 DAPI-06 -> D11

    10_results:
        C020 Male-PM_fbl-555_RPA194-488-01 -> C020 Male
        F059-PM_fbl-555_RPA194-488-01 -> F059
        G001_Control-fbl-555_RPA194-488-01 -> G001_Control
        HWS-control_fbl-555_RPA194-488-01 -> HWS-control
    """
    base = os.path.splitext(os.path.basename(str(image_name)))[0]

    # 20_results: first token is the experimental index/condition.
    m = re.match(r"^([A-Ha-h]\d{2})_", base)
    if m:
        return m.group(1)

    # 10_results: keep the biological condition before the FBL channel suffix.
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

def relabel_condition(value):
    s = str(value).strip()

    if s in CONDITION_MAP:
        return CONDITION_MAP[s]

    upper_map = {
        str(k).strip().upper(): v
        for k, v in CONDITION_MAP.items()
    }

    return upper_map.get(s.upper(), s)


def load_merged_percell(input_csv):
    df = pd.read_csv(input_csv)

    required = {
        "image_name",
        "nucleus_number",
        "condition",
        "channel0_marker",
        "channel1_marker",
        "overall_ch0_percent_occupied_by_ch1",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{os.path.basename(input_csv)} is missing required column(s): "
            + ", ".join(sorted(missing))
        )

    # Recompute condition from image_name so the plot does not depend on an
    # older merged CSV having used the correct condition parser.
    df["condition_raw"] = df["image_name"].apply(condition_from_image_name)
    df["condition"] = df["condition_raw"].apply(relabel_condition)

    ch0 = df["channel0_marker"].dropna().astype(str).unique().tolist()
    ch1 = df["channel1_marker"].dropna().astype(str).unique().tolist()

    logger.info(f"Detected channel 0 marker(s): {ch0}")
    logger.info(f"Detected channel 1 marker(s): {ch1}")

    return df


def get_condition_order(df):
    if CONDITION_ORDER is not None:
        present = set(df["condition"].dropna())
        return [c for c in CONDITION_ORDER if c in present]

    return (
        df["condition"]
        .dropna()
        .drop_duplicates()
        .tolist()
    )


def resolve_feature_selector(df, selector):
    """
    Convert a generic selector into the exact column in this dataset.

    Examples
    --------
    ch0:n_nucleoli
        -> ch0_fbl_555_n_nucleoli

    ch1:n_puncta
        -> ch1_rpa_488_n_puncta
        OR ch1_nop_488_n_puncta

    spatial:overall_ch0_percent_occupied_by_ch1
        -> overall_ch0_percent_occupied_by_ch1
    """
    selector = str(selector).strip()

    if ":" not in selector:
        return selector if selector in df.columns else None

    role, feature = selector.split(":", 1)
    role = role.strip().lower()
    feature = feature.strip()

    if role == "ch0":
        candidates = [
            c for c in df.columns
            if c.startswith("ch0_")
            and c.endswith("_" + feature)
        ]

    elif role == "ch1":
        candidates = [
            c for c in df.columns
            if c.startswith("ch1_")
            and c.endswith("_" + feature)
        ]

    elif role in {"spatial", "combined"}:
        candidates = [
            feature
        ] if feature in df.columns else []

    else:
        raise ValueError(
            f"Unknown feature selector role '{role}' in '{selector}'. "
            "Use ch0:, ch1:, spatial:, or combined:."
        )

    if len(candidates) == 0:
        return None

    if len(candidates) > 1:
        raise ValueError(
            f"Selector '{selector}' matched multiple columns: {candidates}"
        )

    return candidates[0]


def resolve_requested_features(df):
    """
    Resolve FEATURES_TO_PLOT and report anything not present in this dataset.
    """
    resolved = []
    missing = []

    for selector in FEATURES_TO_PLOT:
        col = resolve_feature_selector(
            df,
            selector,
        )

        if col is None:
            missing.append(selector)
        elif col not in resolved:
            resolved.append(col)

    if missing:
        logger.warning(
            "Requested feature selectors not present in this dataset "
            f"({len(missing)} skipped):\n  - "
            + "\n  - ".join(missing)
        )

    return resolved


def get_all_numeric_features(df):
    numeric = df.select_dtypes(include="number").columns.tolist()

    features = []

    for col in numeric:
        if col in EXCLUDE_EXACT:
            continue
        if any(term in col for term in EXCLUDE_CONTAINS):
            continue
        if "coords" in col.lower():
            continue

        features.append(col)

    return features


def p_to_stars(p):
    if pd.isna(p):
        return "ns"
    if p < 0.0001:
        return "****"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def benjamini_hochberg(pvalues):
    """
    Benjamini-Hochberg FDR correction using NumPy only.

    Returns adjusted p-values in the same order as the input.
    """
    pvalues = np.asarray(pvalues, dtype=float)

    if pvalues.size == 0:
        return np.asarray([], dtype=float)

    order = np.argsort(pvalues)
    ranked = pvalues[order]

    n = len(ranked)
    ranks = np.arange(1, n + 1, dtype=float)

    adjusted_ranked = ranked * n / ranks

    # Enforce monotonicity from largest rank back to smallest.
    adjusted_ranked = np.minimum.accumulate(
        adjusted_ranked[::-1]
    )[::-1]

    adjusted_ranked = np.clip(
        adjusted_ranked,
        0.0,
        1.0,
    )

    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked

    return adjusted


def get_comparisons(order, df):
    valid_conditions = set(df["condition"].dropna().unique())

    if USE_CUSTOM_COMPARISONS:
        return [
            (a, b)
            for a, b in CUSTOM_COMPARISONS
            if a in valid_conditions
            and b in valid_conditions
            and a != b
        ]

    valid_order = [c for c in order if c in valid_conditions]
    return list(itertools.combinations(valid_order, 2))


def run_pairwise_stats(
    df,
    feature,
    order,
    test=STAT_TEST,
    min_n=MIN_N_PER_GROUP,
):
    rows = []

    for c1, c2 in get_comparisons(order, df):

        g1 = df.loc[df["condition"] == c1, feature].dropna().values
        g2 = df.loc[df["condition"] == c2, feature].dropna().values

        if len(g1) < min_n or len(g2) < min_n:
            statistic = np.nan
            pvalue = np.nan

        elif test == "mannwhitney":
            statistic, pvalue = stats.mannwhitneyu(
                g1,
                g2,
                alternative="two-sided",
            )

        elif test == "welch":
            statistic, pvalue = stats.ttest_ind(
                g1,
                g2,
                equal_var=False,
                nan_policy="omit",
            )

        else:
            raise ValueError(
                "STAT_TEST must be 'mannwhitney' or 'welch'"
            )

        rows.append({
            "feature": feature,
            "group1": c1,
            "group2": c2,
            "n1": len(g1),
            "n2": len(g2),
            "statistic": statistic,
            "pvalue": pvalue,
            "mean1": np.mean(g1) if len(g1) else np.nan,
            "mean2": np.mean(g2) if len(g2) else np.nan,
            "median1": np.median(g1) if len(g1) else np.nan,
            "median2": np.median(g2) if len(g2) else np.nan,
        })

    out = pd.DataFrame(rows)

    if out.empty:
        return out

    out["pvalue_adj"] = np.nan
    valid = out["pvalue"].notna()

    if valid.any():
        if P_ADJ_METHOD != "fdr_bh":
            raise ValueError(
                "Without statsmodels, P_ADJ_METHOD currently supports only 'fdr_bh'."
            )

        out.loc[valid, "pvalue_adj"] = benjamini_hochberg(
            out.loc[valid, "pvalue"].to_numpy()
        )

    out["stars"] = out["pvalue_adj"].apply(p_to_stars)

    return out


def add_pairwise_annotations(ax, pairwise_df, order, y_values):
    if pairwise_df.empty:
        return

    dfp = pairwise_df.copy()

    if HIDE_NS:
        dfp = dfp[dfp["stars"] != "ns"].copy()

    if dfp.empty:
        return

    dfp = (
        dfp.sort_values("pvalue_adj", na_position="last")
        .head(MAX_PAIRS_TO_SHOW)
    )

    y_vals = np.asarray(y_values, dtype=float)
    y_vals = y_vals[np.isfinite(y_vals)]

    if len(y_vals) == 0:
        y_max = 1.0
        y_min = 0.0
    else:
        y_max = np.max(y_vals)
        y_min = np.min(y_vals)

    y_range = y_max - y_min

    if not np.isfinite(y_range) or y_range == 0:
        y_range = max(abs(y_max), 1.0)

    h = 0.05 * y_range
    start = y_max + 0.08 * y_range
    pos_lookup = {cond: i for i, cond in enumerate(order)}

    for idx, (_, row) in enumerate(dfp.iterrows()):

        if row["group1"] not in pos_lookup or row["group2"] not in pos_lookup:
            continue

        x1 = pos_lookup[row["group1"]]
        x2 = pos_lookup[row["group2"]]

        if x1 > x2:
            x1, x2 = x2, x1

        y = start + idx * (1.8 * h)

        ax.plot(
            [x1, x1, x2, x2],
            [y, y + h, y + h, y],
            lw=1.2,
            c="black",
        )

        ax.text(
            (x1 + x2) / 2,
            y + h,
            row["stars"],
            ha="center",
            va="bottom",
            fontsize=12,
        )

    ax.set_ylim(
        top=start + (len(dfp) + 2) * (1.8 * h)
    )


def plot_feature_by_condition(df, feature, save_dir, order):
    if feature not in df.columns:
        return
    if df[feature].notna().sum() == 0:
        return

    fig, ax = plt.subplots(figsize=FIGSIZE)

    if PLOT_TYPE == "violin":
        sns.violinplot(
            data=df,
            x="condition",
            y=feature,
            order=order,
            inner=None,
            color="gray",
            ax=ax,
            zorder=1,
        )

    elif PLOT_TYPE == "box":
        sns.boxplot(
            data=df,
            x="condition",
            y=feature,
            order=order,
            showfliers=SHOW_OUTLIERS,
            color="lightgray",
            ax=ax,
            zorder=1,
        )

    else:
        raise ValueError("PLOT_TYPE must be 'violin' or 'box'")

    if SHOW_POINTS:
        sns.stripplot(
            data=df,
            x="condition",
            y=feature,
            order=order,
            color="black",
            alpha=POINT_ALPHA,
            size=POINT_SIZE,
            jitter=POINT_JITTER,
            ax=ax,
            zorder=2,
        )

    ax.set_title(feature)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    sns.despine(ax=ax)

    if ANNOTATE_STATS:
        pairwise_df = run_pairwise_stats(
            df=df,
            feature=feature,
            order=order,
        )

        add_pairwise_annotations(
            ax=ax,
            pairwise_df=pairwise_df,
            order=order,
            y_values=df[feature].dropna().values,
        )

    fig.tight_layout()

    out = os.path.join(
        save_dir,
        f"{sanitize_filename(feature)}.png",
    )

    fig.savefig(
        out,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.1,
    )

    plt.close(fig)


def save_reports(df, features, order):

    with open(
        os.path.join(PLOT_DIR, "columns_in_merged_percell_with_spatial_csv.txt"),
        "w",
        encoding="utf-8",
    ) as f:
        for col in df.columns:
            f.write(col + "\n")

    with open(
        os.path.join(PLOT_DIR, "condition_mapping_used.txt"),
        "w",
        encoding="utf-8",
    ) as f:
        pairs = (
            df[["condition_raw", "condition"]]
            .drop_duplicates()
        )

        for _, row in pairs.iterrows():
            f.write(
                f"{row['condition_raw']} -> {row['condition']}\n"
            )

    with open(
        os.path.join(PLOT_DIR, "marker_pairing.txt"),
        "w",
        encoding="utf-8",
    ) as f:

        ch0 = (
            df["channel0_marker"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        ch1 = (
            df["channel1_marker"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        f.write(f"channel 0 marker(s): {ch0}\n")
        f.write(f"channel 1 marker(s): {ch1}\n")

    if ANNOTATE_STATS:
        stats_rows = []

        for feature in features:
            if feature not in df.columns or df[feature].notna().sum() == 0:
                continue

            pairwise_df = run_pairwise_stats(
                df=df,
                feature=feature,
                order=order,
            )

            if not pairwise_df.empty:
                stats_rows.append(pairwise_df)

        if stats_rows:
            stats_df = pd.concat(
                stats_rows,
                ignore_index=True,
            )

            stats_df.to_csv(
                os.path.join(
                    PLOT_DIR,
                    "pairwise_stats_all_features.csv",
                ),
                index=False,
            )


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    logger.info(f"Loading merged per-cell CSV: {INPUT_CSV}")

    df = load_merged_percell(INPUT_CSV)
    order = get_condition_order(df)

    if PRINT_AVAILABLE_NUMERIC_COLUMNS:
        numeric_cols = get_all_numeric_features(df)
        print("\n" + "=" * 80)
        print("NUMERIC COLUMNS ACTUALLY PRESENT IN THIS CSV")
        print("=" * 80)
        for col in numeric_cols:
            print(col)
        print("=" * 80 + "\n")

    features = resolve_requested_features(df)

    if not features:
        raise ValueError(
            "None of the requested FEATURES_TO_PLOT were found. "
            "Check the printed numeric-column inventory."
        )

    logger.info(f"Conditions: {order}")
    logger.info(f"Found {len(features)} numeric features to plot.")
    logger.info(f"Stats test: {STAT_TEST}")

    save_reports(
        df,
        features,
        order,
    )

    for feature in features:
        plot_feature_by_condition(
            df=df,
            feature=feature,
            save_dir=PLOT_DIR,
            order=order,
        )

    logger.info(f"Done. Plots saved in: {PLOT_DIR}")
import os
import re
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from loguru import logger

logger.info("import ok")

plt.rcParams.update({"font.size": 14})
sns.set_palette("Paired")

input_folder = "results/summary_calculations/"
output_folder = "results/plotting/"
os.makedirs(output_folder, exist_ok=True)

INPUT_CSV = os.path.join(input_folder, "nucleoli_features.csv")
PLOT_DIR = os.path.join(output_folder, "pernucleus_by_condition_allfeatures")
os.makedirs(PLOT_DIR, exist_ok=True)


def normalize_condition_from_image_name(image_name: str) -> str:
    base = os.path.splitext(os.path.basename(str(image_name)))[0]
    return base.split("-")[0].strip().upper()


def sanitize_filename(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[^\w\-_\. ]", "_", s)
    s = s.replace(" ", "_")
    return s[:180]


def load_object_level(input_csv):
    df = pd.read_csv(input_csv)

    if "image_name" not in df.columns:
        raise ValueError("Expected an 'image_name' column in nucleoli_features.csv.")
    if "nucleus_number" not in df.columns:
        raise ValueError("Expected a 'nucleus_number' column in nucleoli_features.csv.")

    df["condition"] = df["image_name"].apply(normalize_condition_from_image_name)
    df["condition"] = df["condition"].astype(str).str.strip()

    return df


def aggregate_to_per_nucleus(df):
    """
    Collapse object-level nucleoli rows into one row per nucleus.
    If 1 nucleus = 1 cell in your system, this is effectively per-cell.
    """
    group_cols = ["image_name", "nucleus_number", "condition"]

    # columns that are already nucleus-level in the raw object table
    first_cols = [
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

    # nucleolus-level features: mean per nucleus
    mean_cols = [
        c for c in [
            "nucleoli_area",
            "nucleoli_eccentricity",
            "nucleoli_aspect_ratio",
            "nucleoli_circularity",
            "nucleoli_compactness",
            "nucleoli_equiv_diameter",
            "nucleoli_cv",
            "nucleoli_skew",
            "nucleoli_intensity_mean",
            "nucleoli_intensity_mean_in_coi2",
            "coi2_partition_coeff",
            "coi1_partition_coeff",
            "nucleoli_area_fraction_of_nucleus",
            "nucleoli_enrichment_coi1",
            "nucleoli_mass_coi1",
        ]
        if c in df.columns
    ]

    agg_dict = {c: "first" for c in first_cols}
    agg_dict.update({c: "mean" for c in mean_cols})

    per_nucleus = df.groupby(group_cols, as_index=False).agg(agg_dict)

    # number of nucleoli per nucleus
    counts = (
        df.groupby(group_cols)
        .size()
        .reset_index(name="n_nucleoli")
    )
    per_nucleus = per_nucleus.merge(counts, on=group_cols, how="left")

    # extra summaries for biologically useful per-cell/per-nucleus interpretation
    summary_specs = {
        "nucleoli_area": ["sum", "median", "max", "std"],
        "nucleoli_intensity_mean": ["median", "max"],
        "nucleoli_intensity_mean_in_coi2": ["median", "max"],
        "nucleoli_mass_coi1": ["sum", "median", "max"],
        "nucleoli_cv": ["median", "max"],
        "nucleoli_skew": ["median", "max"],
    }

    for col, funcs in summary_specs.items():
        if col not in df.columns:
            continue

        tmp = (
            df.groupby(group_cols)[col]
            .agg(funcs)
            .reset_index()
        )

        rename_map = {}
        for f in funcs:
            if f == "sum":
                rename_map[f] = f"{col}_sum"
            elif f == "median":
                rename_map[f] = f"{col}_median"
            elif f == "max":
                rename_map[f] = f"{col}_max"
            elif f == "std":
                rename_map[f] = f"{col}_sd"
            else:
                rename_map[f] = f"{col}_{f}"

        tmp = tmp.rename(columns=rename_map)
        per_nucleus = per_nucleus.merge(tmp, on=group_cols, how="left")

    return per_nucleus


def get_all_numeric_features(df, meta_cols=None):
    if meta_cols is None:
        meta_cols = set()
    numeric = df.select_dtypes(include="number").columns.tolist()
    numeric = [c for c in numeric if c not in meta_cols]
    numeric = [c for c in numeric if "coords" not in c.lower()]
    return numeric


def plot_feature_grid(df, features, save_dir, order=None, ncols=2, nrows=3):
    """
    Save plots as multiple PNG pages, each with nrows x ncols subplots.
    """
    per_page = ncols * nrows
    total_pages = (len(features) + per_page - 1) // per_page

    for page_idx in range(total_pages):
        start = page_idx * per_page
        subset = features[start:start + per_page]

        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 14))
        axes = axes.flatten()

        for j, feat in enumerate(subset):
            ax = axes[j]

            if feat not in df.columns or df[feat].notna().sum() == 0:
                ax.axis("off")
                continue

            sns.violinplot(
                data=df, x="condition", y=feat,
                order=order, inner=None, color="gray", ax=ax, zorder=1
            )
            sns.stripplot(
                data=df, x="condition", y=feat,
                order=order, color="black", alpha=0.45,
                size=4, jitter=0.25, ax=ax, zorder=2
            )

            ax.set_title(feat)
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=45)
            sns.despine(ax=ax)

        for k in range(len(subset), per_page):
            axes[k].axis("off")

        fig.tight_layout()

        out = os.path.join(save_dir, f"feature_grid_page_{page_idx+1}_of_{total_pages}.png")
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)


if __name__ == "__main__":
    logger.info(f"Loading object-level CSV: {INPUT_CSV}")
    df_obj = load_object_level(INPUT_CSV)

    logger.info("Aggregating to one row per nucleus...")
    df = aggregate_to_per_nucleus(df_obj)

    per_nucleus_csv = os.path.join(input_folder, "pernucleus_all_features.csv")
    df.to_csv(per_nucleus_csv, index=False)
    logger.info(f"Saved per-nucleus CSV -> {per_nucleus_csv}")

    order = sorted(df["condition"].dropna().unique().tolist())
    logger.info(f"Conditions after fix: {order}")

    inv = os.path.join(PLOT_DIR, "columns_in_pernucleus_all_features.txt")
    with open(inv, "w") as f:
        for c in df.columns:
            f.write(c + "\n")
    logger.info(f"Wrote column inventory -> {inv}")

    meta_cols = {"image_name", "nucleus_number", "condition"}
    features = get_all_numeric_features(df, meta_cols=meta_cols)

    logger.info(f"Found {len(features)} numeric features to plot.")
    plot_feature_grid(df, features, PLOT_DIR, order=order, ncols=2, nrows=3)

    logger.info(f"Done. Plots saved in: {PLOT_DIR}")
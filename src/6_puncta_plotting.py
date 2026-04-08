import os
import re
import itertools
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from loguru import logger
from scipy import stats
from statsmodels.stats.multitest import multipletests

logger.info("import ok")

plt.rcParams.update({'font.size': 14})
sns.set_palette('Paired')

# ----------------------------
# CONFIG
# ----------------------------
input_folder = 'results/summary_calculations/'
output_folder = 'results/plotting/'
os.makedirs(output_folder, exist_ok=True)

# point this to the aggregated file you want to plot
INPUT_CSV = os.path.join(input_folder, 'pernucleus_all_features.csv')

# where plots go
PLOT_DIR = os.path.join(output_folder, 'pernucleus_by_condition_allfeatures')
os.makedirs(PLOT_DIR, exist_ok=True)

# ----------------------------
# CONDITION RELABELING
# ----------------------------
# edit these to your real labels
CONDITION_MAP = {
    "A1": "0161-pseudo-ctrl",
    "B1": "020-experimental",
    "F01": "VC-LCL-ctrl",
    # example:
    # "A1": "control",
    # "B1": "drug_1",
    # "F01": "drug_2",
    # "F1": "drug_2",
}

# optional manual order after relabeling
# set to None to auto-sort alphabetically
CONDITION_ORDER = ["VC-LCL-ctrl","0161-pseudo-ctrl","020-experimental"]
# example:
# CONDITION_ORDER = ["control", "drug_1", "drug_2"]

# ----------------------------
# STATS CONFIG
# ----------------------------
ANNOTATE_STATS = True

# choose one:
#   "mannwhitney"  -> scipy.stats.mannwhitneyu
#   "welch"        -> scipy.stats.ttest_ind(equal_var=False)
STAT_TEST = "mannwhitney"

# multiple-testing correction across pairwise comparisons per feature
P_ADJ_METHOD = "fdr_bh"

# draw at most this many pairwise brackets per plot
MAX_PAIRS_TO_SHOW = 3

# whether to hide non-significant labels
HIDE_NS = False

# minimum n per condition required to run a test
MIN_N_PER_GROUP = 2

# if True, only annotate these comparisons (cleaner)
# comparisons should use the RELABELED names, not raw well IDs
USE_CUSTOM_COMPARISONS = False
CUSTOM_COMPARISONS = [
    # ("control", "drug_1"),
    # ("control", "drug_2"),
]

# if False, plot all numeric columns except meta columns
# if True, only plot the listed features
USE_FEATURE_ALLOWLIST = False
FEATURE_ALLOWLIST = [
    # "n_nucleoli",
    # "nucleoli_area_sum",
    # "nucleoli_area_median",
    # "nucleoli_intensity_mean",
]

# ----------------------------
# PLOT STYLE CONFIG
# ----------------------------
# choose: "violin" or "box"
PLOT_TYPE = "box"

# whether to overlay individual points
SHOW_POINTS = True
POINT_SIZE = 5
POINT_ALPHA = 0.45
POINT_JITTER = 0.25

# boxplot-specific
SHOW_OUTLIERS = False

# ----------------------------
# HELPERS
# ----------------------------
def sanitize_filename(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[^\w\-_\. ]", "_", s)
    s = s.replace(" ", "_")
    return s[:180]


def relabel_condition(val: str) -> str:
    """
    Standardize condition names and apply user-defined relabeling.
    Handles things like F01 vs F1 by normalizing first.
    """
    s = str(val).strip().upper()

    m = re.fullmatch(r"([A-Z]+)0*([0-9]+)", s)
    if m:
        normalized = f"{m.group(1)}{int(m.group(2))}"
    else:
        normalized = s

    if s in CONDITION_MAP:
        return CONDITION_MAP[s]
    if normalized in CONDITION_MAP:
        return CONDITION_MAP[normalized]

    return normalized


def load_aggregated(input_csv):
    df = pd.read_csv(input_csv)

    if 'condition' not in df.columns:
        raise ValueError(f"Expected a 'condition' column in {os.path.basename(input_csv)}")

    df['condition'] = df['condition'].astype(str).str.strip()
    df['condition_raw'] = df['condition']
    df['condition'] = df['condition'].apply(relabel_condition)

    return df


def get_all_numeric_features(df, meta_cols=None):
    if meta_cols is None:
        meta_cols = set()

    numeric = df.select_dtypes(include='number').columns.tolist()
    numeric = [c for c in numeric if c not in meta_cols]
    numeric = [c for c in numeric if 'coords' not in c.lower()]
    return numeric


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


def get_comparisons(order, df, condition_col="condition"):
    valid_conditions = set(df[condition_col].dropna().unique())

    if USE_CUSTOM_COMPARISONS:
        comps = []
        for a, b in CUSTOM_COMPARISONS:
            if a in valid_conditions and b in valid_conditions and a != b:
                comps.append((a, b))
        return comps

    valid_order = [c for c in order if c in valid_conditions]
    return list(itertools.combinations(valid_order, 2))


def run_pairwise_stats(
    df,
    feature,
    order,
    condition_col="condition",
    test="mannwhitney",
    min_n=2
):
    rows = []
    comparisons = get_comparisons(order, df, condition_col=condition_col)

    for c1, c2 in comparisons:
        g1 = df.loc[df[condition_col] == c1, feature].dropna().values
        g2 = df.loc[df[condition_col] == c2, feature].dropna().values

        if len(g1) < min_n or len(g2) < min_n:
            stat, p = np.nan, np.nan
        else:
            if test == "mannwhitney":
                stat, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
            elif test == "welch":
                stat, p = stats.ttest_ind(g1, g2, equal_var=False, nan_policy="omit")
            else:
                raise ValueError("STAT_TEST must be 'mannwhitney' or 'welch'")

        rows.append({
            "feature": feature,
            "group1": c1,
            "group2": c2,
            "n1": len(g1),
            "n2": len(g2),
            "statistic": stat,
            "pvalue": p,
            "mean1": np.mean(g1) if len(g1) else np.nan,
            "mean2": np.mean(g2) if len(g2) else np.nan,
            "median1": np.median(g1) if len(g1) else np.nan,
            "median2": np.median(g2) if len(g2) else np.nan,
        })

    out = pd.DataFrame(rows)

    if not out.empty and out["pvalue"].notna().any():
        valid = out["pvalue"].notna()
        padj = np.full(len(out), np.nan)
        padj_valid = multipletests(out.loc[valid, "pvalue"], method=P_ADJ_METHOD)[1]
        padj[valid] = padj_valid
        out["pvalue_adj"] = padj
        out["stars"] = out["pvalue_adj"].apply(p_to_stars)
    else:
        out["pvalue_adj"] = np.nan
        out["stars"] = "ns"

    return out


def add_pairwise_annotations(ax, pairwise_df, order, y_values):
    if pairwise_df.empty:
        return

    dfp = pairwise_df.copy()

    if HIDE_NS:
        dfp = dfp[dfp["stars"] != "ns"].copy()

    if dfp.empty:
        return

    dfp = dfp.sort_values("pvalue_adj", na_position="last").head(MAX_PAIRS_TO_SHOW)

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

        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.2, c="black")
        ax.text(
            (x1 + x2) / 2,
            y + h,
            row["stars"],
            ha="center",
            va="bottom",
            fontsize=12
        )

    ax.set_ylim(top=start + (len(dfp) + 2) * (1.8 * h))


def plot_feature_by_condition(df, feature, save_dir, order=None):
    if feature not in df.columns:
        return
    if df[feature].notna().sum() == 0:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    # ----------------------------
    # PLOT TYPE SWITCH
    # ----------------------------
    if PLOT_TYPE == "violin":
        sns.violinplot(
            data=df, x='condition', y=feature,
            order=order,
            inner=None,
            color='gray',
            ax=ax,
            zorder=1
        )

    elif PLOT_TYPE == "box":
        sns.boxplot(
            data=df, x='condition', y=feature,
            order=order,
            showfliers=SHOW_OUTLIERS,
            color='lightgray',
            ax=ax,
            zorder=1
        )

    else:
        raise ValueError("PLOT_TYPE must be 'violin' or 'box'")

    # ----------------------------
    # OPTIONAL POINTS OVERLAY
    # ----------------------------
    if SHOW_POINTS:
        sns.stripplot(
            data=df, x='condition', y=feature,
            order=order,
            color='black',
            alpha=POINT_ALPHA,
            size=POINT_SIZE,
            jitter=POINT_JITTER,
            ax=ax,
            zorder=2
        )
    ax.set_title(feature)
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=45)
    sns.despine(ax=ax)

    if ANNOTATE_STATS and order is not None:
        pairwise_df = run_pairwise_stats(
            df=df,
            feature=feature,
            order=order,
            condition_col="condition",
            test=STAT_TEST,
            min_n=MIN_N_PER_GROUP
        )

        add_pairwise_annotations(
            ax=ax,
            pairwise_df=pairwise_df,
            order=order,
            y_values=df[feature].dropna().values
        )

    fig.tight_layout()
    out = os.path.join(save_dir, f'{sanitize_filename(feature)}.png')
    fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)


def plot_all_features_by_condition(df, features, save_dir, order=None):
    col_report_path = os.path.join(save_dir, "columns_in_input_csv.txt")
    with open(col_report_path, "w") as f:
        f.write(f"Columns in {os.path.basename(INPUT_CSV)}:\n")
        for c in df.columns:
            f.write(f"{c}\n")
    logger.info(f"Saved column inventory -> {col_report_path}")

    condition_report_path = os.path.join(save_dir, "condition_mapping_used.txt")
    with open(condition_report_path, "w") as f:
        f.write("Raw condition -> plotted condition\n")
        pairs = (
            df[['condition_raw', 'condition']]
            .drop_duplicates()
            .sort_values(['condition_raw', 'condition'])
        )
        for _, row in pairs.iterrows():
            f.write(f"{row['condition_raw']} -> {row['condition']}\n")
    logger.info(f"Saved condition mapping report -> {condition_report_path}")

    if ANNOTATE_STATS:
        stats_rows = []
        for feat in features:
            if feat not in df.columns or df[feat].notna().sum() == 0:
                continue
            pairwise_df = run_pairwise_stats(
                df=df,
                feature=feat,
                order=order,
                condition_col="condition",
                test=STAT_TEST,
                min_n=MIN_N_PER_GROUP
            )
            if not pairwise_df.empty:
                stats_rows.append(pairwise_df)

        if stats_rows:
            stats_df = pd.concat(stats_rows, ignore_index=True)
            stats_csv = os.path.join(save_dir, "pairwise_stats_used_for_annotations.csv")
            stats_df.to_csv(stats_csv, index=False)
            logger.info(f"Saved pairwise stats -> {stats_csv}")

    for feat in features:
        plot_feature_by_condition(df, feat, save_dir, order=order)


if __name__ == '__main__':
    logger.info(f'Loading aggregated CSV: {INPUT_CSV}')
    df = load_aggregated(INPUT_CSV)

    if CONDITION_ORDER is None:
        order = sorted(df['condition'].dropna().unique().tolist())
    else:
        order = CONDITION_ORDER

    meta_cols = {
        'image_name',
        'cell_number',
        'nucleus_number',
        'condition',
        'condition_raw',
    }

    if USE_FEATURE_ALLOWLIST:
        features = [f for f in FEATURE_ALLOWLIST if f in df.columns]
    else:
        features = get_all_numeric_features(df, meta_cols=meta_cols)

    logger.info(f'Conditions: {order}')
    logger.info(f'Found {len(features)} numeric features to plot.')
    logger.info(f'Stats test: {STAT_TEST}')

    plot_all_features_by_condition(df, features, PLOT_DIR, order=order)

    logger.info(f'Done. Plots saved in: {PLOT_DIR}')



#additional plotting 

# =========================
# QUICK CIRCULARITY CLEAN + PLOT
# =========================

# =========================
# QUICK CIRCULARITY  & nucleoli area CLEAN + PLOT + STATS
# =========================

feat = "nucleoli_skew_median"

if feat in df.columns:
    df_circ = df.copy()

    # --- hard filter (always)
    df_circ = df_circ[(df_circ[feat] >= 0) & (df_circ[feat] <= 1)]

    # --- IQR filter
    q1 = df_circ[feat].quantile(0.25)
    q3 = df_circ[feat].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    df_circ = df_circ[(df_circ[feat] >= lower) & (df_circ[feat] <= upper)]

    print(f"{feat}: {len(df)} → {len(df_circ)} after filtering")

    # --- plot
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.boxplot(
    data=df_circ, x="condition", y=feat,
    order=order,
    color="lightgray",
    showfliers=False,   # hides outlier dots (since you already filtered)
    ax=ax,
    zorder=1
    )

    sns.stripplot(
        data=df_circ, x="condition", y=feat,
        order=order, color="black", alpha=0.45,
        size=5, jitter=0.25, ax=ax, zorder=2
    )

    # --- recompute stats on filtered data
    pairwise_df = run_pairwise_stats(
        df=df_circ,
        feature=feat,
        order=order,
        condition_col="condition",
        test=STAT_TEST,
        min_n=MIN_N_PER_GROUP
    )

    # --- draw stats
    add_pairwise_annotations(
        ax=ax,
        pairwise_df=pairwise_df,
        order=order,
        y_values=df_circ[feat].dropna().values
    )

    ax.set_title(f"{feat} (outliers removed)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    sns.despine(ax=ax)

    fig.tight_layout()

    out = os.path.join(PLOT_DIR, f"{feat}_filtered_with_stats.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    print(f"Saved filtered plot with stats -> {out}")

    # --- also save the stats table for this feature
    stats_out = os.path.join(PLOT_DIR, f"{feat}_filtered_stats.csv")
    pairwise_df.to_csv(stats_out, index=False)
    print(f"Saved stats -> {stats_out}")

else:
    print(f"{feat} not found in dataframe")

# just want to do ylim 
feat = "nucleoli_skew_median"

if feat in df.columns:
    df_plot = df.copy()  # no filtering

    print(f"{feat}: using full dataset n={len(df_plot)}")

    # --- plot
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.boxplot(
        data=df_plot, x="condition", y=feat,
        order=order,
        color="lightgray",
        showfliers=False,   # purely visual, data still intact
        ax=ax,
        zorder=1
    )

    sns.stripplot(
        data=df_plot, x="condition", y=feat,
        order=order, color="black", alpha=0.45,
        size=5, jitter=0.25, ax=ax, zorder=2
    )

    # --- stats on FULL data
    pairwise_df = run_pairwise_stats(
        df=df_plot,
        feature=feat,
        order=order,
        condition_col="condition",
        test=STAT_TEST,
        min_n=MIN_N_PER_GROUP
    )

    add_pairwise_annotations(
        ax=ax,
        pairwise_df=pairwise_df,
        order=order,
        y_values=df_plot[feat].dropna().values
    )

    # ✅ THIS IS THE ONLY THING YOU WANTED
    ax.set_ylim(0, 30)

    ax.set_title(f"{feat} (ylim capped)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    sns.despine(ax=ax)

    fig.tight_layout()

    out = os.path.join(PLOT_DIR, f"{feat}_ylim_capped.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    print(f"Saved plot -> {out}")

    # save stats
    stats_out = os.path.join(PLOT_DIR, f"{feat}_stats.csv")
    pairwise_df.to_csv(stats_out, index=False)
    print(f"Saved stats -> {stats_out}")

else:
    print(f"{feat} not found in dataframe")
import os
import numpy as np
import pandas as pd
from scipy import stats
import functools
import importlib.util
import sys
from loguru import logger

# special import, path to script
puncta_ana_path = 'punctalyze/src/4_puncta_detection.py'

# load the module dynamically due to annoying file name
spec = importlib.util.spec_from_file_location('puncta_detection', puncta_ana_path)
puncta_detection_utils = importlib.util.module_from_spec(spec)
sys.modules['puncta_detection_utils'] = puncta_detection_utils
spec.loader.exec_module(puncta_detection_utils)
aggregate_features_by_group = puncta_detection_utils.aggregate_features_by_group

logger.info('import ok')

# configuration
input_folder = 'results/summary_calculations/'
output_folder = 'results/summary_calculations/'


def calculate_cell_features(df):
    """
    Calculate summarized features per cell from object-level features.

    IMPORTANT: This function is now robust to whatever columns exist in your
    puncta_features.csv, so newly-added metrics (Hu moments, extent, etc.)
    will automatically be included in the per-cell summary + downstream CSVs.
    """

    group_cols = ['image_name', 'cell_number']

    # -------------------------
    # Helper: safe aggregations
    # -------------------------
    def _safe_cols(cols):
        return [c for c in cols if c in df.columns]

    def _mean(cols):
        return {c: 'mean' for c in _safe_cols(cols)}

    # -------------------------
    # Core aggregations you had
    # -------------------------
    agg_map = {}
    agg_map.update(_mean([
        'puncta_minor_axis_length',
        'puncta_major_axis_length',
        'puncta_aspect_ratio',
        'puncta_eccentricity',
        'puncta_cv',
        'puncta_skew',
        'coi2_partition_coeff',
        'coi1_partition_coeff',
        'cell_std',
        'cell_cv',
        'cell_skew',
        'cell_coi1_intensity_mean',
        'puncta_intensity_mean'
    ]))

    # area is special: mean + sum + count
    if 'puncta_area' in df.columns:
        agg_map['puncta_area'] = ['mean', 'sum', 'count']

    # cell_size usually constant per cell; keep mean
    if 'cell_size' in df.columns:
        agg_map['cell_size'] = 'mean'

    # -------------------------
    # NEW: include additional metrics if present
    # (these match what we added in the nucleoli/puncta enhancements)
    # -------------------------
    # geometry / shape
    agg_map.update(_mean([
        'puncta_orientation',
        'puncta_solidity',
        'puncta_convex_area',
        'puncta_extent',
        'puncta_bbox_area',
        'puncta_equiv_diameter',
        'puncta_compactness',
        'puncta_perimeter_crofton',
        'puncta_perimeter_ratio',
        'puncta_circularity',
        'puncta_area_fraction_of_cell',      # if you ever compute this upstream
    ]))

    # Hu moments (raw + log variants + summary norm)
    # These are dynamically detected so you don't have to remember names.
    hu_like_cols = [c for c in df.columns if c.startswith('puncta_moments_hu-')]
    hu_log_like_cols = [c for c in df.columns if c.startswith('puncta_moments_hu-') and c.endswith('_log')]
    if 'puncta_hu_log_norm' in df.columns:
        agg_map['puncta_hu_log_norm'] = 'mean'
    # include raw hu and log hu if present
    agg_map.update(_mean(hu_like_cols))
    agg_map.update(_mean(hu_log_like_cols))

    # intensity distribution / robust metrics
    agg_map.update(_mean([
        'puncta_intensity_sum',
        'puncta_p10',
        'puncta_p50',
        'puncta_p90',
        'puncta_iqr',
        'puncta_robust_range',
        'puncta_mass_coi1',  # if you add area*mean intensity upstream
    ]))

    # ---------------------------------------
    # Run aggregation + flatten column names
    # ---------------------------------------
    agg_df = df.groupby(group_cols).agg(agg_map)

    agg_df.columns = [
        '_'.join(col).strip() if isinstance(col, tuple) else str(col)
        for col in agg_df.columns.values
    ]
    agg_df = agg_df.reset_index()

    # ---------------------------------------
    # Derived per-cell metrics (only if able)
    # ---------------------------------------
    # puncta_area_proportion (% of cell area)
    if ('puncta_area_sum' in agg_df.columns) and ('cell_size_mean' in agg_df.columns):
        agg_df['puncta_area_proportion'] = (agg_df['puncta_area_sum'] / (agg_df['cell_size_mean'] + 1e-9)) * 100
    else:
        agg_df['puncta_area_proportion'] = np.nan

    # ---------------------------------------
    # Rename a few key columns for continuity
    # (keep everything else as-is so new cols remain)
    # ---------------------------------------
    rename_map = {
        'puncta_minor_axis_length_mean': 'puncta_mean_minor_axis',
        'puncta_major_axis_length_mean': 'puncta_mean_major_axis',
        'puncta_aspect_ratio_mean': 'puncta_mean_aspect_ratio',
        'puncta_area_mean': 'mean_puncta_area',
        'puncta_area_count': 'puncta_count',
        'puncta_eccentricity_mean': 'avg_eccentricity',
        'puncta_cv_mean': 'puncta_cv_mean',
        'puncta_skew_mean': 'puncta_skew_mean',
        'coi2_partition_coeff_mean': 'coi2_partition_coeff',
        'coi1_partition_coeff_mean': 'coi1_partition_coeff',
        'cell_std_mean': 'cell_std',
        'cell_cv_mean': 'cell_cv',
        'cell_skew_mean': 'cell_skew',
        'cell_coi1_intensity_mean_mean': 'cell_coi1_intensity_mean',
        'puncta_intensity_mean_mean': 'puncta_intensity_mean',
        'cell_size_mean': 'cell_size',
    }
    agg_df = agg_df.rename(columns={k: v for k, v in rename_map.items() if k in agg_df.columns})

    return agg_df


def save_dataframes(df, features, group_cols=['condition', 'tag', 'rep']):
    # Save raw summary per cell
    df.to_csv(f'{output_folder}percell_puncta_features.csv', index=False)

    # Average by biological replicate using the aggregate_features_by_group function
    rep_df = aggregate_features_by_group(df, group_cols, features)
    rep_df.to_csv(f'{output_folder}percell_puncta_features_reps.csv', index=False)

    # Normalize to cell_coi1_intensity_mean (only normalize numeric feature columns)
    df_norm = df.copy()
    denom = 'cell_coi1_intensity_mean'
    if denom in df_norm.columns:
        for col in features:
            if col == denom:
                continue
            if pd.api.types.is_numeric_dtype(df_norm[col]):
                df_norm[col] = df_norm[col] / (df_norm[denom] + 1e-9)

    df_norm.to_csv(f'{output_folder}percell_puncta_features_normalized.csv', index=False)

    # Average normalized data by biological replicate
    rep_norm_df = aggregate_features_by_group(df_norm, group_cols, features)
    rep_norm_df.to_csv(f'{output_folder}percell_puncta_features_normalized_reps.csv', index=False)


if __name__ == '__main__':
    # Load object-level feature information
    feature_information = pd.read_csv(f'{input_folder}puncta_features.csv')

    # Calculate summarized features per cell
    summary = calculate_cell_features(feature_information)

    # Add metadata columns
    summary['tag'] = ['EYFP' for _ in range(len(summary))]
    summary['condition'] = summary['image_name'].astype(str).str.split('-').str[0]
    summary['rep'] = summary['image_name'].astype(str).str.split('-').str[-2]

    # ----------------------------
    # IMPORTANT CHANGE:
    # Build the feature list automatically so it includes ALL newly added metrics.
    # Exclude ID/metadata columns and any coords columns.
    # ----------------------------
    meta_cols = {'image_name', 'cell_number', 'condition', 'tag', 'rep'}
    features = [
        c for c in summary.columns
        if (c not in meta_cols) and ('_coords' not in c)
    ]

    # Optional: keep your preferred order at the front if present
    preferred_front = [
        'cell_size',
        'mean_puncta_area',
        'puncta_area_proportion',
        'puncta_count',
        'puncta_mean_minor_axis',
        'puncta_mean_major_axis',
        'puncta_mean_aspect_ratio',
        'avg_eccentricity',
        'puncta_cv_mean',
        'puncta_skew_mean',
        'coi2_partition_coeff',
        'coi1_partition_coeff',
        'cell_std',
        'cell_cv',
        'cell_skew',
        'cell_coi1_intensity_mean',
        'puncta_intensity_mean',
    ]
    front = [c for c in preferred_front if c in features]
    rest = [c for c in features if c not in front]
    features = front + rest

    # # remove outliers based on z-score (disabled by default)
    # summary = summary[(np.abs(stats.zscore(summary[front])) < 3).all(axis=1)]

    # Save dataframes (raw, averaged, normalized, normalized averaged)
    save_dataframes(summary, features)

    logger.info('saved puncta feature averaged-per-cell dataframes')
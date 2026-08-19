"""
Detect and analyze features of nucleoli per nucleus
(Modified from your puncta pipeline)

Updated so that:
- nucleoli segmentation can use one channel
- nucleolar/nuclear intensity measurements can use another channel
- morphology always comes from the segmented nucleolar mask
"""

import os
import importlib.util
import sys
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib_scalebar.scalebar import ScaleBar
import skimage.io
from skimage import measure, segmentation, morphology
from skimage.filters import gaussian, threshold_otsu
from skimage.feature import peak_local_max
from scipy import stats
from scipy.stats import skewtest
from scipy import ndimage as ndi
from loguru import logger
import functools
import itertools
import math

# special import, path to script
napari_utils_path = 'punctalyze-SRT/src/3_napari.py'  # adjust as needed

# load the module dynamically due to annoying file name
spec = importlib.util.spec_from_file_location("napari", napari_utils_path)
napari_utils = importlib.util.module_from_spec(spec)
sys.modules["napari_utils"] = napari_utils
spec.loader.exec_module(napari_utils)
remove_saturated_cells = napari_utils.remove_saturated_cells

logger.info('import ok')

# plotting setup
plt.rcParams.update({'font.size': 14})
sns.set_palette('Paired')

# --- configuration ---
SAT_FRAC_CUTOFF = 0.01  # for consistency with remove_saturated_cells

# --- test mode ---
# When True, run only a small, deterministic subset and save everything in
# separate test folders so the full-run CSV and proofs are never overwritten.
TEST_MODE = True
TEST_IMAGE_LIMIT = 2

# Optional: provide exact image basenames (without .npy or _mask.npy) to test
# specific fields. Leave as None to use the first TEST_IMAGE_LIMIT matched files.
TEST_IMAGE_NAMES = None

# When True, compare nucleoli-segmentation parameter combinations on the test
# images and stop after saving the grid-search outputs. GRID_SEARCH_MODE requires
# TEST_MODE so an accidental parameter sweep cannot run over the full dataset.
GRID_SEARCH_MODE = True

# Parameters not listed here keep their single values from the normal
# configuration below. With these defaults: 3 x 3 x 3 = 27 combinations.
GRID_SEARCH_PARAMETERS = {
    'smooth_sigma': [1.0, 2.0, 3.0],
    'min_size': [20, 250],
    'max_size':[100,8000],
    'closing_radius': [0,2, 4],
}

# ----------------------------
# CHANNEL CONFIGURATION
# ----------------------------
# PRIMARY_MEASURE_CHANNEL:
#   used for nucleoli_intensity_mean, nucleoli_cv, nucleoli_skew,
#   nucleus_coi1_intensity_mean, nucleus_cv, nucleus_skew
#
# SECONDARY_MEASURE_CHANNEL:
#   optional comparison channel measured inside the SAME masks

PRIMARY_MEASURE_CHANNEL = 0
SECONDARY_MEASURE_CHANNEL = 1

PRIMARY_MEASURE_CHANNEL_NAME = 'fbl'
SECONDARY_MEASURE_CHANNEL_NAME = 'rpa'

SCALE_PX = (294.67 / 2720)  # size of one pixel in units specified by the next constant
SHOW_SURVIVORS_ONLY = True  # proofs show nucleoli masks after filtering

# --- quantification region ---
# nucleoli detection is typically done inside nuclei
QUANT_REGION = "nucleus"

# --- nucleoli detection parameters ---
NUC_SMOOTH_SIGMA = 2.0        # stronger smoothing to suppress texture
THR_METHOD = "otsu"           # "otsu" or "mad"
THR_K = 2.5                   # only used if THR_METHOD="mad"
MIN_NUCLEOLI_SIZE = 250
MAX_NUCLEOLI_SIZE = 8000
FILL_HOLES = True

# morphology for joining fragmented nucleolar regions
CLOSING_RADIUS = 2
OPENING_RADIUS = 0

# keep off for now
SPLIT_TOUCHING = False
PEAK_MIN_DIST = 12
WATERSHED_COMPACTNESS = 0.0

# Each entry creates an independent nucleolar mask. Both measurement channels
# are quantified inside every mask. Give each channel its own final settings.
SEGMENTATION_CONFIGS = {
    'fbl_mask': {
        'channel': 0,
        'channel_name': 'fbl',
        'smooth_sigma': 3.0,
        'thr_method': 'otsu',
        'thr_k': 2.5,
        'min_size': 250,
        'max_size': 8000,
        'fill_holes': True,
        'closing_radius': 4,
        'opening_radius': 0,
        'split_touching': False,
        'peak_min_dist': 12,
        'watershed_compactness': 0.0,
    },
    'rpa_mask': {
        'channel': 1,
        'channel_name': 'rpa',
        'smooth_sigma': 3.0,
        'thr_method': 'otsu',
        'thr_k': 2.5,
        'min_size': 250,
        'max_size': 8000,
        'fill_holes': True,
        'closing_radius': 4,
        'opening_radius': 0,
        'split_touching': False,
        'peak_min_dist': 12,
        'watershed_compactness': 0.0,
    },
}

SCALE_UNIT = 'um'
image_folder = '10_results/initial_cleanup/'
mask_folder = '10_results/napari_masking/'
output_folder = '10_results/summary_calculations/'
proofs_folder = '10_results/proofs/'

if TEST_MODE:
    active_output_folder = os.path.join(output_folder, 'test_mode')
    active_proofs_folder = os.path.join(proofs_folder, 'test_mode')
else:
    active_output_folder = output_folder
    active_proofs_folder = proofs_folder

for folder in [active_output_folder, active_proofs_folder]:
    os.makedirs(folder, exist_ok=True)


def feature_extractor(mask, properties=None):
    """
    Extract richer morphology + intensity-ready geometry from a labeled mask.
    NOTE: 'coords' is kept for proofing (you drop it later).
    """
    if properties is None:
        properties = [
            'label', 'area',
            'eccentricity',
            'major_axis_length', 'minor_axis_length',
            'orientation',
            'perimeter', 'perimeter_crofton',
            'solidity', 'convex_area',
            'bbox',
            'moments_hu',
            'coords'
        ]

    props = measure.regionprops_table(mask, properties=properties)
    df = pd.DataFrame(props)

    # regionprops_table expands bbox into bbox-0..bbox-3
    bbox_cols = [c for c in df.columns if c.startswith("bbox-")]
    if len(bbox_cols) == 4:
        minr, minc, maxr, maxc = (df["bbox-0"], df["bbox-1"], df["bbox-2"], df["bbox-3"])
        bbox_area = (maxr - minr) * (maxc - minc)
        df["bbox_area"] = bbox_area.astype(float)
        df["extent"] = df["area"] / (df["bbox_area"] + 1e-9)

    return df


def load_images(image_folder):
    images = {}
    for fn in os.listdir(image_folder):
        if fn.endswith('.npy'):
            name = fn.removesuffix('.npy')
            images[name] = np.load(f'{image_folder}/{fn}')
    return images


def load_masks(mask_folder):
    masks = {}
    for fn in os.listdir(mask_folder):
        if fn.endswith('_mask.npy'):
            name = fn.removesuffix('_mask.npy')
            masks[name] = np.load(f'{mask_folder}/{fn}', allow_pickle=True)
    return masks


def match_and_select_inputs(images, masks):
    """
    Keep only image/mask pairs with identical basenames.

    In TEST_MODE, select either TEST_IMAGE_NAMES or the first
    TEST_IMAGE_LIMIT matched basenames in sorted order. Full mode keeps every
    matched pair. Returning paired dictionaries prevents downstream KeyErrors
    when an image or mask exists without its partner.
    """
    image_names = set(images)
    mask_names = set(masks)
    matched_names = sorted(image_names & mask_names)

    missing_masks = sorted(image_names - mask_names)
    missing_images = sorted(mask_names - image_names)

    if missing_masks:
        logger.warning(f'{len(missing_masks)} image(s) have no matching mask and will be skipped.')
    if missing_images:
        logger.warning(f'{len(missing_images)} mask(s) have no matching image and will be skipped.')

    if not matched_names:
        raise FileNotFoundError(
            f'No matched image/mask pairs were found. Images must be named '
            f'<name>.npy in {image_folder}, and masks must be named '
            f'<name>_mask.npy in {mask_folder}.'
        )

    if TEST_MODE:
        if TEST_IMAGE_NAMES:
            requested = list(dict.fromkeys(TEST_IMAGE_NAMES))
            unavailable = [name for name in requested if name not in matched_names]
            if unavailable:
                raise ValueError(
                    'TEST_IMAGE_NAMES contains basename(s) without a matched image/mask pair: '
                    + ', '.join(unavailable)
                )
            selected_names = requested
        else:
            if TEST_IMAGE_LIMIT < 1:
                raise ValueError('TEST_IMAGE_LIMIT must be at least 1.')
            selected_names = matched_names[:TEST_IMAGE_LIMIT]

        logger.info(
            f'TEST MODE: processing {len(selected_names)} of {len(matched_names)} '
            f'matched image/mask pairs: {selected_names}'
        )
    else:
        selected_names = matched_names
        logger.info(f'FULL MODE: processing {len(selected_names)} matched image/mask pairs.')

    selected_images = {name: images[name] for name in selected_names}
    selected_masks = {name: masks[name] for name in selected_names}
    return selected_images, selected_masks


def build_quant_masks(masks, region="cell"):
    """
    Returns label masks defining the region in which detection happens.
    For "nucleus", returns labeled nuclei.
    """
    quant_masks = {}

    for name, m in masks.items():
        cell_mask, nuc_mask = m[0], m[1]

        if region == "cell":
            quant_masks[name] = cell_mask

        elif region == "nucleus":
            quant_masks[name] = morphology.label(nuc_mask > 0)

        else:
            raise ValueError(f"Unknown QUANT_REGION: {region}")

    return quant_masks


def generate_cytoplasm_masks(masks):
    logger.info('removing nuclei from cell masks...')
    cyto_masks = {}
    for name, img in masks.items():
        cell_mask, nuc_mask = img[0], img[1]
        cell_bin = (cell_mask > 0).astype(int)
        nuc_bin = (nuc_mask > 0).astype(int)

        single_cyto = []
        labels = np.unique(cell_mask)
        if labels.size > 1:
            for lbl in labels[labels != 0]:
                cyto = np.where(cell_mask == lbl, cell_bin, 0)
                cyto_minus_nuc = cyto & ~nuc_bin
                if np.any(cyto_minus_nuc):
                    single_cyto.append(np.where(cyto_minus_nuc, lbl, 0))
                else:
                    single_cyto.append(np.zeros_like(cell_mask, dtype=int))
        else:
            single_cyto.append(np.zeros_like(cell_mask, dtype=int))

        cyto_masks[name] = sum(single_cyto)
    logger.info('cytoplasm masks created.')
    return cyto_masks


def filter_saturated_images(images, quant_masks, masks):
    """
    Return a dict per image with explicit channel roles:
    - complete original image stack (for one or more segmentation channels)
    - primary measurement image
    - secondary measurement image
    - filtered nucleus labels
    """
    logger.info('filtering saturated cells...')
    filtered = {}
    for name, img in images.items():
        stack = np.stack([
            img[SECONDARY_MEASURE_CHANNEL],
            img[PRIMARY_MEASURE_CHANNEL],
            quant_masks[name]
        ])

        cells_or_nuclei_filtered = remove_saturated_cells(
            image_stack=stack,
            mask_stack=masks[name],
            COI=1  # PRIMARY_MEASURE_CHANNEL is stack index 1 here
        )

        filtered[name] = {
            "secondary": img[SECONDARY_MEASURE_CHANNEL],
            "primary": img[PRIMARY_MEASURE_CHANNEL],
            "image_stack": img,
            "mask": cells_or_nuclei_filtered
        }

    logger.info('saturated cells filtered.')
    return filtered


# ----------------------------
# NUCLEOLI DETECTION FUNCTIONS
# ----------------------------
def _mad(x):
    """Median absolute deviation (robust std proxy)."""
    x = np.asarray(x)
    med = np.median(x)
    return np.median(np.abs(x - med)) + 1e-9


def detect_nucleoli_labels_for_image(
    nuc_img,
    nucleus_labels,
    *,
    smooth_sigma=NUC_SMOOTH_SIGMA,
    thr_method=THR_METHOD,
    thr_k=THR_K,
    min_size=MIN_NUCLEOLI_SIZE,
    max_size=MAX_NUCLEOLI_SIZE,
    fill_holes=FILL_HOLES,
    closing_radius=CLOSING_RADIUS,
    opening_radius=OPENING_RADIUS,
    split_touching=SPLIT_TOUCHING,
    peak_min_dist=PEAK_MIN_DIST,
    watershed_compactness=WATERSHED_COMPACTNESS
):
    """
    Returns an image-level labeled nucleoli mask (unique IDs across nuclei).

    Strategy:
    - work per nucleus
    - segment on SMOOTHED RAW segmentation channel
    - use threshold + closing + hole fill to get nucleolar territory
    - optional watershed kept available but OFF by default
    """
    out = np.zeros_like(nuc_img, dtype=np.int32)
    next_id = 1

    smooth = gaussian(nuc_img, sigma=smooth_sigma, preserve_range=True)

    for lbl in np.unique(nucleus_labels):
        if lbl == 0:
            continue

        region = (nucleus_labels == lbl)
        vals = smooth[region]

        if vals.size < 20:
            continue

        if thr_method == "otsu":
            try:
                thr = threshold_otsu(vals)
            except ValueError:
                continue
        elif thr_method == "mad":
            med = np.median(vals)
            mad = _mad(vals)
            thr = med + thr_k * (1.4826 * mad)
        else:
            raise ValueError("THR_METHOD must be 'mad' or 'otsu'")

        binary = (smooth > thr) & region

        binary = morphology.remove_small_objects(binary, min_size=min_size)

        if closing_radius > 0:
            binary = morphology.binary_closing(binary, morphology.disk(closing_radius))

        if opening_radius > 0:
            binary = morphology.binary_opening(binary, morphology.disk(opening_radius))

        if fill_holes:
            binary = ndi.binary_fill_holes(binary)

        lab = measure.label(binary)

        if lab.max() == 0:
            continue

        keep_mask = np.zeros_like(binary, dtype=bool)
        for p in measure.regionprops(lab):
            if min_size <= p.area <= max_size:
                keep_mask[lab == p.label] = True

        if not np.any(keep_mask):
            continue

        lab = measure.label(keep_mask)

        if split_touching and lab.max() > 0:
            dist = ndi.distance_transform_edt(lab > 0)

            peaks = peak_local_max(
                dist,
                labels=(lab > 0),
                min_distance=int(peak_min_dist),
                exclude_border=False
            )

            if peaks.size > 0:
                markers = np.zeros_like(lab, dtype=np.int32)
                for i, (r, c) in enumerate(peaks, start=1):
                    markers[r, c] = i
                markers = ndi.label(markers > 0)[0]

                lab = segmentation.watershed(
                    -dist,
                    markers,
                    mask=(lab > 0),
                    compactness=watershed_compactness
                )

        for k in np.unique(lab):
            if k == 0:
                continue
            out[lab == k] = next_id
            next_id += 1

    return out


# ----------------------------
# FEATURE COLLECTION (NUCLEOLI)
# ----------------------------
def segmentation_kwargs(config):
    """Return only arguments accepted by detect_nucleoli_labels_for_image."""
    return {
        key: value for key, value in config.items()
        if key not in {'channel', 'channel_name'}
    }


def collect_nucleoli_features(image_dict):
    logger.info('collecting nucleus & nucleoli features...')
    results = []

    for name, img in image_dict.items():
        secondary_img = img["secondary"]
        primary_img = img["primary"]
        nucleus_labels = img["mask"]
        contours = measure.find_contours((nucleus_labels > 0).astype(int), 0.8)
        contour = [c for c in contours if len(c) >= 100]

        for segmentation_mask_name, config in SEGMENTATION_CONFIGS.items():
            segmentation_channel = int(config['channel'])
            if segmentation_channel >= img['image_stack'].shape[0]:
                raise IndexError(
                    f'{name}: segmentation channel {segmentation_channel} requested for '
                    f'{segmentation_mask_name}, but image has only '
                    f'{img["image_stack"].shape[0]} channel(s).'
                )

            segmentation_img = img['image_stack'][segmentation_channel]
            nucleoli_labels = detect_nucleoli_labels_for_image(
                nuc_img=segmentation_img,
                nucleus_labels=nucleus_labels,
                **segmentation_kwargs(config)
            )

            for lbl in np.unique(nucleus_labels):
                if lbl == 0:
                    continue

                nuc_mask = (nucleus_labels == lbl)
                if nuc_mask.sum() == 0:
                    continue

                nuc_nucleoli = measure.label((nucleoli_labels > 0) & nuc_mask)
                df_n = feature_extractor(nuc_nucleoli).add_prefix('nucleoli_')
                if df_n.empty:
                    continue

                stats_rows = []
                for _, row in df_n.iterrows():
                    obj_lbl = int(row['nucleoli_label'])
                    o_mask = (nuc_nucleoli == obj_lbl)
                    v_primary = primary_img[o_mask]
                    v_secondary = secondary_img[o_mask]

                    mean1 = float(np.mean(v_primary)) if v_primary.size else np.nan
                    mean2 = float(np.mean(v_secondary)) if v_secondary.size else np.nan
                    stats_rows.append({
                        'nucleoli_cv': (
                            float(np.std(v_primary) / (mean1 + 1e-9))
                            if v_primary.size else np.nan
                        ),
                        'nucleoli_skew': (
                            skewtest(v_primary).statistic if v_primary.size >= 8 else np.nan
                        ),
                        'nucleoli_intensity_mean': mean1,
                        'nucleoli_intensity_mean_in_coi2': mean2,
                        f'{PRIMARY_MEASURE_CHANNEL_NAME}_intensity_mean': mean1,
                        f'{SECONDARY_MEASURE_CHANNEL_NAME}_intensity_mean': mean2,
                    })

                df = pd.concat(
                    [df_n.reset_index(drop=True), pd.DataFrame(stats_rows)], axis=1
                )

                v1_nuc = primary_img[nuc_mask]
                v2_nuc = secondary_img[nuc_mask]
                mean1_nuc = float(np.mean(v1_nuc)) if v1_nuc.size else np.nan
                mean2_nuc = float(np.mean(v2_nuc)) if v2_nuc.size else np.nan
                std1_nuc = float(np.std(v1_nuc)) if v1_nuc.size else np.nan

                df['image_name'] = name
                df['segmentation_mask_name'] = segmentation_mask_name
                df['nucleus_number'] = lbl
                df['nucleus_size'] = int(nuc_mask.sum())
                df['nucleus_std'] = std1_nuc
                df['nucleus_cv'] = (
                    float(std1_nuc / (mean1_nuc + 1e-9))
                    if np.isfinite(mean1_nuc) else np.nan
                )
                df['nucleus_skew'] = (
                    skewtest(v1_nuc).statistic if v1_nuc.size >= 8 else np.nan
                )
                df['nucleus_coi1_intensity_mean'] = mean1_nuc
                df['nucleus_coi2_intensity_mean'] = mean2_nuc
                df[f'nucleus_{PRIMARY_MEASURE_CHANNEL_NAME}_intensity_mean'] = mean1_nuc
                df[f'nucleus_{SECONDARY_MEASURE_CHANNEL_NAME}_intensity_mean'] = mean2_nuc
                df['nucleus_coords'] = [contour] * len(df)

                df['segmentation_channel_idx'] = segmentation_channel
                df['segmentation_channel_name'] = config['channel_name']
                df['primary_measure_channel_idx'] = PRIMARY_MEASURE_CHANNEL
                df['secondary_measure_channel_idx'] = SECONDARY_MEASURE_CHANNEL
                df['primary_measure_channel_name'] = PRIMARY_MEASURE_CHANNEL_NAME
                df['secondary_measure_channel_name'] = SECONDARY_MEASURE_CHANNEL_NAME

                results.append(df)

    logger.info('feature extraction done.')
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def extra_nucleoli_features(df):
    """
    Add interpretable shape + heterogeneity metrics.
    """
    df = df.copy()

    df['nucleoli_aspect_ratio'] = df['nucleoli_minor_axis_length'] / (df['nucleoli_major_axis_length'] + 1e-9)
    df['nucleoli_circularity'] = (4 * np.pi * df['nucleoli_area']) / (df['nucleoli_perimeter']**2 + 1e-9)
    df['nucleoli_compactness'] = (df['nucleoli_perimeter']**2) / (4 * np.pi * df['nucleoli_area'] + 1e-9)
    df['nucleoli_equiv_diameter'] = 2.0 * np.sqrt(df['nucleoli_area'] / np.pi)

    if 'nucleoli_perimeter_crofton' in df.columns:
        df['nucleoli_perimeter_ratio'] = df['nucleoli_perimeter'] / (df['nucleoli_perimeter_crofton'] + 1e-9)
    else:
        df['nucleoli_perimeter_ratio'] = np.nan

    hu_cols = [c for c in df.columns if c.startswith("nucleoli_moments_hu-")]
    if len(hu_cols) > 0:
        for c in hu_cols:
            x = df[c].astype(float)
            df[c + "_log"] = -np.sign(x) * np.log10(np.abs(x) + 1e-30)

        log_cols = [c + "_log" for c in hu_cols]
        df["nucleoli_hu_log_norm"] = np.sqrt(np.sum(df[log_cols].to_numpy()**2, axis=1))

    df['coi2_partition_coeff'] = df['nucleoli_intensity_mean_in_coi2'] / (df['nucleus_coi2_intensity_mean'] + 1e-9)
    df['coi1_partition_coeff'] = df['nucleoli_intensity_mean'] / (df['nucleus_coi1_intensity_mean'] + 1e-9)

    df['nucleoli_area_fraction_of_nucleus'] = df['nucleoli_area'] / (df['nucleus_size'] + 1e-9)
    df['nucleoli_enrichment_coi1'] = df['nucleoli_intensity_mean'] / (df['nucleus_coi1_intensity_mean'] + 1e-9)
    df['nucleoli_mass_coi1'] = df['nucleoli_area'] * df['nucleoli_intensity_mean']

    return df


def aggregate_features_by_group(df, group_cols, agg_cols, agg_func='mean'):
    grouped_dfs = []
    for col in agg_cols:
        agg_df = df.groupby(group_cols)[col].agg(agg_func).reset_index()
        grouped_dfs.append(agg_df)

    merged_df = functools.reduce(
        lambda left, right: left.merge(right, on=group_cols),
        grouped_dfs
    )
    return merged_df.reset_index(drop=True)


def debug_nucleoli_steps(
    nuc_img,
    nucleus_labels,
    smooth_sigma=NUC_SMOOTH_SIGMA,
    thr_method=THR_METHOD,
    thr_k=THR_K,
    closing_radius=CLOSING_RADIUS,
    opening_radius=OPENING_RADIUS,
    min_size=MIN_NUCLEOLI_SIZE
):
    """
    Returns debug images:
    - smooth
    - thresholded binary (before/after cleanup)
    built across all nuclei
    """
    smooth = gaussian(nuc_img, sigma=smooth_sigma, preserve_range=True)

    binary_raw = np.zeros_like(nuc_img, dtype=bool)
    binary_clean = np.zeros_like(nuc_img, dtype=bool)

    for lbl in np.unique(nucleus_labels):
        if lbl == 0:
            continue

        region = (nucleus_labels == lbl)
        vals = smooth[region]
        if vals.size < 20:
            continue

        if thr_method == "otsu":
            try:
                thr = threshold_otsu(vals)
            except ValueError:
                continue
        elif thr_method == "mad":
            med = np.median(vals)
            mad = _mad(vals)
            thr = med + thr_k * (1.4826 * mad)
        else:
            raise ValueError("THR_METHOD must be 'mad' or 'otsu'")

        b = (smooth > thr) & region
        binary_raw |= b

        b = morphology.remove_small_objects(b, min_size=min_size)

        if closing_radius > 0:
            b = morphology.binary_closing(b, morphology.disk(closing_radius))

        if opening_radius > 0:
            b = morphology.binary_opening(b, morphology.disk(opening_radius))

        b = ndi.binary_fill_holes(b)
        binary_clean |= b

    return smooth, binary_raw, binary_clean


def _run_nucleoli_grid_search_single_legacy(image_dict):
    """
    Compare segmentation settings on the test subset.

    Outputs:
    - grid_search_summary.csv: one summary row per image/parameter combination
    - grid_search_combination_summary.csv: aggregate comparison of combinations
    - grid_search_objects.csv: one row per segmented nucleolus
    - <image>_grid_search.png: labeled-mask overlay panels for visual selection
    """
    if not TEST_MODE:
        raise ValueError('GRID_SEARCH_MODE requires TEST_MODE = True.')

    allowed_parameters = {
        'smooth_sigma', 'thr_method', 'thr_k', 'min_size', 'max_size',
        'fill_holes', 'closing_radius', 'opening_radius', 'split_touching',
        'peak_min_dist', 'watershed_compactness'
    }
    unknown = set(GRID_SEARCH_PARAMETERS) - allowed_parameters
    if unknown:
        raise ValueError(
            'Unknown GRID_SEARCH_PARAMETERS key(s): ' + ', '.join(sorted(unknown))
        )
    if not GRID_SEARCH_PARAMETERS:
        raise ValueError('GRID_SEARCH_PARAMETERS cannot be empty.')

    keys = list(GRID_SEARCH_PARAMETERS)
    value_lists = []
    for key in keys:
        values = GRID_SEARCH_PARAMETERS[key]
        if not isinstance(values, (list, tuple)) or len(values) == 0:
            raise ValueError(f'GRID_SEARCH_PARAMETERS[\"{key}\"] must be a non-empty list.')
        value_lists.append(values)

    combinations = [dict(zip(keys, values)) for values in itertools.product(*value_lists)]
    logger.info(
        f'GRID SEARCH: testing {len(combinations)} parameter combinations on '
        f'{len(image_dict)} image(s).'
    )

    summary_rows = []
    object_rows = []

    for name, img in image_dict.items():
        segmentation_img = img['segmentation']
        nucleus_labels = img['mask']
        nucleus_ids = np.unique(nucleus_labels)
        nucleus_ids = nucleus_ids[nucleus_ids != 0]

        n_combos = len(combinations)
        ncols = min(4, n_combos)
        nrows = math.ceil(n_combos / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows), squeeze=False)
        axes = axes.ravel()

        for combo_number, params in enumerate(combinations, start=1):
            labels = detect_nucleoli_labels_for_image(
                nuc_img=segmentation_img,
                nucleus_labels=nucleus_labels,
                **params
            )

            props = measure.regionprops(labels)
            areas = np.asarray([p.area for p in props], dtype=float)
            detected_nuclei = np.unique(nucleus_labels[labels > 0])
            detected_nuclei = detected_nuclei[detected_nuclei != 0]

            row = {
                'image_name': name,
                'combination_id': combo_number,
                **params,
                'n_nuclei': int(len(nucleus_ids)),
                'n_nuclei_with_nucleoli': int(len(detected_nuclei)),
                'fraction_nuclei_with_nucleoli': (
                    float(len(detected_nuclei) / len(nucleus_ids)) if len(nucleus_ids) else np.nan
                ),
                'n_nucleoli': int(len(props)),
                'mean_nucleoli_per_detected_nucleus': (
                    float(len(props) / len(detected_nuclei)) if len(detected_nuclei) else 0.0
                ),
                'mean_nucleoli_area_px': float(np.mean(areas)) if areas.size else np.nan,
                'median_nucleoli_area_px': float(np.median(areas)) if areas.size else np.nan,
                'min_nucleoli_area_px': float(np.min(areas)) if areas.size else np.nan,
                'max_nucleoli_area_px': float(np.max(areas)) if areas.size else np.nan,
            }
            summary_rows.append(row)

            for prop in props:
                r, c = np.round(prop.centroid).astype(int)
                parent_nucleus = int(nucleus_labels[r, c])
                object_rows.append({
                    'image_name': name,
                    'combination_id': combo_number,
                    **params,
                    'nucleolus_label': int(prop.label),
                    'parent_nucleus_label': parent_nucleus,
                    'area_px': float(prop.area),
                    'centroid_row': float(prop.centroid[0]),
                    'centroid_col': float(prop.centroid[1]),
                })

            ax = axes[combo_number - 1]
            ax.imshow(segmentation_img, cmap='gray')
            ax.imshow(np.ma.masked_where(labels == 0, labels), cmap='nipy_spectral', alpha=0.55)
            for contour in measure.find_contours((nucleus_labels > 0).astype(float), 0.5):
                ax.plot(contour[:, 1], contour[:, 0], color='white', lw=0.35)
            param_text = '\n'.join(f'{key}={params[key]}' for key in keys)
            ax.set_title(f'ID {combo_number} | n={len(props)}\n{param_text}', fontsize=9)
            ax.axis('off')

        for ax in axes[n_combos:]:
            ax.axis('off')

        fig.suptitle(f'{name}: nucleoli grid search', fontsize=16)
        fig.tight_layout()
        grid_path = os.path.join(active_proofs_folder, f'{name}_grid_search.png')
        fig.savefig(grid_path, dpi=200, bbox_inches='tight')
        plt.close(fig)

    summary_df = pd.DataFrame(summary_rows)
    objects_df = pd.DataFrame(object_rows)
    summary_path = os.path.join(active_output_folder, 'grid_search_summary.csv')
    combination_summary_path = os.path.join(
        active_output_folder, 'grid_search_combination_summary.csv'
    )
    objects_path = os.path.join(active_output_folder, 'grid_search_objects.csv')
    summary_df.to_csv(summary_path, index=False)

    # Aggregate across test images. This supports comparison without declaring
    # that simply detecting the largest number of objects is "best."
    combination_group_cols = ['combination_id', *keys]
    combination_summary = (
        summary_df.groupby(combination_group_cols, dropna=False)
        .agg(
            n_test_images=('image_name', 'nunique'),
            total_nuclei=('n_nuclei', 'sum'),
            total_nucleoli=('n_nucleoli', 'sum'),
            mean_fraction_nuclei_with_nucleoli=('fraction_nuclei_with_nucleoli', 'mean'),
            sd_fraction_nuclei_with_nucleoli=('fraction_nuclei_with_nucleoli', 'std'),
            mean_nucleoli_per_detected_nucleus=('mean_nucleoli_per_detected_nucleus', 'mean'),
            mean_nucleoli_area_px=('mean_nucleoli_area_px', 'mean'),
            median_nucleoli_area_px=('median_nucleoli_area_px', 'median'),
        )
        .reset_index()
        .sort_values('combination_id')
    )
    combination_summary.to_csv(combination_summary_path, index=False)
    objects_df.to_csv(objects_path, index=False)

    logger.info(f'grid-search summary saved to {summary_path}')
    logger.info(f'grid-search combination comparison saved to {combination_summary_path}')
    logger.info(f'grid-search object table saved to {objects_path}')
    logger.info(f'grid-search proof panels saved to {active_proofs_folder}')


def run_nucleoli_grid_search(image_dict):
    """Run the same parameter grid independently for every segmentation mask."""
    if not TEST_MODE:
        raise ValueError('GRID_SEARCH_MODE requires TEST_MODE = True.')

    keys = list(GRID_SEARCH_PARAMETERS)
    combinations = [
        dict(zip(keys, values))
        for values in itertools.product(*(GRID_SEARCH_PARAMETERS[k] for k in keys))
    ]
    if not combinations:
        raise ValueError('GRID_SEARCH_PARAMETERS produced no combinations.')

    summary_rows = []
    object_rows = []

    for name, img in image_dict.items():
        nucleus_labels = img['mask']
        nucleus_ids = np.unique(nucleus_labels)
        nucleus_ids = nucleus_ids[nucleus_ids != 0]

        for segmentation_mask_name, config in SEGMENTATION_CONFIGS.items():
            channel = int(config['channel'])
            segmentation_img = img['image_stack'][channel]
            base_params = segmentation_kwargs(config)

            ncols = min(4, len(combinations))
            nrows = math.ceil(len(combinations) / ncols)
            fig, axes = plt.subplots(
                nrows, ncols, figsize=(5 * ncols, 5 * nrows), squeeze=False
            )
            axes = axes.ravel()

            for combination_id, searched_params in enumerate(combinations, start=1):
                params = {**base_params, **searched_params}
                labels = detect_nucleoli_labels_for_image(
                    nuc_img=segmentation_img,
                    nucleus_labels=nucleus_labels,
                    **params
                )
                props = measure.regionprops(labels)
                areas = np.asarray([p.area for p in props], dtype=float)
                detected_nuclei = np.unique(nucleus_labels[labels > 0])
                detected_nuclei = detected_nuclei[detected_nuclei != 0]

                summary_rows.append({
                    'image_name': name,
                    'segmentation_mask_name': segmentation_mask_name,
                    'segmentation_channel_idx': channel,
                    'segmentation_channel_name': config['channel_name'],
                    'combination_id': combination_id,
                    **searched_params,
                    'n_nuclei': int(len(nucleus_ids)),
                    'n_nuclei_with_nucleoli': int(len(detected_nuclei)),
                    'fraction_nuclei_with_nucleoli': (
                        float(len(detected_nuclei) / len(nucleus_ids))
                        if len(nucleus_ids) else np.nan
                    ),
                    'n_nucleoli': int(len(props)),
                    'mean_nucleoli_per_detected_nucleus': (
                        float(len(props) / len(detected_nuclei))
                        if len(detected_nuclei) else 0.0
                    ),
                    'mean_nucleoli_area_px': float(np.mean(areas)) if areas.size else np.nan,
                    'median_nucleoli_area_px': float(np.median(areas)) if areas.size else np.nan,
                })

                for prop in props:
                    r, c = np.round(prop.centroid).astype(int)
                    object_rows.append({
                        'image_name': name,
                        'segmentation_mask_name': segmentation_mask_name,
                        'segmentation_channel_idx': channel,
                        'segmentation_channel_name': config['channel_name'],
                        'combination_id': combination_id,
                        **searched_params,
                        'nucleolus_label': int(prop.label),
                        'parent_nucleus_label': int(nucleus_labels[r, c]),
                        'area_px': float(prop.area),
                        'centroid_row': float(prop.centroid[0]),
                        'centroid_col': float(prop.centroid[1]),
                    })

                ax = axes[combination_id - 1]
                ax.imshow(segmentation_img, cmap='gray')
                ax.imshow(
                    np.ma.masked_where(labels == 0, labels),
                    cmap='nipy_spectral', alpha=0.55
                )
                param_text = '\n'.join(
                    f'{key}={searched_params[key]}' for key in keys
                )
                ax.set_title(
                    f'ID {combination_id} | n={len(props)}\n{param_text}', fontsize=9
                )
                ax.axis('off')

            for ax in axes[len(combinations):]:
                ax.axis('off')
            fig.suptitle(
                f'{name}: {segmentation_mask_name} '
                f'(channel {channel}, {config["channel_name"]})'
            )
            fig.tight_layout()
            fig.savefig(
                os.path.join(
                    active_proofs_folder,
                    f'{name}_{segmentation_mask_name}_grid_search.png'
                ),
                dpi=200, bbox_inches='tight'
            )
            plt.close(fig)

    summary_df = pd.DataFrame(summary_rows)
    objects_df = pd.DataFrame(object_rows)
    summary_df.to_csv(
        os.path.join(active_output_folder, 'grid_search_summary.csv'), index=False
    )
    objects_df.to_csv(
        os.path.join(active_output_folder, 'grid_search_objects.csv'), index=False
    )

    group_cols = [
        'segmentation_mask_name', 'segmentation_channel_idx',
        'segmentation_channel_name', 'combination_id', *keys
    ]
    combination_summary = (
        summary_df.groupby(group_cols, dropna=False)
        .agg(
            n_test_images=('image_name', 'nunique'),
            total_nuclei=('n_nuclei', 'sum'),
            total_nucleoli=('n_nucleoli', 'sum'),
            mean_fraction_nuclei_with_nucleoli=(
                'fraction_nuclei_with_nucleoli', 'mean'
            ),
            mean_nucleoli_per_detected_nucleus=(
                'mean_nucleoli_per_detected_nucleus', 'mean'
            ),
            mean_nucleoli_area_px=('mean_nucleoli_area_px', 'mean'),
            median_nucleoli_area_px=('median_nucleoli_area_px', 'median'),
        )
        .reset_index()
    )
    combination_summary.to_csv(
        os.path.join(
            active_output_folder, 'grid_search_combination_summary.csv'
        ),
        index=False
    )
    logger.info('two-mask grid search complete.')


# --- Proof Plotting ---
def _generate_proofs_single_legacy(df, image_dict):
    """
    5-panel proof:
      (1) Other/secondary channel raw
      (2) Primary measurement channel raw
      (3) Smoothed segmentation image
      (4) Binary threshold mask
      (5) Final survivors overlaid on primary image
    """
    logger.info('Generating proof plots...')
    for name, img in image_dict.items():
        secondary_img = img["secondary"]
        primary_img = img["primary"]
        segmentation_img = img["segmentation"]
        mask = img["mask"]

        region_img = primary_img * (mask > 0)

        contours = measure.find_contours((mask > 0).astype(int), 0.8)
        contours = [c for c in contours if len(c) >= 100]

        smooth_dbg, binary_raw_dbg, binary_clean_dbg = debug_nucleoli_steps(
            nuc_img=segmentation_img,
            nucleus_labels=mask
        )

        survivors = detect_nucleoli_labels_for_image(
            nuc_img=segmentation_img,
            nucleus_labels=mask
        )

        fig, axes = plt.subplots(1, 5, figsize=(24, 6))
        ax0, ax1, ax2, ax3, ax4 = axes

        ax0.imshow(secondary_img, cmap='gray_r')
        ax0.set_title(f'{SECONDARY_MEASURE_CHANNEL_NAME} (secondary)')
        ax0.axis('off')

        ax1.imshow(primary_img, cmap='gray_r')
        ax1.set_title(f'{PRIMARY_MEASURE_CHANNEL_NAME} raw')
        ax1.axis('off')

        ax2.imshow(smooth_dbg, cmap='gray_r')
        ax2.set_title(f'{SEGMENTATION_CHANNEL_NAME} smoothed')
        ax2.axis('off')

        ax3.imshow(binary_clean_dbg, cmap='gray')
        for line in contours:
            ax3.plot(line[:, 1], line[:, 0], c='red', lw=0.5)
        ax3.set_title('binary cleaned')
        ax3.axis('off')

        ax4.imshow(region_img, cmap='gray_r')
        for line in contours:
            ax4.plot(line[:, 1], line[:, 0], c='k', lw=0.6)

        for c in measure.find_contours((survivors > 0).astype(float), 0.5):
            ax4.plot(c[:, 1], c[:, 0], color='red', lw=1.0)

        ax4.set_title('final survivors')
        ax4.axis('off')

        scalebar = ScaleBar(
            SCALE_PX, SCALE_UNIT, location='lower right',
            pad=0.3, sep=2, box_alpha=0, color='gray',
            length_fraction=0.3
        )
        ax1.add_artist(scalebar)

        n_survive = np.unique(survivors).size - 1
        fig.suptitle(f'{name} | survivors: {n_survive}', y=0.98)
        fig.tight_layout()
        proof_path = os.path.join(active_proofs_folder, f'{name}_proof.png')
        fig.savefig(proof_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    logger.info('proofs saved.')


def generate_proofs(df, image_dict):
    """Save one segmentation proof per image and segmentation-mask definition."""
    logger.info('Generating two-mask proof plots...')

    for name, img in image_dict.items():
        secondary_img = img['secondary']
        primary_img = img['primary']
        nucleus_labels = img['mask']

        for segmentation_mask_name, config in SEGMENTATION_CONFIGS.items():
            channel = int(config['channel'])
            segmentation_img = img['image_stack'][channel]
            params = segmentation_kwargs(config)

            smooth_dbg, _, binary_clean_dbg = debug_nucleoli_steps(
                nuc_img=segmentation_img,
                nucleus_labels=nucleus_labels,
                smooth_sigma=params['smooth_sigma'],
                thr_method=params['thr_method'],
                thr_k=params['thr_k'],
                closing_radius=params['closing_radius'],
                opening_radius=params['opening_radius'],
                min_size=params['min_size']
            )
            survivors = detect_nucleoli_labels_for_image(
                nuc_img=segmentation_img,
                nucleus_labels=nucleus_labels,
                **params
            )

            fig, axes = plt.subplots(1, 5, figsize=(24, 6))
            ax0, ax1, ax2, ax3, ax4 = axes

            ax0.imshow(primary_img, cmap='gray_r')
            ax0.set_title(f'{PRIMARY_MEASURE_CHANNEL_NAME} raw')
            ax1.imshow(secondary_img, cmap='gray_r')
            ax1.set_title(f'{SECONDARY_MEASURE_CHANNEL_NAME} raw')
            ax2.imshow(smooth_dbg, cmap='gray_r')
            ax2.set_title(f'{config["channel_name"]} segmentation image')
            ax3.imshow(binary_clean_dbg, cmap='gray')
            ax3.set_title('binary cleaned')
            ax4.imshow(segmentation_img * (nucleus_labels > 0), cmap='gray_r')
            for contour in measure.find_contours((survivors > 0).astype(float), 0.5):
                ax4.plot(contour[:, 1], contour[:, 0], color='red', lw=1.0)
            ax4.set_title(f'final {segmentation_mask_name}')

            for ax in axes:
                ax.axis('off')

            ax0.add_artist(ScaleBar(
                SCALE_PX, SCALE_UNIT, location='lower right',
                pad=0.3, sep=2, box_alpha=0, color='gray',
                length_fraction=0.3
            ))
            n_survive = int(np.unique(survivors).size - 1)
            fig.suptitle(
                f'{name} | {segmentation_mask_name} | survivors: {n_survive}',
                y=0.98
            )
            fig.tight_layout()
            fig.savefig(
                os.path.join(
                    active_proofs_folder,
                    f'{name}_{segmentation_mask_name}_proof.png'
                ),
                dpi=300, bbox_inches='tight'
            )
            plt.close(fig)

    logger.info('two-mask proofs saved.')


def main():
    logger.info('loading images and masks...')
    images = load_images(image_folder)
    masks = load_masks(mask_folder)
    images, masks = match_and_select_inputs(images, masks)

    quant_masks = build_quant_masks(masks, QUANT_REGION)
    filtered = filter_saturated_images(images, quant_masks, masks)

    if GRID_SEARCH_MODE:
        run_nucleoli_grid_search(filtered)
        logger.info('grid search complete.')
        return

    features = collect_nucleoli_features(filtered)
    if features.empty:
        logger.warning("No nucleoli detected after filtering; nothing to save/plot.")
        return

    features = extra_nucleoli_features(features)

    generate_proofs(features, filtered)
    logger.info('proofs complete.')

    logger.info('starting data wrangling and saving...')

    cols_to_drop = [col for col in features.columns if '_coords' in col]
    features = features.drop(columns=cols_to_drop)
    output_csv = os.path.join(active_output_folder, 'nucleoli_features.csv')
    features.to_csv(output_csv, index=False)
    logger.info(f'saved nucleoli features to {output_csv}')

    logger.info('data wrangling and saving complete.')
    logger.info('pipeline complete.')


if __name__ == '__main__':
    main()
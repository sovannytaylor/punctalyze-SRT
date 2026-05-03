"""
Analyze cell-mask morphology and image-level PI intensity.

Outputs one row per cell mask, with morphology features for each labeled cell.
The PI intensity is calculated once per image/FOV from channel 0 and copied onto
all rows from that image so it is easy to group/plot later.
"""

import os
import sys
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib_scalebar.scalebar import ScaleBar
from skimage import measure, morphology
from loguru import logger

logger.info('import ok')

# plotting setup
plt.rcParams.update({'font.size': 14})
sns.set_palette('Paired')


# --- configuration ---
PI_CHANNEL = 0  # channel 0 = PI channel
SCALE_PX = 0.693 # size of one pixel in units
SCALE_UNIT = 'um'

# --- NEW: minimum size filter ---
MIN_CELL_AREA_UM2 = 10
MIN_CELL_AREA_PX = MIN_CELL_AREA_UM2 / (SCALE_PX ** 2)

# --- mask choice ---
MASK_REGION = "cell"

# --- folders ---
image_folder = '26037_results/initial_cleanup/'
mask_folder = '26037_results/napari_masking/'
output_folder = '26037_results/summary_calculations/'
proofs_folder = '26037_results/proofs/'

for folder in [output_folder, proofs_folder]:
    if not os.path.exists(folder):
        os.mkdir(folder)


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


def build_quant_masks(masks, region="cell"):
    """
    Returns labeled 2D masks defining the objects whose morphology will be measured.

    For this Naegleria pipeline, the Napari QC script saves ONE cell mask per
    image as a 2D label image, not [cell_mask, nuc_mask].
    """
    if region != "cell":
        raise ValueError("This dataset only has cell masks. Set MASK_REGION = 'cell'.")

    quant_masks = {}

    for name, m in masks.items():
        m = np.squeeze(m)

        # If any extra scene/channel/z-like axes remain, take the first layer
        # until the mask is 2D.
        while m.ndim > 2:
            m = m[0]

        if m.ndim != 2:
            raise ValueError(f"Mask for {name} is not 2D after squeezing: {m.shape}")

        # Keep existing labels if present; otherwise label a binary mask.
        quant_masks[name] = m.astype(int) if np.max(m) > 1 else morphology.label(m > 0)

    return quant_masks


def filter_small_masks(mask, min_area_px):
    """
    Removes labeled objects smaller than min_area_px.
    Relabels remaining objects sequentially.
    """
    filtered = np.zeros_like(mask, dtype=int)

    new_label = 1
    for region in measure.regionprops(mask):
        if region.area >= min_area_px:
            filtered[mask == region.label] = new_label
            new_label += 1

    return filtered

def get_channel(image, channel):
    """
    Return a 2D channel image from arrays saved by the cleanup script.

    Expected normal shape is (C, Y, X). If extra scene/time/z axes remain,
    this function safely takes the first layer until only channel + YX remain.
    """
    image = np.squeeze(image)

    if image.ndim == 2:
        if channel != 0:
            raise ValueError("Image is 2D, so only channel 0 is available.")
        return image

    # Normal case: C, Y, X
    if image.ndim == 3:
        if channel >= image.shape[0]:
            raise ValueError(f"Requested channel {channel}, but image shape is {image.shape}")
        return image[channel]

    # Extra dimensions from scenes/time/z/etc.
    # Keep taking first layer until we get to C, Y, X.
    while image.ndim > 3:
        image = image[0]

    if image.ndim == 3:
        if channel >= image.shape[0]:
            raise ValueError(f"Requested channel {channel}, but image shape is {image.shape}")
        return image[channel]

    raise ValueError(f"Unsupported image shape after squeeze: {image.shape}")

def box_counting_fractal_dimension(binary_mask):
    """
    Estimate fractal dimension of a 2D binary object using box counting.
    Returns NaN if the object is too small for a stable estimate.
    """
    binary_mask = binary_mask.astype(bool)

    if binary_mask.sum() < 4:
        return np.nan

    # crop to object bounding box to avoid measuring empty image space
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    cropped = binary_mask[np.ix_(rows, cols)]

    min_dim = min(cropped.shape)
    if min_dim < 4:
        return np.nan

    # powers of 2: 2, 4, 8, ... up to the object size
    sizes = 2 ** np.arange(1, int(np.floor(np.log2(min_dim))) + 1)
    counts = []

    for size in sizes:
        n_rows = int(np.ceil(cropped.shape[0] / size))
        n_cols = int(np.ceil(cropped.shape[1] / size))

        padded = np.pad(
            cropped,
            ((0, n_rows * size - cropped.shape[0]),
             (0, n_cols * size - cropped.shape[1])),
            mode='constant',
            constant_values=False
        )

        blocks = padded.reshape(n_rows, size, n_cols, size)
        block_has_object = blocks.any(axis=(1, 3))
        counts.append(block_has_object.sum())

    counts = np.asarray(counts)
    valid = counts > 0

    if valid.sum() < 2:
        return np.nan

    # slope of log(N boxes) vs log(1 / box size)
    coeffs = np.polyfit(np.log(1 / sizes[valid]), np.log(counts[valid]), 1)
    return coeffs[0]


def collect_features(images, quant_masks):
    """
    Collects morphology features from each labeled cell mask.

    PI intensity is measured once per image/FOV using channel 0, not per cell.
    """
    logger.info('collecting cell morphology features...')
    results = []

    properties = [
        'label',
        'area',
        'perimeter',
        'eccentricity',
        'solidity',
        'major_axis_length',
        'minor_axis_length',
        'bbox',
    ]

    for name, img in images.items():
        if name not in quant_masks:
            logger.warning(f"No mask found for image: {name}. Skipping.")
            continue

        pi_img = get_channel(img, PI_CHANNEL)
        mask = quant_masks[name]

        # whole field-of-view PI intensity, not cell-level PI intensity
        pi_fov_intensity_mean = np.nanmean(pi_img)
        pi_fov_intensity_median = np.nanmedian(pi_img)
        pi_fov_intensity_sum = np.nansum(pi_img)

        df = pd.DataFrame(measure.regionprops_table(mask, properties=properties))

        if df.empty:
            logger.warning(f"No objects found in mask for image: {name}.")
            continue

        # rename label to cell_number so it matches your old output logic
        df = df.rename(columns={'label': 'cell_number'})

        # core shape features
        df['circularity'] = (4 * np.pi * df['area']) / (df['perimeter'] ** 2 + 1e-9)
        df['aspect_ratio'] = df['minor_axis_length'] / (df['major_axis_length'] + 1e-9)

        convexities = []
        fractal_dimensions = []

        for _, row in df.iterrows():
            lbl = int(row['cell_number'])
            single_cell = mask == lbl

            # Convexity: convex hull perimeter divided by object perimeter.
            # Values closer to 1 are smoother/more convex.
            convex_hull = morphology.convex_hull_image(single_cell)
            convex_perimeter = measure.perimeter(convex_hull)
            cell_perimeter = row['perimeter']
            convexity = convex_perimeter / (cell_perimeter + 1e-9)
            convexities.append(convexity)

            fractal_dimensions.append(box_counting_fractal_dimension(single_cell))

        df['convexity'] = convexities
        df['fractal_dimension'] = fractal_dimensions

        # image-level metadata/intensity copied to each cell row
        df['image_name'] = name
        df['pi_fov_intensity_mean'] = pi_fov_intensity_mean
        df['pi_fov_intensity_median'] = pi_fov_intensity_median
        df['pi_fov_intensity_sum'] = pi_fov_intensity_sum
        df['n_cells_in_fov'] = len(df)

        # optional physical area/perimeter, useful if SCALE_PX is correct
        df['area_um2'] = df['area'] * (SCALE_PX ** 2)
        df['perimeter_um'] = df['perimeter'] * SCALE_PX

        results.append(df)

    logger.info('feature extraction done.')
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def generate_proofs(images, quant_masks):
    """
    Simple proof plot per image:
      (1) PI channel raw
      (2) cell mask labels
      (3) PI channel with cell outlines
    """
    logger.info('generating proof plots...')

    for name, img in images.items():
        if name not in quant_masks:
            continue

        pi_img = get_channel(img, PI_CHANNEL)
        mask = quant_masks[name]
        contours = measure.find_contours((mask > 0).astype(int), 0.8)
        contours = [c for c in contours if len(c) >= 20]

        fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15, 6))

        ax0.imshow(pi_img, cmap='gray_r')
        ax0.set_title('PI channel raw')
        ax0.axis('off')

        ax1.imshow(mask, cmap='nipy_spectral')
        ax1.set_title('Cell mask labels')
        ax1.axis('off')

        ax2.imshow(pi_img, cmap='gray_r')
        for line in contours:
            ax2.plot(line[:, 1], line[:, 0], c='k', lw=0.6)
        ax2.set_title('PI + cell outlines')
        ax2.axis('off')

        scalebar = ScaleBar(
            SCALE_PX, SCALE_UNIT, location='lower right',
            pad=0.3, sep=2, box_alpha=0, color='gray',
            length_fraction=0.3
        )
        ax0.add_artist(scalebar)

        fig.suptitle(f'{name} | cells: {np.unique(mask).size - 1}', y=0.98)
        fig.tight_layout()
        fig.savefig(f'{proofs_folder}{name}_morphology_proof.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    logger.info('proofs saved.')


if __name__ == '__main__':
    logger.info('loading images and masks...')
    images = load_images(image_folder)
    masks = load_masks(mask_folder)

    # Build the cell/nucleus masks to quantify.
    # For your stated goal, MASK_REGION should usually stay as "cell".
    quant_masks = build_quant_masks(masks, MASK_REGION)

    logger.info(f'Filtering masks smaller than {MIN_CELL_AREA_UM2} um²...')
    logger.info(f'Min area (pixels): {MIN_CELL_AREA_PX:.2f}')

    quant_masks = {
        name: filter_small_masks(mask, MIN_CELL_AREA_PX)
        for name, mask in quant_masks.items()
    }

    # --- feature extraction ---
    features = collect_features(images, quant_masks)

    if features.empty:
        logger.warning('No cell masks found; nothing to save/plot.')
        sys.exit(0)

    # --- generate proofs ---
    generate_proofs(images, quant_masks)
    logger.info('proofs complete.')

    # --- save full single-cell morphology table ---
    logger.info('saving morphology features...')
    features.to_csv(f'{output_folder}cell_morphology_features.csv', index=False)

    # --- save one-row-per-image PI summary table ---
    # This is useful because PI is intentionally FOV-level, not cell-level.
    image_pi_summary = features[[
        'image_name',
        'pi_fov_intensity_mean',
        'pi_fov_intensity_median',
        'pi_fov_intensity_sum',
        'n_cells_in_fov'
    ]].drop_duplicates()

    image_pi_summary.to_csv(f'{output_folder}image_level_pi_intensity.csv', index=False)

    logger.info('pipeline complete.')

"""The two fibrosis detection methods, applied to one tile, and structural exclusion."""
import cv2
import numpy as np
from histomicstk.preprocessing.color_deconvolution import color_deconvolution, stain_color_map
from skimage.filters import threshold_otsu


def stain_deconvolution(rgb, cortex, stains=("hematoxylin", "eosin", "null"), channel=1):
    """HistomicsTK colour deconvolution, one component, one Otsu threshold for the tile. No cleaning."""
    w = np.array([stain_color_map[s] for s in stains]).T
    stain = color_deconvolution(rgb, w).Stains[:, :, channel]  # uint8, dark = stained
    t, _ = cv2.threshold(stain, 0, 255, cv2.THRESH_OTSU)
    return (stain <= t) & (cortex > 0)


def remove_small(mask, min_area):
    """Remove objects whose outer contour area is below min_area pixels."""
    mask = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    keep = np.zeros_like(mask)
    for c in contours:
        if cv2.contourArea(c) >= min_area:
            cv2.drawContours(keep, [c], -1, 1, thickness=cv2.FILLED)
    return (mask & keep).astype(bool)


def red_minus_green(rgb, cortex, saturated_total_pct=0.35, min_object_area=100):
    """R - G (float32), contrast stretch to symmetric percentiles of the whole tile, one Otsu threshold, small objects removed."""
    f = rgb.astype(np.float32)
    d = f[:, :, 0] - f[:, :, 1]
    lo, hi = np.percentile(d, [saturated_total_pct / 2, 100 - saturated_total_pct / 2])
    d = np.clip(d, lo, hi)
    return remove_small((d > threshold_otsu(d)) & (cortex > 0), min_object_area)


def exclude_structures(before, glomeruli, tubules):
    """The only operation separating 'before' from 'after', for both methods."""
    return before & ~(glomeruli > 0) & ~(tubules > 0)

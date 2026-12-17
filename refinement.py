"""Local-contrast SAR oil slick refinement helpers."""
import numpy as np
from scipy.ndimage import binary_closing, binary_opening, label, uniform_filter


def _local_contrast_mask(a):
    a_f = a.astype(np.float32)
    local = uniform_filter(a_f, size=9)
    # Use the brighter of 129 px and 257 px surrounds so large slick interiors are not hollowed out.
    bg_mid = uniform_filter(a_f, size=129)
    bg_wide = uniform_filter(a_f, size=257)
    background = np.maximum(bg_mid, bg_wide)
    return local, background


def refine_scores(a, scores, valid):
    """Return continuous local-contrast-weighted RF scores in [0, 1] for ensemble fusion."""
    local, background = _local_contrast_mask(a)
    contrast = np.clip((background - local - 0.3) / 1.5, 0.0, 1.0)
    out = np.where(valid, np.clip(scores, 0.0, 1.0) * contrast, 0.0).astype(np.float32)
    return out


def refine(a, scores, valid, threshold):
    """Thresholded and morphologically cleaned local-contrast mask."""
    local, background = _local_contrast_mask(a)
    pred = valid & (scores >= threshold) & (local < background - 1.0)
    pred = binary_closing(binary_opening(pred, iterations=1), iterations=2) & valid
    ids, _ = label(pred)
    counts = np.bincount(ids.ravel())
    keep = counts >= 64
    keep[0] = False
    return keep[ids]

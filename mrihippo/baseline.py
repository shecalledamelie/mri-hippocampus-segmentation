"""A simple non-learned baseline: a shape prior.

Every training label is resized to a common grid and averaged. For a new case the prior is
resized to the case's shape and thresholded. It ignores the image intensities completely, so
any gain of the U-Net over it comes from actually using the image.
"""
import numpy as np
from scipy import ndimage as ndi


def _resize(arr, shape, order):
    factors = [t / s for t, s in zip(shape, arr.shape)]
    out = ndi.zoom(arr.astype(np.float32), factors, order=order)
    # zoom can be off by one voxel because of rounding; force the exact shape
    fixed = np.zeros(shape, dtype=np.float32)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(out.shape, shape))
    fixed[sl] = out[sl]
    return fixed


def fit_prior(masks, grid=(32, 32, 32)):
    return np.mean([_resize(m, grid, order=1) for m in masks], axis=0)


def predict_prior(prior, out_shape, thr=0.5):
    return _resize(prior, out_shape, order=1) > thr

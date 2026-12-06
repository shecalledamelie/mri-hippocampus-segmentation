import numpy as np


def dice(pred, truth, eps=1e-8):
    pred, truth = pred.astype(bool), truth.astype(bool)
    inter = (pred & truth).sum()
    return float((2 * inter + eps) / (pred.sum() + truth.sum() + eps))


def iou(pred, truth, eps=1e-8):
    pred, truth = pred.astype(bool), truth.astype(bool)
    inter = (pred & truth).sum()
    union = (pred | truth).sum()
    return float((inter + eps) / (union + eps))


def mean_ci(values, n_boot=2000, seed=0):
    """Mean and 95% bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def relative_volume_error(pred, truth):
    """(predicted volume - true volume) / true volume, in voxel counts (same voxel size)."""
    t = truth.astype(bool).sum()
    return float((pred.astype(bool).sum() - t) / max(t, 1))

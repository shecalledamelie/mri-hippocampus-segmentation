"""Loading and preparing the Medical Segmentation Decathlon Task04 (Hippocampus) data.

Expected folder layout (after extracting the .tar):
    data/Task04_Hippocampus/imagesTr/hippocampus_001.nii.gz ...
    data/Task04_Hippocampus/labelsTr/hippocampus_001.nii.gz ...
Labels: 0 background, 1 anterior hippocampus, 2 posterior hippocampus.
Here the task is binary: whole hippocampus (label > 0) against background.
"""
import os
import numpy as np


def list_cases(root):
    """Sorted (image_path, label_path) pairs. Ignores hidden files such as macOS '._*' resource forks."""
    img_dir, lab_dir = os.path.join(root, "imagesTr"), os.path.join(root, "labelsTr")
    names = sorted(n for n in os.listdir(img_dir) if n.endswith(".nii.gz") and not n.startswith("."))
    pairs = []
    for n in names:
        lab = os.path.join(lab_dir, n)
        if os.path.exists(lab):
            pairs.append((os.path.join(img_dir, n), lab))
    if not pairs:
        raise FileNotFoundError(f"No image/label pairs found under {root}")
    return pairs


def load_case(img_path, lab_path):
    """Return (volume float32, binary label bool, voxel volume in mm^3)."""
    import nibabel as nib  # imported here so the rest of the package works without it
    img = nib.load(img_path)
    lab = nib.load(lab_path)
    vol = np.asarray(img.get_fdata(), dtype=np.float32)
    mask = np.asarray(lab.get_fdata()) > 0
    voxel_mm3 = float(np.prod(img.header.get_zooms()[:3]))
    return vol, mask, voxel_mm3


def standardize(vol):
    return ((vol - vol.mean()) / (vol.std() + 1e-8)).astype(np.float32)


def pad_min(arr, size, value=0):
    """Pad each axis symmetrically so that it is at least `size` voxels long."""
    pads = []
    for d in arr.shape:
        extra = max(0, size - d)
        pads.append((extra // 2, extra - extra // 2))
    return np.pad(arr, pads, mode="constant", constant_values=value), pads


def unpad(arr, pads):
    sl = tuple(slice(p[0], arr.shape[i] - p[1]) for i, p in enumerate(pads))
    return arr[sl]


def split_cases(n, n_train, n_test, seed=0):
    """Patient-level split: the same case never appears in both train and test."""
    if n_train + n_test > n:
        raise ValueError("n_train + n_test exceeds the number of cases")
    order = np.random.default_rng(seed).permutation(n)
    test = sorted(order[:n_test].tolist())
    train = sorted(order[n_test:n_test + n_train].tolist())
    return train, test

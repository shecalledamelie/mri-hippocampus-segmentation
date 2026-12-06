"""Print a summary of the dataset: number of cases, shapes, voxel sizes, label values."""
import argparse
import numpy as np
from mrihippo.data import list_cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/Task04_Hippocampus")
    a = ap.parse_args()
    import nibabel as nib
    pairs = list_cases(a.data_dir)
    print(f"{len(pairs)} image/label pairs")
    shapes, zooms, fracs = [], [], []
    for img, lab in pairs:
        im, lb = nib.load(img), nib.load(lab)
        shapes.append(im.shape); zooms.append(im.header.get_zooms()[:3])
        arr = np.asarray(lb.dataobj)
        fracs.append(float((arr > 0).mean()))
    shapes = np.array(shapes)
    print("shape min:", shapes.min(0), " max:", shapes.max(0))
    print("voxel size (mm), first case:", zooms[0])
    print("label values, first case:", np.unique(np.asarray(nib.load(pairs[0][1]).dataobj)))
    print(f"hippocampus fraction of volume: mean {np.mean(fracs):.3f}, min {np.min(fracs):.3f}, max {np.max(fracs):.3f}")


if __name__ == "__main__":
    main()

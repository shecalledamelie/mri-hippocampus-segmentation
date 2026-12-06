# mri-hippocampus-segmentation

3D segmentation of the hippocampus on real brain MRI, using the Medical Segmentation Decathlon
(Task04, Hippocampus). A small 3D U-Net in PyTorch is trained on 3D patches with 3D
augmentation and evaluated per patient against a simple baseline.

Related repository (same workflow on synthetic volumes with known ground truth):
[vol3d-segmentation](https://github.com/shecalledamelie/vol3d-segmentation).

## Data
Medical Segmentation Decathlon, Task04 Hippocampus: T1 brain MRI volumes cropped around the
hippocampus, with expert masks (anterior and posterior parts). Here the task is binary: whole
hippocampus against background. Dataset paper: Antonelli et al., *The Medical Segmentation
Decathlon*, arXiv:1902.09063. The data are not included in this repository (see `data/README.md`).

## What is in it
| Part | File |
|---|---|
| Loading (NIfTI), per-volume standardisation, padding, patient-level split | `mrihippo/data.py` |
| Baseline: a shape prior (average of training masks), which ignores the image | `mrihippo/baseline.py` |
| 3D U-Net, patch sampling, 3D augmentation, sliding-window inference | `mrihippo/unet3d.py` |
| Dice, IoU, relative volume error, bootstrap 95% confidence interval | `mrihippo/metrics.py` |
| Dataset summary, training and evaluation | `scripts/inspect_data.py`, `scripts/train.py` |
| Tests | `tests/` |

## Run it
```bash
pip install -r requirements.txt
pytest
python -m scripts.inspect_data                 # check the data are found
python -m scripts.train                        # default: 100 training patients, 40 test patients
python -m scripts.train --n_train 10 --out results_n10   # fewer labelled patients
```

## Method in short
- Each volume is standardised (zero mean, unit variance) and training uses random 24^3 patches,
  60% of them centred on a hippocampus voxel, with random flips, 90-degree rotations, intensity
  changes and noise.
- Loss: binary cross-entropy plus soft Dice. Inference: sliding window with overlapping patches.
- The split is by patient: no patient appears in both training and test sets.
- Metrics per test patient: Dice, IoU and relative volume error, summarised as the mean with a
  bootstrap 95% confidence interval over patients.

## Results
Held-out evaluation on 40 patients (same test patients in all runs; mean with 95% bootstrap CI over patients). Shape-prior baseline: Dice 0.75. 3D U-Net trained with 10, 30 and 100 labelled patients: Dice 0.851 [0.831, 0.868], 0.856 [0.833, 0.876] and 0.847 [0.829, 0.863]; mean absolute volume error 10.1%, 8.6% and 7.3% (baseline 11.2%, 12.1%, 13.2%). The U-Net beats the baseline in Dice from 10 patients on, with no clear change in Dice from 10 to 100 patients, while volume error improves with more data. One training run per setting, so small differences are not conclusive.
## Limits
- Small network and short training; the aim is a clean, reproducible workflow, not a state-of-the-art score.
- One dataset, one random split and one training run per setting, so small differences are not conclusive.
- Not intended for clinical use.

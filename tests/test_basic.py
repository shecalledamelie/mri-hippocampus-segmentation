import os
import numpy as np
import pytest
from mrihippo.data import pad_min, unpad, split_cases, standardize, list_cases
from mrihippo.baseline import fit_prior, predict_prior
from mrihippo.metrics import dice, relative_volume_error


def test_pad_unpad_roundtrip():
    a = np.random.default_rng(0).random((20, 31, 25))
    p, pads = pad_min(a, 24)
    assert min(p.shape) >= 24
    assert np.array_equal(unpad(p, pads), a)


def test_split_is_patient_level():
    tr, te = split_cases(50, 30, 10, seed=1)
    assert not set(tr) & set(te) and len(tr) == 30 and len(te) == 10
    with pytest.raises(ValueError):
        split_cases(10, 8, 5)


def test_standardize():
    v = standardize(np.random.default_rng(0).random((8, 8, 8)) * 100 + 5)
    assert abs(v.mean()) < 1e-5 and abs(v.std() - 1) < 1e-3


def test_prior_baseline_on_centred_blobs():
    masks = []
    for s in [(36, 50, 35), (40, 46, 38), (34, 52, 33)]:
        m = np.zeros(s, bool)
        c = [d // 2 for d in s]
        m[c[0] - 6:c[0] + 6, c[1] - 10:c[1] + 10, c[2] - 5:c[2] + 5] = True
        masks.append(m)
    prior = fit_prior(masks)
    pred = predict_prior(prior, (38, 48, 36))
    truth = np.zeros((38, 48, 36), bool); truth[13:25, 14:34, 13:23] = True
    assert pred.shape == truth.shape and dice(pred, truth) > 0.7
    assert abs(relative_volume_error(truth, truth)) < 1e-9


def test_list_cases_ignores_hidden_files(tmp_path):
    for sub in ("imagesTr", "labelsTr"):
        (tmp_path / sub).mkdir()
        for n in ("hippocampus_001.nii.gz", "._hippocampus_001.nii.gz"):
            (tmp_path / sub / n).write_bytes(b"x")
    pairs = list_cases(str(tmp_path))
    assert len(pairs) == 1 and "._" not in pairs[0][0]


def test_load_case_with_nibabel(tmp_path):
    nib = pytest.importorskip("nibabel")
    from mrihippo.data import load_case
    vol = np.random.default_rng(0).random((10, 12, 11)).astype(np.float32)
    lab = (vol > 0.8).astype(np.uint8)
    aff = np.diag([1.0, 1.0, 2.0, 1.0])
    nib.save(nib.Nifti1Image(vol, aff), str(tmp_path / "i.nii.gz"))
    nib.save(nib.Nifti1Image(lab, aff), str(tmp_path / "l.nii.gz"))
    v, m, vox = load_case(str(tmp_path / "i.nii.gz"), str(tmp_path / "l.nii.gz"))
    assert v.shape == (10, 12, 11) and m.dtype == bool and abs(vox - 2.0) < 1e-6

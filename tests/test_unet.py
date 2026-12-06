import numpy as np
import pytest

torch = pytest.importorskip("torch")
from mrihippo.unet3d import UNet3D, predict_volume, make_batch, standardize


def test_forward_shape():
    out = UNet3D(base=4)(torch.zeros(2, 1, 16, 16, 16))
    assert out.shape == (2, 1, 16, 16, 16)


def test_batch_and_inference_shapes():
    rng = np.random.default_rng(0)
    vol = standardize(rng.normal(size=(30, 40, 28)).astype(np.float32))
    lab = rng.random(vol.shape) > 0.97
    x, y = make_batch([vol], [lab], 16, 3, rng)
    assert x.shape == (3, 1, 16, 16, 16) and y.shape == x.shape
    p = predict_volume(UNet3D(base=4), vol, size=16, stride=8)
    assert p.shape == vol.shape

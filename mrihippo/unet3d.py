"""A small 3D U-Net, patch sampling, 3D augmentation and sliding-window inference (PyTorch)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU(inplace=True),
            nn.Conv3d(cout, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    """Two downsampling steps; input sizes must be divisible by 4."""

    def __init__(self, base=8):
        super().__init__()
        b = base
        self.e1, self.e2, self.bott = Block(1, b), Block(b, 2 * b), Block(2 * b, 4 * b)
        self.pool = nn.MaxPool3d(2)
        self.up2 = nn.ConvTranspose3d(4 * b, 2 * b, 2, stride=2)
        self.d2 = Block(4 * b, 2 * b)
        self.up1 = nn.ConvTranspose3d(2 * b, b, 2, stride=2)
        self.d1 = Block(2 * b, b)
        self.out = nn.Conv3d(b, 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.bott(self.pool(x2))
        y = self.d2(torch.cat([self.up2(x3), x2], dim=1))
        y = self.d1(torch.cat([self.up1(y), x1], dim=1))
        return self.out(y)  # logits


def bce_dice_loss(logits, target, eps=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    dice = (2 * inter + eps) / (p.sum() + target.sum() + eps)
    return bce + (1 - dice)


def standardize(vol):
    return ((vol - vol.mean()) / (vol.std() + 1e-8)).astype(np.float32)


def sample_patch(vol, lab, size, rng, pos_prob=0.6):
    """Random patch; with probability pos_prob centre it on a positive voxel."""
    nz, ny, nx = vol.shape
    if rng.random() < pos_prob and lab.any():
        pts = np.argwhere(lab)
        c = pts[rng.integers(len(pts))]
        start = [int(np.clip(c[i] - size // 2, 0, vol.shape[i] - size)) for i in range(3)]
    else:
        start = [int(rng.integers(0, vol.shape[i] - size + 1)) for i in range(3)]
    sl = tuple(slice(s, s + size) for s in start)
    return vol[sl], lab[sl]


def augment(v, l, rng):
    """3D augmentation: random flips, 90-degree rotations in the (y, x) plane,
    intensity gain/offset and Gaussian noise (applied to the image only)."""
    for ax in range(3):
        if rng.random() < 0.5:
            v, l = np.flip(v, ax), np.flip(l, ax)
    k = int(rng.integers(0, 4))
    v, l = np.rot90(v, k, axes=(1, 2)), np.rot90(l, k, axes=(1, 2))
    v = v * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
    v = v + rng.normal(scale=0.05, size=v.shape)
    return np.ascontiguousarray(v, dtype=np.float32), np.ascontiguousarray(l, dtype=np.float32)


def make_batch(vols, labs, size, batch_size, rng):
    xs, ys = [], []
    for _ in range(batch_size):
        i = int(rng.integers(len(vols)))
        v, l = sample_patch(vols[i], labs[i], size, rng)
        v, l = augment(v, l, rng)
        xs.append(v[None]); ys.append(l[None])
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def _starts(dim, size, stride):
    s = list(range(0, dim - size + 1, stride))
    if s[-1] != dim - size:
        s.append(dim - size)
    return s


@torch.no_grad()
def predict_volume(model, vol, size=32, stride=16, device="cpu"):
    """Sliding-window inference; overlapping logits are averaged. Returns probabilities."""
    model.eval()
    acc = np.zeros(vol.shape, dtype=np.float32)
    cnt = np.zeros(vol.shape, dtype=np.float32)
    for z in _starts(vol.shape[0], size, stride):
        for y in _starts(vol.shape[1], size, stride):
            for x in _starts(vol.shape[2], size, stride):
                patch = torch.from_numpy(vol[z:z + size, y:y + size, x:x + size][None, None]).to(device)
                logit = model(patch)[0, 0].cpu().numpy()
                acc[z:z + size, y:y + size, x:x + size] += logit
                cnt[z:z + size, y:y + size, x:x + size] += 1
    return 1 / (1 + np.exp(-acc / cnt))

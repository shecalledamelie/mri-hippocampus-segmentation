"""Train a small 3D U-Net on the hippocampus data and evaluate it per patient.

Compared on held-out patients with: (a) a shape-prior baseline that ignores the image,
(b) the 3D U-Net. Metrics: Dice, IoU, relative volume error, with bootstrap 95% CIs.
"""
import argparse, json, os, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mrihippo.data import list_cases, load_case, standardize, pad_min, unpad, split_cases
from mrihippo.baseline import fit_prior, predict_prior
from mrihippo.metrics import dice, iou, mean_ci, relative_volume_error
from mrihippo.unet3d import UNet3D, bce_dice_loss, make_batch, predict_volume


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/Task04_Hippocampus")
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=40)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--patch", type=int, default=24)
    ap.add_argument("--base", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    pairs = list_cases(a.data_dir)
    tr_idx, te_idx = split_cases(len(pairs), a.n_train, a.n_test, seed=a.seed)
    print(f"{len(pairs)} cases: {len(tr_idx)} train, {len(te_idx)} test (patient-level split), device = {dev}")

    train_vols, train_labs, train_masks = [], [], []
    for i in tr_idx:
        v, m, _ = load_case(*pairs[i])
        train_masks.append(m)
        v, _ = pad_min(standardize(v), a.patch)
        m, _ = pad_min(m, a.patch)
        train_vols.append(v); train_labs.append(m)
    prior = fit_prior(train_masks)

    model = UNet3D(base=a.base).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    t0 = time.time()
    for it in range(1, a.iters + 1):
        model.train()
        x, y = make_batch(train_vols, train_labs, a.patch, a.batch, rng)
        loss = bce_dice_loss(model(x.to(dev)), y.to(dev))
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0 or it == 1:
            print(f"iter {it:5d}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)")

    rows = []
    for k, i in enumerate(te_idx):
        v, m, _ = load_case(*pairs[i])
        vp, pads = pad_min(standardize(v), a.patch)
        prob = predict_volume(model, vp, size=a.patch, stride=a.patch // 2, device=dev)
        pred = unpad(prob, pads) > 0.5
        base = predict_prior(prior, m.shape)
        rows.append(dict(case=os.path.basename(pairs[i][0]),
                         dice_prior=dice(base, m), dice_unet=dice(pred, m),
                         iou_prior=iou(base, m), iou_unet=iou(pred, m),
                         volerr_prior=relative_volume_error(base, m),
                         volerr_unet=relative_volume_error(pred, m)))
        if k == 0:
            z = int(np.argmax(m.sum(axis=(0, 1))))
            fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
            for a_, im, t in zip(ax, (v[:, :, z], m[:, :, z], base[:, :, z], pred[:, :, z]),
                                 ("MRI (axial slice)", "Ground truth", "Shape prior", "3D U-Net")):
                a_.imshow(im.T, cmap="gray", origin="lower"); a_.set_title(t); a_.axis("off")
            fig.tight_layout(); fig.savefig(f"{a.out}/example.png", dpi=130); plt.close(fig)
    for key in ("dice_prior", "dice_unet", "iou_prior", "iou_unet"):
        mu, lo, hi = mean_ci([r[key] for r in rows])
        print(f"{key:11s} mean {mu:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    for key in ("volerr_prior", "volerr_unet"):
        vals = [abs(r[key]) for r in rows]
        mu, lo, hi = mean_ci(vals)
        print(f"{key:12s} mean |error| {mu:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    json.dump(dict(args=vars(a), per_case=rows), open(f"{a.out}/results.json", "w"), indent=1)
    torch.save(model.state_dict(), f"{a.out}/unet.pt")


if __name__ == "__main__":
    main()

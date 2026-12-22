"""CPU spatial detector adapters and matched organ readouts."""

import numpy as np
import math, torch
from torch import nn
import torch.nn.functional as F
from PIL import Image

ROI_BOXES = [
    (66, 106, 118, 142),  # 0: left eye core
    (138, 106, 190, 142),  # 1: right eye core
    (63, 88, 122, 110),  # 2: left brow
    (134, 88, 193, 110),  # 3: right brow
    (104, 138, 152, 178),  # 4: nose
    (76, 178, 184, 224),  # 5: mouth
]
ORGAN_ROI_IDX = {"eyes": [0, 1, 2, 3], "nose": [4], "mouth": [5]}

OUTSIDE_MASK = np.ones((256, 256), dtype=bool)
for _x0, _y0, _x1, _y1 in ROI_BOXES:
    OUTSIDE_MASK[_y0:_y1, _x0:_x1] = False

ORGAN_MASKS = {}
for _o, _idxs in ORGAN_ROI_IDX.items():
    _m = np.zeros((256, 256), dtype=bool)
    for _i in _idxs:
        _x0, _y0, _x1, _y1 = ROI_BOXES[_i]
        _m[_y0:_y1, _x0:_x1] = True
    ORGAN_MASKS[_o] = _m


def extract_rich_86d_and_maps(resp_map: np.ndarray):
    """Extract 86-d rich spatial features + (6, 16, 16) float16 ROI maps + 4 energy shares (eyes, nose, mouth, bg)."""
    a = np.asarray(resp_map, dtype=np.float32)
    # Gradient magnitude map
    gx = np.abs(np.diff(a, axis=1, prepend=a[:, :1]))
    gy = np.abs(np.diff(a, axis=0, prepend=a[:1, :]))
    grad = np.hypot(gx, gy)

    def stats10(vals: np.ndarray, gvals: np.ndarray):
        v = vals.ravel()
        n = v.size
        k1 = max(1, math.ceil(n * 0.01))
        k5 = max(1, math.ceil(n * 0.05))
        k10 = max(1, math.ceil(n * 0.10))
        top1 = float(np.partition(v, -k1)[-k1:].mean())
        top5 = float(np.partition(v, -k5)[-k5:].mean())
        top10 = float(np.partition(v, -k10)[-k10:].mean())
        q90, q95, q99 = np.quantile(v, [0.90, 0.95, 0.99])
        return [
            float(v.mean()),
            float(v.std()),
            float(v.max()),
            float(q90),
            float(q95),
            float(q99),
            top1,
            top5,
            top10,
            float(gvals.mean()),
        ]

    feats = stats10(a, grad)  # 0..9: global
    roi_maps = np.empty((6, 16, 16), dtype=np.float16)
    for idx, (x0, y0, x1, y1) in enumerate(ROI_BOXES):
        patch = a[y0:y1, x0:x1]
        feats.extend(stats10(patch, grad[y0:y1, x0:x1]))  # 10..69: 6 boxes
        t_p = torch.from_numpy(patch)[None, None]
        roi_maps[idx] = (
            F.interpolate(t_p, size=(16, 16), mode="bilinear", align_corners=False)[
                0, 0
            ]
            .numpy()
            .astype(np.float16)
        )
    feats.extend(
        stats10(a[OUTSIDE_MASK], grad[OUTSIDE_MASK])
    )  # 70..79: outside background

    # Extra 6 spatial moment & organ-energy-share features (80..85):
    pos = np.maximum(a, 0.0)
    tot = float(pos.sum()) + 1e-8
    yy, xx = np.mgrid[0:256, 0:256]
    cy = float((pos * yy).sum() / tot) / 256.0
    cx = float((pos * xx).sum() / tot) / 256.0
    e_eyes = float(pos[ORGAN_MASKS["eyes"]].sum() / tot)
    e_nose = float(pos[ORGAN_MASKS["nose"]].sum() / tot)
    e_mouth = float(pos[ORGAN_MASKS["mouth"]].sum() / tot)
    e_bg = float(pos[OUTSIDE_MASK].sum() / tot)
    feats.extend([cx, cy, e_eyes, e_nose, e_mouth, e_bg])
    return (
        np.asarray(feats, dtype=np.float32),
        roi_maps,
        np.asarray([e_eyes, e_nose, e_mouth, e_bg], dtype=np.float32),
    )


class SmallROICNN(nn.Module):
    """Lightweight CNN operating directly on the 6 x 16 x 16 organ ROI response maps + global summary stats."""

    def __init__(self, n_global: int, out_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),  # 48x2x2 = 192
        )
        self.head = nn.Sequential(
            nn.Linear(192 + n_global, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, maps, glob):
        h = self.conv(maps).flatten(1)
        return self.head(torch.cat([h, glob], dim=1))


def train_mlp(
    X_tr, y_tr, w_tr, n_e, n_c, n_b, width, out_dim, steps=800, lr=2e-3, seed=20261210
):
    torch.manual_seed(seed)
    device = torch.device("cpu")
    net = nn.Sequential(
        nn.Linear(X_tr.shape[1], width), nn.SiLU(), nn.Linear(width, out_dim)
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    X_t = torch.from_numpy(X_tr).to(device)
    y_t = torch.from_numpy(y_tr).to(device)
    w_t = torch.from_numpy(w_tr).to(device)
    for _ in range(steps):
        opt.zero_grad()
        lg = net(X_t)
        loss = (
            F.binary_cross_entropy_with_logits(lg, y_t, reduction="none") * w_t
        ).sum()
        for j in range(out_dim):
            loss = (
                loss
                + 0.5
                * F.softplus(
                    torch.topk(lg[n_e + n_c :, j], k=max(1, n_b // 5)).values
                ).mean()
            )
            loss = (
                loss
                + 0.5
                * F.softplus(
                    torch.topk(lg[n_e : n_e + n_c, j], k=max(1, n_c // 5)).values
                ).mean()
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval()


def train_roi_cnn(
    M_tr,
    G_tr,
    y_tr,
    w_tr,
    n_e,
    n_c,
    n_b,
    out_dim,
    epochs=25,
    batch_size=256,
    seed=20261210,
):
    torch.manual_seed(seed)
    device = torch.device("cpu")
    net = SmallROICNN(G_tr.shape[1], out_dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    n_all = len(M_tr)
    M_t = torch.from_numpy(M_tr.astype(np.float32))
    G_t = torch.from_numpy(G_tr.astype(np.float32))
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    w_t = torch.from_numpy(w_tr.astype(np.float32))
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        perm = rng.permutation(n_all)
        for s in range(0, n_all, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            lg = net(M_t[idx].to(device), G_t[idx].to(device))
            loss = (
                F.binary_cross_entropy_with_logits(
                    lg, y_t[idx].to(device), reduction="none"
                )
                * w_t[idx].to(device)
            ).sum() * (n_all / len(idx))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    return net.eval()


class WAM:
    def __init__(self, net, message, transform, unnormalize, device="cpu"):
        self.net = net.eval().to(device)
        self.msg = message.to(device)
        self.transform = transform
        self.undo = unnormalize
        self.device = device

    def tensor(self, x):
        return self.transform(Image.fromarray(x)).unsqueeze(0).to(self.device)

    def embed(self, x):
        t = self.undo(self.net.embed(self.tensor(x), self.msg)["imgs_w"])[0]
        return t.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()

    def detect(self, x):
        m = self.net.detect(self.tensor(x))["preds"][:, :1].sigmoid()
        return (
            F.interpolate(m, (256, 256), mode="bilinear", align_corners=False)[0, 0]
            .cpu()
            .numpy()
        )


class OmniGuard:
    def __init__(self, net, device="cpu"):
        self.net = net
        self.device = device

    def tensor(self, x):
        return (
            torch.from_numpy(x.copy()).permute(2, 0, 1)[None].to(self.device).float()
            / 255
        )

    def embed(self, x):
        return self.net.encode(self.tensor(x))

    def detect(self, x):
        return self.net.decode(self.tensor(x))


class Spatial:
    spatial = True

    def __init__(self, model):
        self.model = model

    def publish(self, image, profile):
        arr = np.asarray(self.model.embed(image))
        if arr.shape != image.shape or arr.dtype != np.uint8:
            raise ValueError("expected uint8 RGB release")
        return arr, None

    def measure(self, image):
        m = np.asarray(self.model.detect(image), dtype=np.float32).squeeze()
        if m.shape != (256, 256) or not np.isfinite(m).all():
            raise ValueError("Expected finite 256x256 response")
        x, roi, _ = extract_rich_86d_and_maps(m)
        return np.r_[x, roi.ravel()]


def readout(fit, cal, test, kind, steps=800, epochs=25, seed=20261210):
    from evaluation.ablate import cutoff

    torch.set_num_threads(4)
    groups = [fit["target"].any(1), fit["clean"], fit["benign"]]
    sizes = [int(g.sum()) for g in groups]
    if not min(sizes):
        raise ValueError("Missing FIT groups")
    ix = np.concatenate([np.flatnonzero(g) for g in groups])
    y = fit["target"][ix].astype(np.float32)
    n = y.sum(0)
    if np.any(n == 0):
        raise ValueError("Missing target")
    w = np.where(y, 0.5 / n, 0.5 / (len(y) - n)).astype(np.float32)
    x = fit["maps"][ix, :86]
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-6)

    def inputs(arr):
        z = ((arr[:, :86] - mu) / sd).astype(np.float32)
        if kind == "cnn":
            return (
                arr[:, 86:].astype(np.float32).reshape(-1, 6, 16, 16),
                z[:, np.r_[0:10, 70:86]],
            )
        return (z,)

    args = inputs(fit["maps"][ix])
    if kind == "cnn":
        net = train_roi_cnn(*args, y, w, *sizes, 3, epochs=epochs, seed=seed)
    else:
        net = train_mlp(*args, y, w, *sizes, int(kind), 3, steps=steps, seed=seed)

    @torch.inference_mode()
    def predict(d):
        return np.concatenate(
            [
                net(*map(torch.from_numpy, inputs(batch))).numpy()
                for batch in np.array_split(d["maps"], math.ceil(len(d["maps"]) / 256))
            ]
        )

    return predict(test) > cutoff(cal, predict(cal))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from evaluation.ablate import split, save

    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--head", choices=["32", "128", "512", "cnn"], required=True)
    p.add_argument("--seed", type=int, default=20261210)
    a = p.parse_args()
    data = split(a.folder)
    a.out.mkdir(parents=True, exist_ok=True)
    save(a.out, f"{a.head}_{a.seed}", data[-1], readout(*data, a.head, seed=a.seed))

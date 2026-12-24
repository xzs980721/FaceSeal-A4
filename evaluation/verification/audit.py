import numpy as np, sys
from pathlib import Path
import argparse
from training.train_joint import proxy
from faceseal.verifier import *

parser = argparse.ArgumentParser()
parser.add_argument("assets", type=Path)
parser.add_argument("test", type=Path)
parser.add_argument("pred", type=Path)
args = parser.parse_args()
assets = args.assets
d = np.load(assets / "signed.npz")
ds = proxy(d)
print("groups", np.bincount(ds["k"]), d["labels"].sum(0))
print("threshold", params["cut"], pool)
t = np.load(args.test)
p = np.load(args.pred)
y = np.load(assets / "multi.npz")["target"]
print("target", y.shape, y[:8])
for f in WEIGHTS.glob("*.npz"):
    x = np.load(f)
    print(
        f.name,
        sum(x[k].nbytes for k in x),
        [(k, x[k].nbytes) for k in x if f.name in ["eyes_stats.npz", "book.npz"]],
    )
for seed in range(20261119, 20261124):
    h = load_npz(WEIGHTS / f"model_{seed}.npz")
    print(
        seed, *[h[k].round(6) for k in ["th_img", "th_organ", "thco", "tau", "tau_g"]]
    )
    a = t[str(seed)]
    idx = np.sort(np.r_[t["E"], t["C"], t["B"]])
    b = p["test" + str(seed)][4].any(1)
    assert np.array_equal(b, a[idx, 3] > 0)
    print(
        "cross",
        np.bincount(2 * a[idx, 2].astype(int) + b, minlength=4),
        "recover",
        ((a[idx, 0] > 0) != a[idx, 2]).sum(),
    )
for f in ["single", "fit", "multi", "wan", "rob20_clean"]:
    x = np.load(assets / (f + ".npz"))
    l = x["wm_logits" if f == "fit" else "logits"].reshape(-1, 256)
    print(
        f, len(l), ((l[:, 240:] > 0).sum(1) == 0).sum(), accept(l, [0], "crc16").sum()
    )
y = y.reshape(187, 15, 3)[:, :8]
for arm in [0, 1, 4]:
    z = []
    for seed in range(20261119, 20261124):
        a = p["tr" + str(seed)][arm].reshape(187, 8, 3).astype(bool)
        ok = (a == y).all(-1)
        q = a[:, 3:7]
        w = y[:, 3:7]
        z.append(
            [ok[:, s].mean() * 100 for s in [slice(3), slice(3, 6), 6, slice(3, 7)]]
            + [(q & w).sum() / 1683 * 100, (q & ~w).any(-1).mean() * 100]
        )
    print(arm, np.round([z[0], np.mean(z, 0), np.std(z, 0, ddof=1)], 3))
print("true", np.unique(np.load(assets / "single.npz")["packet"][:, -16:]))

import argparse
from pathlib import Path
from collections import defaultdict
from faceseal.verifier import np, calc, score, run, book, load_npz, labs


def exact(a, b):
    return (a == b).all(-1)


def proxy(d):
    rng = np.random.default_rng(20261220)
    parts = []
    n_same = 0
    for fold in range(5):
        sel = d["fold"][d["ix"]] == fold
        p = d["ix"][sel]
        s = d["mask"][sel]
        y = d["labels"][sel]
        by = defaultdict(lambda: [[], [], []])
        for i, u in enumerate(p):
            by[u][y[i].argmax()].append(i)
        trip = np.array(
            [[rng.choice(q) for q in v] for _, v in sorted(by.items()) if all(v)]
        )
        n_same += len(trip)
        mix = np.column_stack(
            [
                rng.choice(np.flatnonzero(y[:, j]), size=len(s), replace=True)
                for j in range(3)
            ]
        )
        t = np.vstack([trip, mix])

        def append(z, kind, target):
            parts.append(
                (
                    z,
                    np.full(len(z), kind),
                    np.broadcast_to(target, (len(z), 3)),
                    np.full(len(z), fold),
                )
            )

        for k, lab in enumerate(labs):
            active = np.flatnonzero(lab)
            zz = s[t[:, active]]
            # Carry residual spillover into the unedited region. Use the corresponding targeted edit for each active region.
            n = np.linalg.norm(zz, axis=3)
            z = np.take_along_axis(zz, n.argmax(axis=1)[:, None, :, None], axis=1)[:, 0]
            for j in active:
                z[:, j] = s[t[:, j], j]
            append(z, k, lab)
        append(d["unmask"][sel], 4, y)
        ben = d["ben"].reshape(1505, 7, 3, 20)
        assert (d["ib"].reshape(1505, 7) == np.arange(1505)[:, None]).all()
        # stress single edits with 7 matched, attenuated full-image perturbations
        drift = ben[p] - d["clean"][p, None]
        u = s[:, None] + drift * rng.uniform(0.15, 0.85, (len(s), 7, 1, 1))
        append(u.reshape(-1, 3, 20), 5, np.repeat(y, 7, axis=0))
    print("same", n_same)
    return dict(zip(("z", "k", "y", "fold"), [np.concatenate(q) for q in zip(*parts)]))


def fitdist(x):
    m = x.mean(0)
    c = np.cov(x, rowvar=False)
    c = 0.90 * c + 0.10 * np.diag(np.maximum(np.diag(c), 0.02))
    return m, np.linalg.inv(c), np.linalg.slogdet(c)[1]


def back(z):
    return np.abs(
        np.einsum("nok,okc->noc", z, book["basis"], optimize=False) * book["scale"]
    ).reshape(-1, 192)


def main(d, models):
    def save(key, mask, cols=slice(None)):
        for suffix, val in zip("mpd", fitdist(t[mask][:, cols])):
            params[key + suffix] = val

    ds = proxy(d)
    z, k, y, f = [ds[j] for j in ("z", "k", "y", "fold")]
    for name, code in [("mask", 6), ("clean", 7), ("ben", 8)]:
        arr = d[name]
        idx = d["ix"] if code == 6 else d["ib"] if code == 8 else np.arange(1505)
        z = np.vstack([z, arr])
        y = np.vstack([y, d["labels"] if code == 6 else np.zeros((len(arr), 3), bool)])
        f = np.r_[f, d["fold"][idx]]
        k = np.r_[k, np.full(len(arr), code)]
    x = back(z)
    N = len(k)
    t = np.arcsinh(z / 0.45).reshape(N, 60)
    B = []
    G = []
    S = []
    V = []
    T = []
    for seed in range(20261119, 20261124):
        h = load_npz(models / f"model_{seed}.npz")
        base, _, g, s, v = run(x, h)
        B.append(base)
        G.append(g)
        S.append(s - h["th_organ"])
        V.append(v)
        T.append(np.linalg.norm(x.reshape(-1, 3, 64), axis=2) > h["tau"])
    B, G, S, V, T = map(np.array, (B, G, S, V, T))
    th = h["thco"]
    jo = np.empty((N, 4))
    co = np.empty((N, 3, 3))
    for i in [0, 1, 2, 3, 4, -1]:
        tr = f != i
        params = {}
        for j in range(6):
            save(str(j), tr & (k == j))
        for o in range(3):
            for u in range(3):
                if o == u:
                    continue
                for a, q in enumerate(
                    [
                        (k < 4) & y[:, o] & y[:, u],
                        (k >= 4) & (k <= 6) & ~y[:, o] & y[:, u],
                    ]
                ):
                    key = f"{u}{o}{a}"
                    save(key, tr & q)
                    save(key + "r", tr & q, np.arange(60) // 20 != o)
        if i >= 0:
            jo[~tr], co[~tr] = calc(t[~tr], params)
    P, a, r, j, ix, v = score(B, G, S, V, T, jo, co, th)

    gain = (k[r] < 4) & exact(P[a, r], y[r]) & ~exact(B[a, r], y[r]) & G[a, r]
    cuts = []
    for u in range(4):
        sel = gain & (ix == u)
        mins = np.full(5 * N, np.inf)
        np.minimum.at(mins, a[sel] * N + r[sel], v[sel])
        cuts.append(float(np.quantile(mins[np.isfinite(mins)], 0.025, method="lower")))
    params.update(th=th, cut=np.array(cuts))
    ref = params
    H = B.copy()
    sel = v >= ref["cut"][ix]
    H[a[sel], r[sel], j[sel]] = True
    a, r, j = np.where((H & ~B) & (B.sum(2) == 1)[:, :, None] & G[:, :, None])
    u = B[a, r].argmax(1)
    cond = co[r, u, j]
    margin = V[a, r, j] - th[j]
    train = (k[r] < 4) & y[r, u] & y[r, j]
    out = {"pool": np.quantile(np.array([cond[train], margin[train]]), 0.05, axis=1)}

    with (models / "fit.npz").open("xb") as file:
        np.savez(file, **params)
    with (models / "cal.npz").open("xb") as file:
        np.savez(file, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("signed")
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    main(load_npz(args.signed), args.models)

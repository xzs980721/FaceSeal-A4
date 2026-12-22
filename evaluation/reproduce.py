"""Recompute paper metrics from paired blind-channel caches."""

import argparse, json
from pathlib import Path
import numpy as np
import faceseal.verifier as v


def predict(data, seed, packet=None):
    x, g = data["codes"], data["logits"]
    if packet is not None:
        g = np.where(packet, 40.0, -40.0)
    regions, image, accepted = v.verify(
        x, g, "legacy240" if packet is not None else "crc16", seed
    )
    h = v.load_npz(v.WEIGHTS / f"model_{seed}.npz")
    scores = v.run(v.cell_delta(v.packet_from_logits(g), x, v.book), h)[3].max(1)
    return regions, image, accepted, scores


def single(d, seed, exact=False, primary=False):
    r, i, _, score = predict(d, seed, d["packet"] if exact else None)
    if primary:
        pk = d["packet"] if exact else v.packet_from_logits(d["logits"])
        r = v.run(
            v.cell_delta(pk, d["codes"], v.book),
            v.load_npz(v.WEIGHTS / f"model_{seed}.npz"),
        )[0]
    y = d["target"].astype(bool)
    edit = y.any(1)
    ben = d["benign"].astype(bool)
    clean = ~(edit | ben)
    assert (edit.sum(), ben.sum(), clean.sum()) == (284, 2016, 288)
    ok = (r == y).all(1)
    groups = [*y.T, ben, clean]
    avg = lambda groups: 100 * np.mean([ok[k].mean() for k in groups])
    s = score[edit, None] - score[~edit]
    stats = dict(
        exact=int(ok[edit].sum()),
        uFP=int((~ok[clean]).sum()),
        bFP=int((~ok[ben]).sum()),
        BA4=avg(groups[:4]),
        BA5=avg(groups),
        imageBA=50 * (i[edit].mean() + 1 - i[~edit].mean()),
        imageF1=200 * i[edit].sum() / (edit.sum() + i.sum()),
        AUC=100 * ((s > 0).mean() + 0.5 * (s == 0).mean()),
    )
    if "approved" in d:
        stats["approvedBA4"] = avg([k & d["approved"] for k in y.T] + [ben])
    return stats


def multi(d, seed):
    r, _, a, _ = predict(d, seed)
    y = d["target"].astype(bool)
    n = y.sum(1)
    m = n >= 2
    assert [(n == j).sum() for j in range(1, 4)] == [561, 561, 187]
    ok = (r == y).all(1)
    return dict(
        single=100 * ok[n == 1].mean(),
        dual=100 * ok[n == 2].mean(),
        triple=100 * ok[n == 3].mean(),
        multi=100 * ok[m].mean(),
        recall=100 * (r[m] & y[m]).sum() / y[m].sum(),
        extra=100 * (r[m] & ~y[m]).any(1).mean(),
        coverage=100 * a[m].mean(),
        e2e=100 * (ok[m] & a[m]).mean(),
    )


def history(d, seed):
    hits = []
    for i in range(2):
        for j in range(2):
            r = v.verify(d["codes"][i::2], d["logits"][j::2], "legacy240", seed)[0]
            hits.append((r == (d["target"] & (j == 0))).all(1))
    return dict(both=int((hits[0] & hits[3]).sum()), four=int(np.all(hits, 0).sum()))


def run(folder, seed):
    read = lambda name: v.load_npz(folder / (name + ".npz"))
    d = read("single")
    result = dict(blind=single(d, seed), exact_packet=single(d, seed, True))
    if (folder / "wan.npz").exists():
        w = read("wan")
        y = w["target"].astype(bool)
        r = predict(w, seed)[0]
        assert len(y) == 200
        result["wan"] = dict(
            exact=int((r == y).all(1).sum()), extra=int((r & ~y).any(1).sum())
        )
    if (folder / "switch.npz").exists():
        result["switch"] = history(read("switch"), seed)
    if (folder / "multi.npz").exists():
        result["multi"] = multi(read("multi"), seed)
    result["primary_only"] = single(d, seed, primary=True)
    for file in sorted(folder.glob("rob*.npz")):
        obs = read(file.stem)
        y = obs["target"].astype(bool)
        r, _, accepted, _ = predict(obs, seed)
        correct = (y == r).all(1)
        groups = [*y.T, ~y.any(1)]
        assert [int(x.sum()) for x in groups] == [32, 32, 32, 96]
        ba = lambda ok: 100 * np.mean([ok[x].mean() for x in groups])
        result[file.stem] = dict(
            BA4=ba(correct),
            coverage=100 * accepted.mean(),
            e2eBA4=ba(correct & accepted),
            acceptedErrors=int((~correct & accepted).sum()),
        )
    for file in sorted(folder.glob("local_*.npz")):
        r = predict(read(file.stem), seed)[0]
        assert len(r) == 284
        result[file.stem] = dict(clear=100 * (~r.any(1)).mean())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            {
                seed: run(a.folder, seed)
                for seed in range(20261119, 20261124 if a.all else 20261120)
            },
            indent=2,
        )
    )

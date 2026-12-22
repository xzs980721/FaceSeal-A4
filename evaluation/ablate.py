"""Four primary-head comparator variants under common calibration budgets."""

import argparse
from pathlib import Path
import numpy as np
from training.train import train_comparator, cfg, ops
from faceseal.verifier import (
    load_npz,
    book,
    latent,
    decode_labels,
    encode_codes,
    packet_from_logits,
    cell_delta,
    matrix_scores,
)


def compute_delta(mode, pkt, cur, book):
    if mode == "CELL":
        return cell_delta(pkt, cur, book)
    elif mode == "SINGLE_CENTER":
        ref = book["centers"][np.arange(60)[None], decode_labels(pkt)]
        diff = (latent(cur, book) - ref).reshape(-1, 3, 20)
        return np.abs(
            np.einsum("nok,okc->noc", diff, book["basis"]) * book["scale"]
        ).reshape(-1, 192)
    elif mode == "SYMMETRIC_CENTER":
        ref = book["centers"][np.arange(60)[None], decode_labels(pkt)]
        cur_pkt = encode_codes(cur, book)
        cur_q = book["centers"][np.arange(60)[None], decode_labels(cur_pkt)]
        diff = (cur_q - ref).reshape(-1, 3, 20)
        return np.abs(
            np.einsum("nok,okc->noc", diff, book["basis"]) * book["scale"]
        ).reshape(-1, 192)
    elif mode == "PCA_COORD_CENTER":
        # Reviewer A M1 baseline: coordinate-wise |v - c| in 20-D PCA axes without U^T * scale back-projection
        ref = book["centers"][np.arange(60)[None], decode_labels(pkt)]
        return np.abs(latent(cur, book) - ref).astype(np.float32)  # (N, 60)
    else:
        raise ValueError(mode)


MODES = ["CELL", "SINGLE_CENTER", "PCA_COORD_CENTER", "SYMMETRIC_CENTER"]


def cutoff(cal, s):
    a, b = s[cal["clean"]], s[cal["benign"]]
    if not len(a) or not len(b):
        raise ValueError("CAL needs both strata")
    return np.maximum(np.sort(a, 0)[-min(2, len(a))], np.sort(b, 0)[-min(14, len(b))])


def metrics(test, r):
    y = test["target"].astype(bool)
    ok = (y == r).all(1)
    groups = [*y.T, test["benign"], test["clean"]]
    if not all(mask.any() for mask in groups):
        raise ValueError("Missing evaluation stratum")
    scores = [ok[mask].mean() * 100 for mask in groups]
    return dict(
        BA4=np.mean(scores[:4]),
        BA5=np.mean(scores),
        exact=int(ok[y.any(1)].sum()),
        uFP=int((~ok & groups[-1]).sum()),
        bFP=int((~ok & groups[-2]).sum()),
    )


def split(folder):
    fit, cal, test = [load_npz(folder / (n + ".npz")) for n in ("fit", "CAL", "single")]
    sets = [set(d["pid"]) for d in (fit, cal, test)]
    if sum(map(len, sets)) != len(set.union(*sets)):
        raise ValueError("identity leakage")
    return fit, cal, test


def fit_arm(mode, fit, cal, test, seed, steps=260):
    st = fit["clean"]
    pk = encode_codes(fit["codes"][fit["ref"]], book)
    cur = fit["codes"][fit["cur"]].copy()
    pk[st] = packet_from_logits(fit["wm_logits"])
    cur[st] = fit["wm_codes"]
    x = compute_delta(mode, pk, cur, book)
    h = train_comparator(
        x,
        fit["target"] @ np.arange(1, 4),
        fit["op"],
        ops + ["wm_clean"],
        dict(cfg, steps=steps),
        seed,
    )

    def score(d):
        return matrix_scores(
            compute_delta(mode, packet_from_logits(d["logits"]), d["codes"], book), h
        )

    return score(test) > cutoff(cal, score(cal))


def save(out, name, test, r):
    import json

    with (out / (name + ".npz")).open("xb") as stream:
        np.savez(
            stream, key=test["key"], pid=test["pid"], target=test["target"], regions=r
        )
    print(name, json.dumps(metrics(test, r)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=260)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    data = split(a.folder)
    a.out.mkdir(parents=True, exist_ok=False)
    for seed in range(20261119, 20261124 if a.all else 20261120):
        for mode in MODES:
            save(a.out, f"{mode}_{seed}", data[-1], fit_arm(mode, *data, seed, a.steps))

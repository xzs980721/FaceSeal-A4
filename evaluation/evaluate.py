"""Evaluate raw and end-to-end exact sets on user-provided binary targets."""

import argparse
import numpy as np
from faceseal.verifier import load_npz

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("decisions")
    parser.add_argument("targets", help="N x 3 binary .npy, eyes/nose/mouth")
    args = parser.parse_args()
    d = load_npz(args.decisions)
    y = np.load(args.targets, allow_pickle=False)
    if y.shape != d["regions"].shape or not np.isin(y, [0, 1]).all() or not len(y):
        raise ValueError("invalid targets")
    ok = (y == d["regions"]).all(1)
    print(
        "queries",
        len(y),
        "raw exact",
        ok.mean(),
        "coverage",
        d["accepted"].mean(),
        "end-to-end exact",
        (ok & d["accepted"]).mean(),
    )

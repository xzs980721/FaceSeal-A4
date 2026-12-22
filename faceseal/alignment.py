"""Optional RGA-4 on cached spatial candidates, retaining original logits."""

import argparse
import numpy as np
from faceseal.verifier import load_npz, coord, packet_from_logits, verify


def select(candidates, logits):
    pk = packet_from_logits(logits)
    if candidates.shape != (4, len(pk), 192):
        raise ValueError("original, inverse shift, rotation and crop required")
    residuals = np.stack([coord(pk, x) for x in candidates])
    norms = np.log1p(np.linalg.norm(residuals, axis=-1))
    costs = np.sort(norms, axis=-1)[:, :, :2].sum(-1)
    idx = np.arange(len(pk))
    best = costs.argmin(0)
    allow = (costs[best, idx] < 0.8 * costs[0]) & (
        (norms[best, idx] < norms[0]).sum(-1) >= 2
    )
    chosen = np.where(allow, best, 0)
    return candidates[chosen, idx], chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--profile", required=True, choices=["crc16", "legacy240"])
    a = parser.parse_args()
    d = load_npz(a.input)
    codes, chosen = select(d["candidates"], d["logits"])
    r, i, k = verify(codes, d["logits"], a.profile)
    with open(a.output, "xb") as f:
        np.savez(f, regions=r, image=i, accepted=k, chosen=chosen)

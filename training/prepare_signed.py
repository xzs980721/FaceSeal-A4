"""Build signed FIT residuals for the conditional and joint Gaussian models."""

import argparse
from faceseal.verifier import coord, load_npz, packet_from_logits, np


def prepare(d, unmasked):
    y = d["target"]
    st = d["op"] == "wm_clean"
    ed = y.any(1)
    ben = ~st & ~ed
    ids = d["pid"][st]
    if len(set(ids)) != 1505 or unmasked.shape != (ed.sum(), 192):
        raise ValueError("FIT rows out of order or missing")
    positions = {name: i for i, name in enumerate(ids)}
    ix = np.array([positions[name] for name in d["pid"]])
    a, b = ix[ed], ix[ben]
    if not np.array_equal(b, np.repeat(np.arange(1505), 7)):
        raise ValueError("Expected seven matched transforms per identity")
    clean = d["wm_codes"]
    shift = clean - d["codes"][d["ref"][st]]
    pk = packet_from_logits(d["wm_logits"])

    def delta(c, k):
        return coord(pk[k], c + shift[k])

    return dict(
        clean=coord(pk, clean),
        mask=delta(d["codes"][d["cur"][ed]], a),
        unmask=delta(unmasked, a),
        ben=delta(d["codes"][d["cur"][ben]], b),
        ix=a,
        ib=b,
        fold=d["fold"][st],
        labels=y[ed],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fit")
    p.add_argument("unmasked")
    p.add_argument("output")
    args = p.parse_args()
    data = prepare(load_npz(args.fit), np.load(args.unmasked, allow_pickle=False))
    with open(args.output, "xb") as f:
        np.savez(f, **data)

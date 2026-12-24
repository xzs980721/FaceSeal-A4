import sys
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("multi")
from faceseal.verifier import *

d = np.load(parser.parse_args().multi)
l = d["logits"]
c = d["codes"]
y = d["target"]
h = load_npz(WEIGHTS / "model_20261119.npz")
pk = packet_from_logits(l)
x = cell_delta(pk, c, book)
b, o, g, s, v = run(x, h)
z = coord(pk, c)
j, cc = calc(np.arcsinh(z / 0.45).reshape(-1, 60), params)
a, i, _ = verify(c, l)
for u in (2, 1, 0):
    for r in (1, 2, 0):
        if u == r:
            continue
        for k in [1, 2]:
            w = np.flatnonzero(
                g
                & b[:, u]
                & (b.sum(1) == 1)
                & o[:, r]
                & (o.sum(1) == 2)
                & (y.sum(1) == k)
                & y[:, u]
                & (a == y).all(1)
            )
            for t in w[:1]:
                m = order(o[t : t + 1])[0]
                print(
                    u,
                    r,
                    t,
                    y[t],
                    j[t, m],
                    cc[t, u, r],
                    (j[t, m] + cc[t, u, r]) / 2,
                    params["cut"][m],
                    v[t, r] - params["th"][r],
                    np.linalg.norm(x[t].reshape(3, 64)[r]),
                )

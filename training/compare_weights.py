import argparse
from pathlib import Path
import numpy as np
from faceseal.verifier import WEIGHTS, load_npz

p = argparse.ArgumentParser()
p.add_argument("folder", type=Path)
a = p.parse_args()
files = sorted(a.folder.glob("*.npz"))
if not files:
    raise ValueError("No parameter archives")
for f in files:
    x, y = load_npz(f), load_npz(WEIGHTS / f.name)
    if set(x) != set(y):
        raise ValueError(f.name)
    for k in x:
        np.testing.assert_allclose(x[k], y[k], atol=1e-10, rtol=1e-9)
    print(f.name, "max absolute error", max(np.max(abs(x[k] - y[k])) for k in x))

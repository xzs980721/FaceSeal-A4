import numpy as np
from verifier import release, verify

codes = np.random.default_rng(7).normal(size=(4, 192))
logits = release(codes) * 40.0 - 20.0
logits[-1, -1] *= -1
with open("demo.npz", "xb") as stream:
    np.savez(stream, codes=codes, logits=logits)
print("accepted", verify(codes, logits)[2])

"""Run the frozen model on synthetic descriptors and idealized logits."""
from pathlib import Path
import numpy as np
from faceseal.verifier import release, verify

def main():
    codes = np.random.default_rng(7).normal(size=(4, 192))
    logits = release(codes) * 40.0 - 20.0
    logits[-1, -1] *= -1
    regions, alarms, accepted = verify(codes, logits)
    if accepted.tolist() != [True, True, True, False]:
        raise RuntimeError("Unexpected checksum behavior")
    for i, ok in enumerate(accepted):
        status = "abstain" if not ok else ("edited" if alarms[i] else "clear")
        print(f"sample {i + 1}  {status}")
    print("accepted 3/4")

if __name__ == "__main__":
    main()

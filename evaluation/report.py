"""Write result tables and paired, identity-aware comparisons."""

import argparse, csv, json, math
from pathlib import Path
import numpy as np
from faceseal.verifier import verify, load_npz


def flip(diff):
    from collections import Counter

    # exact sign-flip distribution of the sum of integer identity contrasts
    dist = Counter({0: 1})
    for v in map(int, diff):
        if not v:
            continue
        nxt = Counter()
        for x, count in dist.items():
            nxt[x + v] += count
            nxt[x - v] += count
        dist = nxt
    return sum(n for x, n in dist.items() if abs(x) >= abs(sum(diff))) / sum(
        dist.values()
    )


def compare(a, b, reps=20000):
    if (
        len(set(a["key"])) != len(a["key"])
        or len(set(b["key"])) != len(b["key"])
        or set(a["key"]) != set(b["key"])
    ):
        raise ValueError("query mismatch")
    lookup = {key: i for i, key in enumerate(b["key"])}
    ix = np.array([lookup[k] for k in a["key"]])
    for k in ("pid", "target"):
        if not np.array_equal(a[k], b[k][ix]):
            raise ValueError(k + " mismatch")
    y = a["target"].astype(bool)
    x = a["regions"].astype(bool)
    z = b["regions"][ix].astype(bool)
    if x.shape != y.shape or z.shape != y.shape:
        raise ValueError("shape")
    rng = np.random.default_rng(20261221)
    outcomes = []
    for label, mask, u, v, den in [
        ("edited_exact", y.any(1), (x == y).all(1), (z == y).all(1), np.ones(len(y))),
        ("recall", y.any(1), (x & y).sum(1), (z & y).sum(1), y.sum(1)),
        ("extra", y.any(1), (x & ~y).any(1), (z & ~y).any(1), np.ones(len(y))),
        ("control_fp", ~y.any(1), x.any(1), z.any(1), np.ones(len(y))),
    ]:
        if not mask.any():
            continue
        ids, index = np.unique(a["pid"][mask], return_inverse=True)
        delta = u[mask].astype(int) - v[mask].astype(int)
        d = np.bincount(index, delta).astype(int)
        w = np.bincount(index, den[mask])
        vals = []
        for start in range(0, reps, 256):
            j = rng.integers(0, len(ids), (min(reps - start, 256), len(ids)))
            vals.extend(100 * d[j].sum(1) / w[j].sum(1))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        mcn = None
        if len(ids) == mask.sum() and label != "recall":
            wins = int((delta > 0).sum())
            losses = int((delta < 0).sum())
            n = wins + losses
            mcn = min(
                1.0,
                2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / (2**n),
            )
        outcomes.append(
            dict(
                metric=label,
                identities=len(ids),
                denominator=int(w.sum()),
                delta_pp=100 * d.sum() / w.sum(),
                low=lo,
                high=hi,
                p=flip(d),
                mcnemar=mcn,
            )
        )
    adj = 0.0
    for i, row in enumerate(sorted(outcomes, key=lambda r: r["p"])):
        adj = max(adj, min(1.0, row["p"] * (len(outcomes) - i)))
        row["holm"] = adj
    return outcomes


def tables(data, out):
    out.mkdir(parents=True, exist_ok=False)
    # Short, independently includable LaTeX tables for each experiment.
    for group, metrics in next(iter(data.values())).items():
        if not group.replace("_", "").isalnum():
            raise ValueError("invalid group")
        buf = [
            r"\begin{tabular}{lrr}\hline",
            r"Metric & First seed & Mean $\pm$ SD\\\hline",
        ]
        for key in metrics:
            values = [r[group][key] for r in data.values()]
            spread = (
                (r" $\pm$ " + format(np.std(values, ddof=1), ".2f"))
                if len(values) > 1
                else ""
            )
            buf.append(
                key.replace("_", r"\_")
                + f" & {values[0]:.2f} & {np.mean(values):.2f}"
                + spread
                + r"\\"
            )
        buf.append(r"\hline\end{tabular}")
        (out / ("table_" + group + ".tex")).write_text("\n".join(buf), encoding="utf8")
    rows = []
    for group, metrics in next(iter(data.values())).items():
        for key in metrics:
            values = [r[group][key] for r in data.values()]
            rows.append(
                [
                    group,
                    key,
                    values[0],
                    np.mean(values),
                    np.std(values, ddof=1) if len(values) > 1 else None,
                ]
            )
    with (out / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "metric", "first_seed", "mean", "sd"])
        writer.writerows(rows)
    for name, sep, end in [("md", " | ", ""), ("tex", " & ", r"\\")]:
        tex = name == "tex"
        lines = [
            r"\begin{tabular}{llrrr}\hline" if tex else "",
            sep.join(["Group", "Metric", "First", "Mean", "SD"]) + end,
            r"\hline" if tex else "---|---|---:|---:|---:",
        ]
        for g, k, *vs in rows:
            if tex:
                g, k = [v.replace("_", r"\_") for v in (g, k)]
            lines.append(
                sep.join([g, k] + ["--" if v is None else f"{v:.2f}" for v in vs]) + end
            )
        if tex:
            lines.append(r"\hline\end{tabular}")
        (out / ("results." + name)).write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("tables", "paired", "predict"):
        q = sub.add_parser(name)
        q.add_argument("source", type=Path)
        q.add_argument("other", type=Path)
    a = p.parse_args()
    if a.cmd == "tables":
        tables(json.loads(a.source.read_text(encoding="utf-8-sig")), a.other)
    elif a.cmd == "paired":
        print(json.dumps(compare(load_npz(a.source), load_npz(a.other)), indent=2))
    else:
        d = load_npz(a.source)
        r = verify(d["codes"], d["logits"], "legacy240")[0]
        with a.other.open("xb") as stream:
            np.savez(stream, key=d["key"], pid=d["pid"], target=d["target"], regions=r)

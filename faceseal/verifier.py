"""Frozen NumPy packet/comparison adapter; image inference uses explicit callbacks."""

from __future__ import annotations

from pathlib import Path
import binascii

import numpy as np

ORGANS = ("eyes", "nose", "mouth")


def load_npz(path):
    with np.load(Path(path), allow_pickle=False) as source:
        return {key: source[key].copy() for key in source.files}


def finite_codes(codes):
    codes = np.asarray(codes, dtype=np.float64)
    if codes.ndim != 2 or codes.shape[1] != 192 or not np.isfinite(codes).all():
        raise ValueError("finite Nx192 independently extracted codes required")
    return codes


def latent(codes, book):
    values = (finite_codes(codes).reshape(-1, 3, 64) - book["mean"]) / book["scale"]
    return np.einsum("noc,okc->nok", values, book["basis"], optimize=False).reshape(
        -1, 60
    )


def encode_codes(codes, book):
    """Nearest-center Q4; most-significant Gray bit first; last 16 bits are zero."""
    values = latent(codes, book)
    labels = np.abs(values[:, :, None] - book["centers"][None]).argmin(2)
    gray = labels ^ (labels >> 1)
    bits = ((gray[:, :, None] >> np.array([3, 2, 1, 0])) & 1).astype(np.uint8)
    return np.concatenate(
        (bits.reshape(-1, 240), np.zeros((len(values), 16), np.uint8)), 1
    )


def validate_packet(packet):
    packet = np.asarray(packet)
    if packet.ndim != 2 or packet.shape[1] != 256 or not np.isin(packet, [0, 1]).all():
        raise ValueError("binary Nx256 packet required")
    return packet.astype(np.uint8)


def decode_labels(packet):
    gray = validate_packet(packet)[:, :240].reshape(-1, 60, 4)
    # Independent inverse: integer Gray-to-binary shifts, rather than cumulative XOR.
    value = (gray * np.array([8, 4, 2, 1], np.uint8)).sum(2).astype(np.uint8)
    value ^= value >> 1
    value ^= value >> 2
    return value


def packet_from_logits(logits):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 256 or not np.isfinite(logits).all():
        raise ValueError(
            "finite Nx256 payload logits required; exclude presence channel"
        )
    return (logits > 0).astype(np.uint8)


def cell_delta(packet, current_codes, book):
    centers = np.asarray(book["centers"], dtype=np.float64)
    if (
        centers.shape != (60, 16)
        or not np.isfinite(centers).all()
        or np.any(np.diff(centers, axis=1) <= 0)
    ):
        raise ValueError("strictly increasing finite 60x16 Q4 centers required")
    labels = decode_labels(packet)
    values = latent(current_codes, book)
    if len(labels) != len(values):
        raise ValueError("packet/current row mismatch")
    edges = (centers[:, :-1] + centers[:, 1:]) * 0.5
    intervals = np.concatenate(
        (np.full((60, 1), -np.inf), edges, np.full((60, 1), np.inf)), 1
    )
    lo = intervals[np.arange(60)[None], labels]
    hi = intervals[np.arange(60)[None], labels + 1]
    difference = values - np.minimum(np.maximum(values, lo), hi)
    # Match the frozen encoder's exact tie/rounding policy at a cell midpoint.
    same = np.abs(values[:, :, None] - centers[None]).argmin(2) == labels
    difference[same] = 0.0
    mapped = np.einsum(
        "nok,okc->noc", difference.reshape(-1, 3, 20), book["basis"], optimize=False
    )
    result = np.abs((mapped * book["scale"]).reshape(-1, 192))
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite CELL difference")
    return result


def project_raw(raw_features, models_dir):
    """Replay cached frozen-VAE descriptors; no feature extraction or fitting."""
    result = []
    for organ in ORGANS:
        stats = load_npz(Path(models_dir) / (organ + "_stats.npz"))
        head = load_npz(Path(models_dir) / (organ + "_projector.npz"))
        source = (
            ((np.asarray(raw_features[organ], float) - stats["center"]) / stats["std"])
            @ stats["basis"]
        ) / stats["scale"]
        result.append(
            np.einsum("ij,kj->ik", source, head["projection"], optimize=False)
        )
    return finite_codes(np.concatenate(result, 1))


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
book = load_npz(WEIGHTS / "book.npz")


def matrix_scores(difference, head):
    x = (difference - head["mean"]) / head["std"]
    hidden = x @ head["hidden_weight"].astype(float).T + head["hidden_bias"]
    hidden = hidden / (1.0 + np.exp(-np.clip(hidden, -700.0, 700.0)))
    return hidden @ head["weight"].astype(float).T + head["bias"]


def scores_with_canonical_zero(difference, head):
    difference = np.asarray(difference, dtype=np.float64)
    if (
        difference.ndim != 2
        or difference.shape[1] != 192
        or not np.isfinite(difference).all()
    ):
        raise ValueError("finite Nx192 CELL differences required")
    scores = matrix_scores(difference, head)
    zero = np.all(difference == 0, axis=1)
    origin = matrix_scores(np.zeros((1, 192), dtype=np.float64), head)[0]
    scores[zero] = origin
    if not np.isfinite(scores).all():
        raise FloatingPointError("nonfinite scores")
    return scores, zero, origin


def run(x, h):
    s = scores_with_canonical_zero(x, h)[0]
    f = s > h["th_organ"]
    g = s.max(1) > h["th_img"][0]
    z = (np.log1p(x.astype(np.float32)) - h["mu"]) / h["sd"]
    u = z @ h["0.weight"].T + h["0.bias"]
    v = (u / (1 + np.exp(-np.clip(u, -75, 75)))) @ h["2.weight"].T + h["2.bias"]
    b = (v > h["thco"]) & (np.linalg.norm(x.reshape(-1, 3, 64), axis=2) > h["tau"])
    out = f | (b & (g & (f.any(1) | (b.sum(1) >= 2)))[:, None])
    assert (
        np.isfinite(v).all()
        and np.isfinite(s).all()
        and not ((out != f).any(1) & ~g).any()
    )
    return f, out, g, s, v


def accept(logits, tau, profile):
    confidence = np.mean(np.abs(logits), axis=1) >= float(np.ravel(tau)[0])
    if profile == "legacy240":
        return confidence
    if profile == "crc16":
        import binascii

        raw = np.packbits(logits > 0, axis=1)
        valid = np.array(
            [
                binascii.crc_hqx(row[:30].tobytes(), 65535)
                == int.from_bytes(row[30:].tobytes(), "big")
                for row in raw
            ]
        )
        return confidence & valid
    return np.zeros(len(logits), dtype=bool)


def release(codes, profile="crc16"):
    bits = encode_codes(codes, book)
    if profile == "crc16":
        for row in bits:
            crc = binascii.crc_hqx(np.packbits(row[:240]).tobytes(), 65535)
            row[240:] = np.unpackbits(
                np.frombuffer(crc.to_bytes(2, "big"), dtype=np.uint8)
            )
    elif profile != "legacy240":
        raise ValueError("unknown format")
    return bits


from scipy.special import logsumexp

labs = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], bool)


def order(b):
    idx = (b[:, None, :] == labs[None, :, :]).all(2)
    return np.where(idx.any(1), idx.argmax(1), -1)


def ll(x, m, p, d):
    r = x - m
    return -0.5 * (np.sum((r @ p) * r, axis=1) + d)


def coord(l, c):
    v = latent(c, book)
    t = book["centers"]
    e = (t[:, :-1] + t[:, 1:]) * 0.5
    L = np.column_stack([np.full(60, -np.inf), e, np.full(60, np.inf)])
    y = decode_labels(l)
    z = v - np.clip(v, L[np.arange(60), y], L[np.arange(60), y + 1])
    return z.reshape(-1, 3, 20)


def calc(t, params):
    def lk(key, cols=slice(None)):
        return ll(t[:, cols], *(params[key + s] for s in "mpd"))

    L = np.column_stack([lk(str(i)) for i in range(6)])
    J = L[:, :4] - logsumexp(L[:, 4:], axis=1)[:, None] + np.log(2)
    C = np.full((len(t), 3, 3), np.nan)
    for o in range(3):
        for u in range(3):
            if o == u:
                continue

            def cond(a):
                key = f"{u}{o}{a}"
                return lk(key) - lk(key + "r", np.arange(60) // 20 != o)

            C[:, u, o] = cond(0) - cond(1)
    return J, C


def score(B, G, S, V, T, J, C, th):
    c = (V > th) & T
    P = B | (c & (B.any(2) | (c.sum(2) >= 2))[:, :, None])
    a, r, j = np.where(P & ~B)
    ix = order(P[a, r])
    assert (ix >= 0).all()
    m = np.where(
        B[a, r].any(1)[:, None], np.where(B[a, r], S[a, r], -np.inf), V[a, r] - th
    )
    m[np.arange(len(j)), j] = -np.inf
    main = m.argmax(1)
    return P, a, r, j, ix, 0.5 * (J[r, ix] + C[r, main, j])


params = load_npz(WEIGHTS / "fit.npz")
pool = load_npz(WEIGHTS / "cal.npz")["pool"]


def refine(b, g, s, v, x, z, h):
    """Filter additions on the proposed union, then test recovery on survivors."""
    J, cc = calc(np.arcsinh(z / 0.45).reshape(-1, 60), params)
    norms = np.linalg.norm(x.reshape(-1, 3, 64), axis=2)
    _, _, r, j, ix, val = score(
        b[None],
        g[None],
        (s - h["th_organ"])[None],
        v[None],
        (norms > h["tau"])[None],
        J,
        cc,
        params["th"],
    )
    good = val >= params["cut"][ix]
    H = b.copy()
    H[r[good], j[good]] = True
    out = np.where(g[:, None], H, b)
    w = np.flatnonzero((H & ~out).any(1) & (H.sum(1) >= 2))
    q = H[w]
    valid = q[:, :, None] & q[:, None, :] & ~np.eye(3, dtype=bool)
    support = np.where(q, np.where(valid, cc[w], -np.inf).max(1), np.inf).min(1)
    recover = w[(J[w, order(q)] > 0) & (support > 0)]
    out[recover] = H[recover]
    i, j = np.where((out & ~b) & (g & (b.sum(1) == 1))[:, None])
    drop = (cc[i, b[i].argmax(1), j] < pool[0]) & (v[i, j] - params["th"][j] < pool[1])
    out[i[drop], j[drop]] = False
    image = g.copy()
    image[recover] = True
    return out, image


def verify(codes, logits, profile="crc16", seed=20261119):
    """Return raw region flags, raw image flags, and acceptance mask."""
    if seed not in range(20261119, 20261124):
        raise ValueError("unknown seed")
    h = load_npz(WEIGHTS / f"model_{seed}.npz")
    logits = np.asarray(logits)
    pk = packet_from_logits(logits)
    x = cell_delta(pk, codes, book)
    b, out, image, s, v = run(x, h)
    out, image = refine(b, image, s, v, x, coord(pk, codes), h)

    return out, image, accept(logits, h["tau_g"], profile)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=["legacy240", "crc16"], required=True)
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()
    data = load_npz(args.input)
    regions, image, accepted = verify(
        data["codes"], data["logits"], args.profile, args.seed
    )
    with args.output.open("xb") as stream:
        np.savez(stream, regions=regions, image=image, accepted=accepted)

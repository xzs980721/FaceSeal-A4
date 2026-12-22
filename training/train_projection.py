import argparse
from pathlib import Path
from training.train import np, torch, F, sample_weights, load_npz

SEED = 20261119
CONFIG = {
    "source_width": 128,
    "code_width": 64,
    "warm_start_steps": 260,
    "training_steps": 260,
    "head_lr": 0.01,
    "projection_lr": 0.005,
    "weight_decay": 0.0001,
    "orthogonality_weight": 0.01,
    "gradient_clip": 1.0,
}


def pca_basis(
    fit_rows: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = fit_rows.mean(0, keepdims=True)
    std = np.maximum(fit_rows.std(0, keepdims=True), 1e-6)
    standardized = torch.from_numpy(((fit_rows - mean) / std).astype(np.float32))
    q = min(width, standardized.shape[0] - 1, standardized.shape[1])
    torch.manual_seed(SEED)
    _, _, basis = torch.pca_lowrank(standardized, q=q, center=False, niter=4)
    return mean, std, basis[:, :q].numpy()


def warm_head(x_fit, y_fit, x_eval):
    """Numerically identical to the preceding matched balanced-logistic head."""
    mean = x_fit.mean(0, keepdims=True)
    std = np.maximum(x_fit.std(0, keepdims=True), 1e-6)
    x = torch.from_numpy(((x_fit - mean) / std).astype(np.float32))
    e = torch.from_numpy(((x_eval - mean) / std).astype(np.float32))
    target = torch.from_numpy(y_fit.astype(np.float32))
    positive = float(target.sum())
    weight = torch.tensor((len(target) - positive) / max(1.0, positive))
    coef = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.Adam((coef, bias), lr=0.04, weight_decay=1e-4)
    for _ in range(260):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(
            x @ coef + bias, target, pos_weight=weight
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite classifier loss")
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        scores = (e @ coef + bias).numpy().astype(np.float64)
    if not np.isfinite(scores).all():
        raise FloatingPointError("nonfinite classifier scores")
    return scores, {
        "head_mean": mean,
        "head_std": std,
        "head_coef": coef.detach().numpy(),
        "head_bias": bias.detach().numpy(),
    }


def source_encode(features, center, std, basis, scale):
    """Single image features only. Stats are fit-local; no pair/operator input."""
    return (((features.astype(np.float64) - center) / std) @ basis) / scale


def encode_reference(source, model):
    return np.einsum(
        "ij,kj->ik", source.astype(np.float64), model["projection"], optimize=False
    )


def fit_projection(
    reference_fit, current_fit, labels_fit, target, learned, mode, warm, cfg
):
    # Common, fixed delta normalization. No data-derived normalization changes
    # after W starts moving; row normalization operates on parameters, not images.
    r = torch.from_numpy(reference_fit.astype(np.float32))
    q = torch.from_numpy(current_fit.astype(np.float32))
    width = cfg["code_width"]
    matrix = torch.eye(width, r.shape[1], requires_grad=learned)
    mean = torch.from_numpy(warm["head_mean"].astype(np.float32))
    std = torch.from_numpy(warm["head_std"].astype(np.float32))
    coef = torch.tensor(warm["head_coef"], requires_grad=True)
    bias = torch.tensor(warm["head_bias"], requires_grad=True)
    weights = torch.from_numpy(sample_weights(labels_fit, target, mode))
    y = torch.from_numpy((labels_fit == target).astype(np.float32))
    groups = [{"params": [coef, bias], "lr": cfg["head_lr"]}]
    if learned:
        groups.append({"params": [matrix], "lr": cfg["projection_lr"]})
    optimizer = torch.optim.Adam(groups, weight_decay=cfg["weight_decay"])
    logs = []
    for step in range(cfg["training_steps"]):
        optimizer.zero_grad(set_to_none=True)
        w = F.normalize(matrix, dim=1)
        delta = ((r - q) @ w.T).abs()
        logits = ((delta - mean) / std) @ coef + bias
        bce = (
            F.binary_cross_entropy_with_logits(logits, y, reduction="none") * weights
        ).sum()
        orth = ((w @ w.T - torch.eye(width)) ** 2).mean()
        loss = bce + (cfg["orthogonality_weight"] * orth if learned else 0)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [coef, bias] + ([matrix] if learned else []), cfg["gradient_clip"]
        )
        optimizer.step()
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == cfg["training_steps"]:
            logs.append(
                {
                    "step": step + 1,
                    "loss": float(loss.detach()),
                    "bce": float(bce.detach()),
                    "orthogonality": float(orth.detach()),
                }
            )
    with torch.inference_mode():
        effective = F.normalize(matrix, dim=1).numpy().astype(np.float64)
    model = {
        "projection": effective,
        "head_mean": warm["head_mean"],
        "head_std": warm["head_std"],
        "head_coef": coef.detach().numpy(),
        "head_bias": bias.detach().numpy(),
    }
    if not all(np.isfinite(v).all() for v in model.values()):
        raise FloatingPointError("nonfinite parameters")
    return model, logs


def fit_codes(ref, cur, rows, fit, labels, target, main_count, task_cfg):
    pca_fit = fit[fit < main_count]
    _, std, basis = pca_basis(np.abs(ref[pca_fit] - cur[pca_fit]), 128)
    if basis.shape[1] != 128:
        raise RuntimeError("not enough FIT rows for matched source width")
    unique = {}
    for i in fit:
        unique.setdefault(rows[i]["reference_path"], i)
    center_indices = np.asarray(list(unique.values()))
    center = ref[center_indices].astype(np.float64).mean(0, keepdims=True)
    r = source_encode(
        ref, center, std.astype(np.float64), basis.astype(np.float64), 1.0
    )
    q = source_encode(
        cur, center, std.astype(np.float64), basis.astype(np.float64), 1.0
    )
    scale = np.maximum(np.abs(r[fit] - q[fit]).std(0, keepdims=True), 1e-4)
    r, q = r / scale, q / scale
    delta = np.abs(r[:, :64] - q[:, :64]).astype(np.float32)
    _, warm = warm_head(delta[fit], labels[fit] == target, delta[:1])
    projection, history = fit_projection(
        r[fit], q[fit], labels[fit], target, True, "REGION", warm, task_cfg
    )
    rc, qc = encode_reference(r, projection), encode_reference(q, projection)
    if not (np.isfinite(rc).all() and np.isfinite(qc).all()):
        raise FloatingPointError("invalid source codes")
    stats = {
        "center": center,
        "std": std,
        "basis": basis,
        "scale": scale,
        "center_indices": center_indices,
        "pca_fit_indices": pca_fit,
        "fit_indices": fit,
    }
    return rc, qc, stats, projection, history


def fit_book(codes, fit_references):
    parts = {
        key: [] for key in ("mean", "scale", "basis", "centers", "retained_variance")
    }
    for j in range(3):
        values = np.asarray(codes[fit_references, j * 64 : (j + 1) * 64], dtype=float)
        mean = values.mean(0)
        scale = np.maximum(values.std(0), 1e-8)
        z = (values - mean) / scale
        _, s, basis = np.linalg.svd(z, full_matrices=False)
        basis = basis[:20].copy()
        pivot = np.abs(basis).argmax(1)
        basis *= np.where(basis[np.arange(20), pivot] < 0, -1.0, 1.0)[:, None]
        latent = z @ basis.T
        lo, hi = latent.min(0), latent.max(0)
        assert np.all(hi > lo), "Degenerate FIT Q4 coordinate"
        parts["mean"].append(mean)
        parts["scale"].append(scale)
        parts["basis"].append(basis)
        parts["centers"].append(
            lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 16)[None]
        )
        parts["retained_variance"].append(
            (s[:20] ** 2).sum() / max((s**2).sum(), 1e-30)
        )
    return dict(
        mean=np.stack(parts["mean"]),
        scale=np.stack(parts["scale"]),
        basis=np.stack(parts["basis"]),
        centers=np.concatenate(parts["centers"]),
        retained_variance=np.array(parts["retained_variance"]),
        widths=np.array([20, 20, 20]),
        fit_reference_indices=np.array(fit_references),
    )


def main(raw, data, out):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=False)
    ri, qi = data["ref"], data["cur"]
    rows = [dict(reference_path=i) for i in ri]
    fit = np.arange(len(rows))
    labels = data["target"] @ np.arange(1, 4)
    reference = np.empty((len(rows), 192))
    for j, o in enumerate(["eyes", "nose", "mouth"]):
        features = np.load(raw / (o + ".npy"), mmap_mode="r")
        ref, cur = [np.take(features, k, axis=0).astype(np.float32) for k in (ri, qi)]
        a, b, stats, projection, _ = fit_codes(
            ref, cur, rows, fit, labels, j + 1, 13921, CONFIG
        )
        reference[:, j * 64 : (j + 1) * 64] = a
        np.savez(
            out / (o + "_stats.npz"),
            **{k: v for k, v in stats.items() if "indices" not in k}
        )
        np.savez(out / (o + "_projector.npz"), projection=projection["projection"])
        del ref, cur
    book = fit_book(reference, np.flatnonzero(data["op"] == "wm_clean"))
    book.pop("fit_reference_indices")
    np.savez(out / "book.npz", **book)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("fit")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.raw, load_npz(args.fit), args.output)

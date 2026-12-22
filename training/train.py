import argparse, collections, math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from faceseal.verifier import (
    np,
    WEIGHTS,
    load_npz,
    book,
    cell_delta,
    encode_codes,
    packet_from_logits,
    scores_with_canonical_zero,
)

ops = "bicubic_aa_half bilinear_half brightness gaussian jpeg50 jpeg70 nearest_half".split()
cfg = dict(
    steps=260,
    lr=0.003,
    weight_decay=0.0001,
    gradient_clip=1,
    tail_fraction=0.2,
    tail_weight=0.5,
)


def benign_tail(logits, groups, fraction):
    """groups are prevalidated FIT benign operator indices, never evaluation rows."""
    per_operator = {}
    for operator, indices in groups.items():
        values = F.softplus(logits[indices])
        k = max(1, math.ceil(len(indices) * fraction))
        per_operator[operator] = torch.topk(values, k, dim=0).values.mean(0)
    if not per_operator:
        raise ValueError("empty fit benign operator groups")
    return torch.stack(list(per_operator.values())).mean(0).sum(), per_operator


def sample_weights(labels, target, mode):
    """labels: 0 benign, 1 eyes, 2 nose, 3 mouth. Sum of weights = 1."""
    positive = labels == target
    if not positive.any() or positive.all():
        raise ValueError("both classes required")
    weight = np.zeros(len(labels), np.float32)
    weight[positive] = 0.5 / positive.sum()
    if mode == "BCE":
        weight[~positive] = 0.5 / (~positive).sum()
    elif mode == "REGION":
        for label in range(4):
            if label != target:
                mask = labels == label
                if not mask.any():
                    raise ValueError("missing training stratum")
                weight[mask] = (1 / 6) / mask.sum()
    else:
        raise ValueError(mode)
    return weight


def train_comparator(
    delta_fit,
    labels_fit,
    ops_fit,
    strata_names,
    det_cfg,
    seed,
    hidden_width=None,
    equal_clean_group=False,
):
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(4)
    in_dim = delta_fit.shape[1]
    if hidden_width is None:
        # Match ~6,275 parameters for 60-D input -> hidden_width=98 (60*98+98+98*3+3 = 6275!)
        hidden_width = 32 if in_dim == 192 else 98
    mean = delta_fit.mean(0, keepdims=True)
    std = np.maximum(delta_fit.std(0, keepdims=True), 1e-6)
    x = torch.from_numpy(((delta_fit - mean) / std).astype(np.float32))
    y = torch.from_numpy(
        np.asarray([labels_fit == j + 1 for j in range(3)], np.float32).T
    )
    if equal_clean_group and "wm_clean" in strata_names:
        # Match WAM/OmniGuard training loss: 0.5 pos, 0.25 untouched wm_clean, 0.25 benign + equal tail weight
        w_np = np.zeros((len(labels_fit), 3), dtype=np.float32)
        is_c = (labels_fit == 0) & (ops_fit == "wm_clean")
        is_b = (labels_fit == 0) & (ops_fit != "wm_clean")
        for j in range(3):
            is_p = labels_fit == (j + 1)
            is_other_e = (labels_fit > 0) & (~is_p)
            w_np[is_p, j] = 0.50 / is_p.sum()
            w_np[is_other_e, j] = (1.0 / 6.0) / is_other_e.sum()
            w_np[is_c, j] = (1.0 / 6.0) / is_c.sum()
            w_np[is_b, j] = (1.0 / 6.0) / is_b.sum()
        w = torch.from_numpy(w_np)
        ben_ops = [op for op in strata_names if op != "wm_clean"]
        groups_ben = {
            op: torch.from_numpy(np.flatnonzero((labels_fit == 0) & (ops_fit == op)))
            for op in ben_ops
        }
        idx_clean = torch.from_numpy(np.flatnonzero(is_c))
    else:
        w = torch.from_numpy(
            np.stack([sample_weights(labels_fit, j + 1, "REGION") for j in range(3)], 1)
        )
        groups_ben = {
            op: torch.from_numpy(np.flatnonzero((labels_fit == 0) & (ops_fit == op)))
            for op in strata_names
        }
        idx_clean = None
    torch.manual_seed(seed)
    hidden = torch.nn.Linear(in_dim, hidden_width)
    out = torch.nn.Linear(hidden_width, 3)
    params = list(hidden.parameters()) + list(out.parameters())
    opt = torch.optim.Adam(
        params, lr=det_cfg["lr"], weight_decay=det_cfg["weight_decay"]
    )
    for _ in range(det_cfg["steps"]):
        opt.zero_grad(set_to_none=True)
        logits = out(F.silu(hidden(x)))
        bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).sum(
            0
        )
        tail_b, _ = benign_tail(logits, groups_ben, det_cfg["tail_fraction"])
        if idx_clean is not None:
            kc = max(1, math.ceil(len(idx_clean) * det_cfg["tail_fraction"]))
            tail_c = (
                torch.topk(F.softplus(logits[idx_clean]), kc, dim=0)
                .values.mean(0)
                .sum()
            )
            loss = bce.sum() + det_cfg["tail_weight"] * (0.5 * tail_b + 0.5 * tail_c)
        else:
            loss = bce.sum() + det_cfg["tail_weight"] * tail_b
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, det_cfg["gradient_clip"])
        opt.step()
    return dict(
        mean=mean,
        std=std,
        hidden_weight=hidden.weight.detach().numpy(),
        hidden_bias=hidden.bias.detach().numpy(),
        weight=out.weight.detach().numpy(),
        bias=out.bias.detach().numpy(),
    )


def synth_multi_for_subset(X_s, Y_s, pids_s, X_u, pids_u, seed=20261218):
    by = collections.defaultdict(lambda: [[], [], []])
    clean_map = {p: i for i, p in enumerate(pids_u)}
    for i, p in enumerate(pids_s):
        by[p][Y_s[i].argmax()].append(i)
    rng = np.random.default_rng(seed)
    same = [p for p in sorted(by) if all(by[p])]
    n = int(Y_s.sum(0).max())
    trip = (
        np.array([[rng.choice(b) for b in by[p]] for p in same])
        if len(same) > 0
        else np.zeros((0, 3), int)
    )
    rest = []
    for j in range(3):
        unused = np.setdiff1d(np.where(Y_s[:, j])[0], trip[:, j])
        need = n - len(same)
        if len(unused) >= need:
            rest.append(rng.permutation(unused)[:need])
        else:
            rest.append(
                np.r_[
                    rng.permutation(unused),
                    rng.choice(
                        np.where(Y_s[:, j])[0], size=need - len(unused), replace=True
                    ),
                ]
            )
    trip = np.vstack([trip, np.stack(rest, axis=1)])

    x3 = X_s.reshape(-1, 3, 64)
    u3 = X_u.reshape(-1, 3, 64)
    mix, labels = [], []
    for lab in [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]]:
        act = [j for j in range(3) if lab[j] == 1]
        z_cur = np.zeros((len(trip), 3, 64), dtype=np.float32)
        for c_j in act:
            z_cur = np.maximum(z_cur, x3[trip[:, c_j]])
        if 0 in lab:
            u_j = lab.index(0)
            a, b = act
            base = np.where(np.arange(len(trip)) % 2 == 0, trip[:, a], trip[:, b])
            cl_idx = np.array([clean_map[pids_s[i]] for i in base])
            z_cur[:, u_j, :] = np.maximum(z_cur[:, u_j, :], u3[cl_idx, u_j, :])
        mix.append(z_cur.reshape(len(trip), 192))
        labels.extend([lab] * len(trip))
    return np.concatenate(mix), np.array(labels, bool)


def train_coedit_net(
    X_s, Y_s, X_m, Y_m, X_u, X_b, hidden_dim=16, single_neg_w=6.0, seed=20261119
):
    X_tr = np.vstack([X_s, X_m, X_u, X_b])
    Y_tr = np.vstack([Y_s, Y_m, np.zeros((len(X_u) + len(X_b), 3), bool)]).astype(
        np.float32
    )
    X_feat = np.log1p(X_tr)
    mu = X_feat.mean(0, keepdims=True)
    sd = np.maximum(X_feat.std(0, keepdims=True), 1e-5)
    xt = torch.from_numpy((X_feat - mu) / sd)
    yt = torch.from_numpy(Y_tr)

    n_s, n_m, n_u = len(X_s), len(X_m), len(X_u)
    w = np.ones((len(X_tr), 3), dtype=np.float32)
    w[:n_s] = np.where(Y_s, 2.0, single_neg_w)
    w[n_s : n_s + n_m] = np.where(Y_m, 1.5, single_neg_w)
    w[n_s + n_m : n_s + n_m + n_u] = 1.0
    w[n_s + n_m + n_u :] = 0.25
    wt = torch.from_numpy(w / w.mean(0, keepdims=True))

    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(192, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        lg = net(xt)
        loss = (
            F.binary_cross_entropy_with_logits(lg, yt, reduction="none") * wt
        ).mean()
        loss.backward()
        opt.step()

    net.eval()
    n_params = sum(p.numel() for p in net.parameters())

    def scorer(delta_np):
        with torch.no_grad():
            xf = (np.log1p(delta_np.astype(np.float32)) - mu) / sd
            return net(torch.from_numpy(xf)).numpy().astype(np.float64)

    return scorer, dict(
        mu=mu, sd=sd, **{k: v.detach().numpy() for k, v in net.state_dict().items()}
    )


def prepare(data):
    pid, op, fold, y = [data[k] for k in ("pid", "op", "fold", "target")]
    st = op == "wm_clean"
    ed = y.any(1)
    ben = ~st & ~ed
    if (
        len(set(pid)) != 1505
        or len(set(pid[st])) != 1505
        or st.sum() != 1505
        or ed.sum() != 3386
        or ben.sum() != 10535
        or set(fold) != set(range(5))
        or len(set(zip(pid, fold))) != 1505
    ):
        raise ValueError("FIT1505 only, one fold per identity")
    codes = data["codes"]
    ri, qi = data["ref"], data["cur"]
    packets = encode_codes(codes[ri], book)
    cur = codes[qi].copy()
    packets[st] = packet_from_logits(data["wm_logits"])
    cur[st] = data["wm_codes"]
    x = cell_delta(packets, cur, book)
    index = {k: i for i, k in enumerate(pid[st])}
    match = np.array([index[k] for k in pid[ed]])
    shift = cur[st] - codes[ri[st]]
    single = cell_delta(packets[st][match], cur[ed] + shift[match], book).astype(
        np.float32
    )

    def proposal(skip, seed):
        e = fold[ed] != skip
        u = fold[st] != skip
        b = fold[ben] != skip
        xs, ys, xu = single[e], y[ed][e], x[st][u].astype(np.float32)
        xm, ym = synth_multi_for_subset(
            xs, ys, pid[ed][e], xu, pid[st][u], seed=20261218 + max(0, skip)
        )
        return train_coedit_net(
            xs, ys, xm, ym, xu, x[ben][b].astype(np.float32), hidden_dim=32, seed=seed
        )

    oof = np.empty((len(single), 3))
    for i in range(5):
        hold = fold[ed] == i
        oof[hold] = proposal(i, 20261119)[0](single[hold])
    th = np.array([np.quantile(oof[~y[ed, j], j], 0.995) for j in range(3)])
    return x, proposal, th


def fit(data, cal, out, seeds):
    torch.set_num_threads(4)
    out.mkdir(exist_ok=False)
    x, proposal, th = prepare(data)
    cx = cell_delta(packet_from_logits(cal["logits"]), cal["codes"], book)
    clean = cal["clean"]
    if clean.dtype != bool or clean.sum() != 112 or len(clean) != 896:
        raise ValueError("CAL112 required")
    for seed in seeds:
        h = train_comparator(
            x,
            data["target"] @ np.arange(1, 4),
            data["op"],
            ops + ["wm_clean"],
            cfg,
            seed,
        )
        s = scores_with_canonical_zero(cx, h)[0]
        a, b = s[clean], s[~clean]
        h.update(proposal(-1, seed)[1])
        h.update(
            thco=th,
            th_organ=np.maximum(np.sort(a, 0)[-2], np.sort(b, 0)[-14]),
            th_img=np.array([max(np.sort(a.max(1))[-6], np.sort(b.max(1))[-40])]),
            tau=np.quantile(
                np.linalg.norm(cx[clean].reshape(-1, 3, 64), axis=2), 0.99, axis=0
            ),
            tau_g=load_npz(WEIGHTS / f"model_{seed}.npz")["tau_g"],
        )
        np.savez(out / f"model_{seed}.npz", **h)
        print("trained", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fit")
    parser.add_argument("cal")
    parser.add_argument("output", type=Path)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    fit(
        load_npz(args.fit),
        load_npz(args.cal),
        args.output,
        range(20261119, 20261124 if args.all else 20261120),
    )

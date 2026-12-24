from pathlib import Path
import argparse, json, hashlib, sys
import numpy as np, torch
from torch import nn
from evaluation.benchmark import extract_rich_86d_and_maps, SmallROICNN

load = lambda p: json.loads(p.read_text(encoding="utf-8-sig"))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def readout(arm, REV):
    if arm == "WAM":
        ck = REV / "WAM_cv_selected_fit1505.pt"
        q = torch.load(ck, map_location="cpu", weights_only=False)
        cols = q["g_cols"]
        net = SmallROICNN(len(cols), 3)
        net.load_state_dict(q["org_state"])
        th = np.asarray(q["th_a"])
    elif arm == "WAM_iso":
        cols = np.r_[0:10, 70:86]
        ck = REV / "wam_roi.pt"
        q = torch.load(ck, map_location="cpu", weights_only=False)
        net = SmallROICNN(26, 3)
        net.load_state_dict(q["organ"])
        th = np.asarray(load(REV / "wam_summary.json")["th"])
    else:
        ck = REV / "OmniGuard_cv_selected_fit1505.pt"
        q = torch.load(ck, map_location="cpu", weights_only=False)
        net = nn.Sequential(
            nn.Linear(q["d_in"], q["width"]), nn.SiLU(), nn.Linear(q["width"], 3)
        )
        net.load_state_dict(q["org_state"])
        th = np.asarray(q["th_a"])
    net.eval()

    def score(feat, maps):
        x = (np.asarray(feat, np.float32) - q["mu"]) / q["sd"]
        with torch.inference_mode():
            if arm.startswith("WAM"):
                s = net(
                    torch.from_numpy(np.asarray(maps, np.float16).astype(np.float32)),
                    torch.from_numpy(x[:, cols].astype(np.float32)),
                )
            else:
                s = net(torch.from_numpy(x.astype(np.float32)))
        return s.numpy(), s.numpy() > th

    return score

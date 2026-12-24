import argparse, time, torch, numpy as np
from PIL import Image
from pathlib import Path
from .score import readout, extract_rich_86d_and_maps
from .baseline_loader import load_detector

parser = argparse.ArgumentParser()
parser.add_argument("arm", choices=["WAM", "WAM_iso", "OmniGuard"])
parser.add_argument("assets", type=Path)
parser.add_argument("portrait", type=Path)
args = parser.parse_args()
arm = args.arm
torch.set_num_threads(2)
assert torch.cuda.mem_get_info()[0] > 4800 * 2**20
torch.cuda.set_per_process_memory_fraction(0.63)
head = readout(arm, args.assets)
net, embed, detect = load_detector(args.assets, "WAM" if arm == "WAM_iso" else arm)
src = Image.open(args.portrait).convert("RGB")


@torch.inference_mode()
def query(im):
    f, m, _ = extract_rich_86d_and_maps(detect(im))
    s, r = head([f], [m])
    assert np.isfinite(s).all()
    return r


for name in [arm]:
    if name == "WAM_iso":
        net.scaling_w = 0.93310546875
    im = embed(src)
    torch.cuda.empty_cache()
    for i in range(4):
        query(im)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = []
    for i in range(24):
        start = time.perf_counter()
        r = query(im)
        torch.cuda.synchronize()
        t.append((time.perf_counter() - start) * 1000)
    print(
        name,
        np.percentile(t, [50, 95]),
        torch.cuda.max_memory_allocated() / 2**20,
        torch.cuda.max_memory_reserved() / 2**20,
        r,
    )
    np.savetxt(name + ".csv", t)

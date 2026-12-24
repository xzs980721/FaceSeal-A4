from pathlib import Path
import sys, numpy as np, torch, time

from faceseal.portrait import load
from faceseal.images import publish, codes
from faceseal.alignment import select
from faceseal.verifier import verify
from torchvision.transforms.functional import to_tensor, to_pil_image
from PIL import Image
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("portrait", type=Path)
args = parser.parse_args()
root = args.root
torch.set_num_threads(2)
v, m = load(root, "cpu")
for mod in [v.model, v.model.encoder, m]:
    print(
        sum(p.numel() for p in mod.parameters()),
        sum(p.numel() * p.element_size() for p in mod.parameters()),
    )
assert torch.cuda.mem_get_info()[0] > 4800 * 2**20
torch.cuda.set_per_process_memory_fraction(0.60)
v.model.cuda()
v.device = torch.device("cuda")
m.cuda()
src = Image.open(args.portrait).convert("RGB")
with torch.inference_mode():
    im = to_pil_image(publish(to_tensor(src)[None].cuda(), v, m)[0].cpu())

    def query(mode):
        imgs = [im]
        if mode:
            imgs.extend(
                [
                    Image.fromarray(
                        np.pad(
                            np.asarray(im)[:, 4:], ((0, 0), (0, 4), (0, 0)), mode="edge"
                        )
                    ),
                    im.rotate(-4, resample=Image.Resampling.BICUBIC),
                    Image.fromarray(
                        np.pad(
                            np.asarray(im.resize((244, 244), Image.Resampling.BICUBIC)),
                            ((6, 6), (6, 6), (0, 0)),
                            mode="edge",
                        )
                    ),
                ]
            )
        x = torch.stack([to_tensor(a) for a in imgs]).cuda()
        l = m.detect(x[:1], is_video=False)["preds"][:, 1:].cpu().numpy()
        c = (
            np.stack([codes(z[None], v) for z in x])
            if mode == 1
            else codes(x, v).reshape(len(imgs), 1, 192)
        )
        if mode:
            c = select(c, l)[0]
        else:
            c = c[0]
        return verify(c, l, "crc16")

    for mode in [0, 1, 2]:
        torch.cuda.empty_cache()
        for _ in range(4):
            query(mode)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(24):
            start = time.perf_counter()
            r = query(mode)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
        print(
            mode,
            np.percentile(times, [50, 95]),
            torch.cuda.max_memory_allocated() / 2**20,
            torch.cuda.max_memory_reserved() / 2**20,
            r,
        )
        np.savetxt("times%d.csv" % mode, times)

"""Build paired FIT, CAL and test caches from authorized local material."""

import argparse, io, json, hashlib
from pathlib import Path
from itertools import combinations
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

OPS = "bicubic_aa_half bilinear_half brightness gaussian jpeg50 jpeg70 nearest_half".split()
REGIONS = ("eyes", "nose", "mouth")


def transform(image, operator):
    if operator == "identity":
        return image.copy()
    if operator in ("jpeg50", "jpeg70"):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(operator[4:]), subsampling=0)
        return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    resamplers = {
        "bilinear_half": Image.Resampling.BILINEAR,
        "nearest_half": Image.Resampling.NEAREST,
        "bicubic_aa_half": Image.Resampling.BICUBIC,
    }
    if operator in resamplers:
        return image.resize((128, 128), resamplers[operator]).resize(
            (256, 256), resamplers[operator]
        )
    if operator == "gaussian":
        return image.filter(ImageFilter.GaussianBlur(radius=1.5))
    if operator == "brightness":
        return ImageEnhance.Brightness(image).enhance(1.25)
    raise ValueError("unregistered operator")


def rgb(path):
    with Image.open(path) as im:
        if im.size != (256, 256):
            raise ValueError(f"Expected aligned RGB256: {path}")
        return np.asarray(im.convert("RGB"))


def blend(base, edits):
    colors, weights = zip(*edits)
    a = np.stack(weights).astype(float) / 255
    total = a.sum(0)
    color = (a[..., None] * np.stack(colors)).sum(0) / np.maximum(
        total[..., None], 1e-12
    )
    alpha = a.max(0)[..., None]
    return np.rint((1 - alpha) * base + alpha * color).clip(0, 255).astype(np.uint8)


def records(path):
    seen = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if not isinstance(d["pid"], str) or not d["pid"] or d["pid"] in seen:
            raise ValueError("One record per identity across all splits")
        seen.add(d["pid"])
        split = d["split"]
        if split not in ("fit", "CAL", "single", "multi"):
            raise ValueError(split)
        if split == "fit" and d["fold"] not in range(5):
            raise ValueError("fold")
        edits = d.get("edits", [])
        if split == "multi" and sorted(e["region"] for e in edits) != sorted(REGIONS):
            raise ValueError("One edit per region required")
        if split == "CAL" and edits:
            raise ValueError("CAL is controls only")
        for e in edits:
            if e["region"] not in REGIONS:
                raise ValueError("region")
        yield d


def examples(d, root, base):
    edits = d.get("edits", [])
    pairs = []
    for e in edits:
        with Image.open(root / e["mask"]) as im:
            if im.size != (256, 256):
                raise ValueError("mask dimensions")
            mask = np.asarray(im.convert("L"))
        if not mask.any():
            raise ValueError("empty mask")
        pairs.append((rgb(root / e["image"]), mask))
    multi = d["split"] == "multi"
    for k in range(1, 4 if multi else 2):
        for ids in combinations(range(len(edits)), k):
            names = [edits[i]["region"] for i in ids]
            yield blend(base, [pairs[i] for i in ids]), [
                r in names for r in REGIONS
            ], "edit", all(edits[i].get("approved", False) for i in ids)
    yield base, [False] * 3, "wm_clean", False
    for op in OPS:
        yield np.asarray(transform(Image.fromarray(base), op)), [False] * 3, op, False


def build(manifest, out, backend):
    rows = list(records(manifest))
    out.mkdir(parents=True, exist_ok=False)
    for split in ("fit", "CAL", "single", "multi"):
        group = [r for r in rows if r["split"] == split]
        if not group:
            continue
        meta = []
        codes = []
        logits = []
        packets = []
        wm = []
        extra = []
        raw = {}
        for d in group:
            source = rgb(manifest.parent / d["source"])
            binding = hashlib.sha256(source.tobytes())
            for e in d.get("edits", []):
                binding.update(e["region"].encode())
                for field in ("image", "mask"):
                    binding.update(
                        hashlib.sha256(
                            (manifest.parent / e[field]).read_bytes()
                        ).digest()
                    )
            digest = binding.hexdigest()
            marked, pkt = backend.publish(
                source, "crc16" if split == "multi" else "legacy240"
            )
            base = source if split == "fit" and not backend.spatial else marked
            queries = list(examples(d, manifest.parent, base))
            ref = len(meta) + len(queries) - 8
            if split == "fit" and not backend.spatial:
                wc, wl = backend.measure(marked)
                wm.append(wc)
                logits.append(wl)
            for j, (image, target, op, approved) in enumerate(queries):
                meta.append(
                    (
                        d["pid"],
                        d.get("fold", -1),
                        target,
                        op,
                        approved,
                        ref,
                        f"{d['pid']}/{digest}/{j}",
                    )
                )
                if backend.spatial:
                    codes.append(backend.measure(image))
                    continue
                if split == "fit":
                    c, features = backend.features(image)
                    for key, val in features.items():
                        if key not in raw:
                            (out / "raw").mkdir(exist_ok=True)
                            raw[key] = np.lib.format.open_memmap(
                                out / "raw" / (key + ".npy"),
                                mode="w+",
                                dtype="float16",
                                shape=(
                                    sum(8 + len(r.get("edits", [])) for r in group),
                                    val.size,
                                ),
                            )
                        raw[key][len(codes)] = val.reshape(-1)
                    if op == "edit":
                        extra.append(
                            backend.features(
                                rgb(manifest.parent / d["edits"][j]["image"])
                            )[0]
                        )
                else:
                    c, l = backend.measure(image)
                    logits.append(l)
                    packets.append(pkt)
                codes.append(c)
        for arr in raw.values():
            arr.flush()
        data = {
            k: np.asarray(v)
            for k, v in zip(
                ("pid", "fold", "target", "op", "approved", "ref", "key"), zip(*meta)
            )
        }
        data.update(clean=data["op"] == "wm_clean", benign=np.isin(data["op"], OPS))
        if backend.spatial:
            data["maps"] = np.stack(codes)
        elif split == "fit":
            order = np.r_[
                np.flatnonzero(data["target"].any(1)),
                np.flatnonzero(data["benign"]),
                np.flatnonzero(data["clean"]),
            ]
            data = {k: v[order] for k, v in data.items()}
            data.update(
                codes=np.stack(codes),
                cur=order,
                wm_logits=np.stack(logits),
                wm_codes=np.stack(wm),
            )
            if extra:
                np.save(out / "unmasked.npy", np.stack(extra))
        else:
            data.update(
                codes=np.stack(codes), logits=np.stack(logits), packet=np.stack(packets)
            )
        np.savez(out / (split + ".npz"), **data)


class Native:
    spatial = False

    def __init__(self, assets, device):
        from faceseal.portrait import load

        self.vae, self.wm = load(assets, device)
        self.device = device

    def tensor(self, image):
        import torch

        return (
            torch.from_numpy(image.copy())
            .permute(2, 0, 1)[None]
            .to(self.device)
            .float()
            / 255
        )

    def features(self, image):
        from faceseal.images import raw_features
        from faceseal.verifier import project_raw, WEIGHTS

        raw = raw_features(self.tensor(image), self.vae)
        return project_raw(raw, WEIGHTS)[0], raw

    def publish(self, image, profile):
        from faceseal.verifier import release
        from faceseal.images import publish

        bits = release(self.features(image)[0][None], profile)[0]
        y = publish(self.tensor(image), self.vae, self.wm, profile)
        return y[0].mul(255).round().byte().permute(1, 2, 0).cpu().numpy(), bits

    def measure(self, image):
        scores = self.wm.detect(self.tensor(image), is_video=False)["preds"]
        if scores.shape != (1, 257):
            raise ValueError("carrier shape")
        return self.features(image)[0], scores[0, 1:].detach().cpu().numpy()


if __name__ == "__main__":
    import torch, importlib

    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--adapter", help="Trusted installed module providing create(device)"
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        if a.adapter:
            from evaluation.benchmark import Spatial

            backend = Spatial(importlib.import_module(a.adapter).create(a.device))
        else:
            backend = Native(a.assets, a.device)
        build(a.manifest, a.out, backend)

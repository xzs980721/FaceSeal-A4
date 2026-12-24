"""CUDA loader adapted from the frozen FIT1505 baseline runner."""

import sys, types, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class Config(dict):
    """Attribute access to the same literal YAML values as upstream OmegaConf."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    __setattr__ = dict.__setitem__


def wrap(obj):
    if isinstance(obj, dict):
        return Config({k: wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [wrap(v) for v in obj]
    return obj


def load_detector(root, method):
    if method == "WAM":
        if "cv2" not in sys.modules:
            sys.modules["cv2"] = types.ModuleType("cv2")
        WAM_SMOKE = root / "WAM"
        sys.path.insert(0, str(WAM_SMOKE / "source"))
        import yaml
        from watermark_anything.augmentation.augmenter import Augmenter
        from watermark_anything.data.transforms import (
            default_transform,
            normalize_img,
            unnormalize_img,
        )
        from watermark_anything.models import Wam, build_embedder, build_extractor
        from watermark_anything.modules.jnd import JND

        p = json.loads(
            (WAM_SMOKE / "source/checkpoints/params.json").read_text(encoding="utf-8")
        )
        cfg = lambda name: wrap(
            yaml.safe_load((WAM_SMOKE / "source" / p[name]).read_text(encoding="utf-8"))
        )
        e_cfg, d_cfg = cfg("embedder_config"), cfg("extractor_config")
        net = (
            Wam(
                build_embedder(
                    p["embedder_model"], e_cfg[p["embedder_model"]], p["nbits"]
                ),
                build_extractor(
                    d_cfg.model, d_cfg[p["extractor_model"]], p["img_size"], p["nbits"]
                ),
                Augmenter(**cfg("augmentation_config")),
                JND(
                    **cfg("attenuation_config")[p["attenuation"]],
                    preprocess=unnormalize_img,
                    postprocess=normalize_img
                ),
                p["scaling_w"],
                p["scaling_i"],
            )
            .to("cuda")
            .eval()
        )
        ckpt = torch.load(
            WAM_SMOKE / "wam_coco.pth", map_location="cpu", weights_only=True
        )
        net.load_state_dict(
            {k.removeprefix("module."): v for k, v in ckpt.items()}, strict=True
        )
        fixed_msg = torch.tensor(
            [[int(b) for b in "01001101001011011011001011010010"]],
            dtype=torch.float32,
            device="cuda",
        )

        @torch.inference_mode()
        def embed_fn(im: Image.Image) -> Image.Image:
            x = default_transform(im).unsqueeze(0).to("cuda")
            ew = unnormalize_img(net.embed(x, fixed_msg)["imgs_w"])[0].cpu()
            pil_wm = Image.fromarray(
                ew.clamp(0, 1).permute(1, 2, 0).mul(255).round().byte().numpy()
            )
            return pil_wm

        @torch.inference_mode()
        def map_fn(im: Image.Image) -> np.ndarray:
            x = default_transform(im).unsqueeze(0).to("cuda")
            preds = net.detect(x)["preds"]
            mp = torch.sigmoid(preds[:, 0:1, :, :])
            if mp.shape[-2:] != (256, 256):
                mp = F.interpolate(
                    mp, size=(256, 256), mode="bilinear", align_corners=False
                )
            return (1.0 - mp[0, 0].cpu().numpy()).astype(np.float32)

        return net, embed_fn, map_fn

    elif method == "OmniGuard":
        if "portalocker" not in sys.modules:
            pl = types.ModuleType("portalocker")
            pl.LOCK_EX, pl.LOCK_SH, pl.LOCK_NB = 2, 1, 4
            pl.lock = pl.unlock = lambda *a, **k: None
            sys.modules["portalocker"] = pl
        om_dir = root / "OmniGuard"
        og_src = om_dir / "source"
        sys.path.insert(0, str(og_src))
        img_w = om_dir / "image.pt"
        msk_w = om_dir / "mask.pt"
        from .common256 import Common256ImageReference

        net = Common256ImageReference(
            og_src, img_w, msk_w, om_dir / "bluesky_white2.png", "cuda"
        )

        def to_t(im: Image.Image):
            return (
                torch.from_numpy(np.asarray(im).copy())
                .permute(2, 0, 1)[None]
                .to("cuda", torch.float32)
                / 255.0
            )

        def embed_fn(im: Image.Image) -> Image.Image:
            return Image.fromarray(net.encode(to_t(im)))

        def map_fn(im: Image.Image) -> np.ndarray:
            return net.decode(to_t(im)).astype(np.float32)

        return net, embed_fn, map_fn
    raise ValueError(method)


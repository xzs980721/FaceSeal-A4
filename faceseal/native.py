"""Restricted builder for unmodified official VideoSeal image inference classes."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys
import types


class AttrDict(dict):
    """Mapping/attribute compatibility used by the official model builders."""

    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def attributes(value):
    if isinstance(value, dict):
        return AttrDict({k: attributes(v) for k, v in value.items()})
    if isinstance(value, list):
        return [attributes(v) for v in value]
    return value


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def restricted_imports(source):
    """Skip broad package initializers, dataset loaders, model download helpers.

    No executable source is rewritten. The augmentation type-name import is
    replaced by a fail-closed module; the image embed/detect methods never use it.
    """
    import torch

    if any(k == "videoseal" or k.startswith("videoseal.") for k in sys.modules):
        raise RuntimeError("VideoSeal must run in an isolated interpreter")
    for name, relative in (
        ("videoseal", "videoseal"),
        ("videoseal.models", "videoseal/models"),
        ("videoseal.modules", "videoseal/modules"),
        ("videoseal.data", "videoseal/data"),
        ("videoseal.augmentation", "videoseal/augmentation"),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(source / relative)]
        sys.modules[name] = package

    class DisabledAugmenter(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise RuntimeError("official training/video augmentation is disabled")

    stub = types.ModuleType("videoseal.augmentation.augmenter")
    stub.Augmenter = DisabledAugmenter
    sys.modules[stub.__name__] = stub
    return DisabledAugmenter


def load_native(source, checkpoint, cfg):
    import torch
    import yaml
    import timm
    import einops

    if timm.__version__ != "0.9.16" or einops.__version__ != "0.8.0":
        raise RuntimeError("isolated pinned inference dependencies required")
    if digest(checkpoint) != cfg["checkpoint_sha256"]:
        raise RuntimeError("official checkpoint SHA differs")
    card_path = source / "videoseal/cards/videoseal_1.0.yaml"
    if digest(card_path) != cfg["model_card_sha256"]:
        raise RuntimeError("official model card SHA differs")
    manifest = json.loads((Path(__file__).resolve().parents[1] / "tools" / "upstream.json").read_text())
    for name, expected in manifest.items():
        if digest(source / name) != expected:
            raise RuntimeError("official source drift: " + name)
    card = yaml.safe_load(card_path.read_text())
    args = card["args"]
    if (
        args["nbits"],
        args["img_size_proc"],
        args["hidden_size_multiplier"],
        args["blending_method"],
    ) != (256, 256, 1, "additive"):
        raise RuntimeError("not the pre-registered native image model")
    DisabledAugmenter = restricted_imports(source)
    embedder = importlib.import_module("videoseal.models.embedder").build_embedder(
        card["embedder"]["model"], attributes(card["embedder"]["params"]), 256, 1
    )
    detector = importlib.import_module("videoseal.models.extractor").build_extractor(
        card["extractor"]["model"], attributes(card["extractor"]["params"]), 256, 256
    )
    JND = importlib.import_module("videoseal.modules.jnd").JND
    Videoseal = importlib.import_module("videoseal.models.videoseal").Videoseal
    attenuation_cfg = yaml.safe_load((source / "configs/attenuation.yaml").read_text())
    model = Videoseal(
        embedder,
        detector,
        DisabledAugmenter(),
        attenuation=JND(**attenuation_cfg[args["attenuation"]]),
        scaling_w=args["scaling_w"],
        scaling_i=args["scaling_i"],
        img_size=args["img_size_proc"],
        chunk_size=args["videoseal_chunk_size"],
        step_size=args["videoseal_step_size"],
        blending_method=args["blending_method"],
    )
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = raw["model"]
    if not all(torch.is_tensor(v) for v in state.values()):
        raise RuntimeError("non tensor model state")
    loaded = model.load_state_dict(state, strict=True)
    report = dict(
        missing_keys=list(loaded.missing_keys),
        unexpected_keys=list(loaded.unexpected_keys),
        state_dict_keys=len(state),
        official_revision=cfg["official_revision"],
        checkpoint_sha256=digest(checkpoint),
        upstream_SHA_independently_verified=False,
        executable_source_modified=False,
        package_initializers_skipped=True,
        training_augmentation_disabled=True,
        native_model_bits=256,
        image_mode_only=True,
        timm=timm.__version__,
        einops=einops.__version__,
        no_training=True,
    )
    model.requires_grad_(False).eval()
    del raw, state
    return model, report


def encode(model, cover, bits, strength):
    import torch

    if cover.ndim != 4 or cover.shape[1:] != (3, 256, 256):
        raise ValueError("native RGB256 input required")
    if bits.shape != (len(cover), 256) or not ((bits == 0) | (bits == 1)).all():
        raise ValueError("strict binary256 message required")
    if not 0 <= strength <= 0.2:
        raise ValueError("unregistered global strength")
    model.blender.scaling_w = float(strength)
    wm = model.embed(cover, msgs=bits, is_video=False)["imgs_w"]
    if not torch.isfinite(wm).all() or wm.min() < 0 or wm.max() > 1:
        raise FloatingPointError("watermarked image non-finite or out of range")
    return wm


def decode(model, attacked):
    import torch

    predictions = model.detect(attacked, is_video=False)["preds"]
    if (
        predictions.shape != (len(attacked), 257)
        or not torch.isfinite(predictions).all()
    ):
        raise FloatingPointError("native detection+256bit output differs")
    # Native first output is watermark presence, never one of the 256 payload bits.
    return predictions[:, 1:]

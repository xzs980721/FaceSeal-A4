"""Frozen SD-VAE encoder multiscale ROI descriptors loaded from local safetensors."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SDVAEMultiscaleExtractor:
    """Pool four frozen encoder stages; never decodes or samples latents."""

    input_size = 256
    channels = (128, 256, 512, 512)
    raw_dims = {
        f"stage{index + 1}": 3 * channels for index, channels in enumerate(channels)
    }
    raw_dims["multiscale"] = 3 * sum(channels)

    def __init__(
        self, weights_path, *, device="cpu", expected_sha256=None, strict=True
    ):
        try:
            from diffusers import AutoencoderKL
            from safetensors.torch import load_file
        except ImportError as error:
            raise ImportError(
                "SD-VAE extraction requires local diffusers and safetensors packages"
            ) from error
        self.device = torch.device(device)
        self.weights_path = Path(weights_path).expanduser().resolve()
        if (
            not self.weights_path.is_file()
            or self.weights_path.suffix != ".safetensors"
        ):
            raise FileNotFoundError(
                f"A local .safetensors VAE checkpoint is required: {self.weights_path}"
            )
        self.weights_sha256 = _sha256(self.weights_path)
        if expected_sha256 and self.weights_sha256 != expected_sha256:
            raise ValueError("SD-VAE weight SHA-256 mismatch")
        self.model = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=self.channels,
            layers_per_block=2,
            act_fn="silu",
            latent_channels=4,
            norm_num_groups=32,
            sample_size=self.input_size,
            scaling_factor=0.18215,
        )
        state = load_file(str(self.weights_path), device="cpu")
        # The official ft-MSE file uses the legacy diffusers attention names.
        # Convert only this audited one-to-one naming/layout difference, then
        # retain strict loading for the complete model.
        replacements = {
            ".query.": ".to_q.",
            ".key.": ".to_k.",
            ".value.": ".to_v.",
            ".proj_attn.": ".to_out.0.",
        }
        converted = {}
        self.converted_attention_keys = []
        for key, tensor in state.items():
            target = key
            for source, destination in replacements.items():
                target = target.replace(source, destination)
            if (
                target != key
                and tensor.ndim == 4
                and tuple(tensor.shape[-2:]) == (1, 1)
            ):
                tensor = tensor[:, :, 0, 0]
            converted[target] = tensor
            if target != key:
                self.converted_attention_keys.append({"source": key, "target": target})
        state = converted
        report = self.model.load_state_dict(state, strict=bool(strict))
        if strict and (report.missing_keys or report.unexpected_keys):
            raise RuntimeError(f"SD-VAE strict load failed: {report}")
        self.missing_keys = list(report.missing_keys)
        self.unexpected_keys = list(report.unexpected_keys)
        self.model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _pool(feature: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                feature.mean((-2, -1)),
                feature.std((-2, -1), unbiased=False),
                feature.amax((-2, -1)),
            ],
            dim=-1,
        )

    @torch.inference_mode()
    def _stages(self, crops: torch.Tensor):
        values = crops.to(self.device, dtype=torch.float32).clamp(0, 1).mul(2).sub(1)
        values = self.model.encoder.conv_in(values)
        outputs = {}
        for index, block in enumerate(self.model.encoder.down_blocks):
            values = block(values)
            outputs[f"stage{index + 1}"] = self._pool(values)
        outputs["multiscale"] = torch.cat(
            [outputs[f"stage{index}"] for index in range(1, 5)], dim=-1
        )
        return outputs


from faceseal.verifier import np, project_raw, WEIGHTS, release, verify
import torch.nn.functional as F

BOXES = [
    (66, 106, 118, 142),
    (138, 106, 190, 142),
    (63, 88, 122, 110),
    (134, 88, 193, 110),
    (104, 138, 152, 178),
    (76, 178, 184, 224),
]


@torch.inference_mode()
def raw_features(x, vae):
    if x.ndim != 4 or x.shape[1:] != (3, 256, 256):
        raise ValueError("aligned BCHW RGB256 required")
    crops = torch.cat(
        [
            F.interpolate(
                x[:, :, y0:y1, x0:x1],
                (256, 256),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            for x0, y0, x1, y1 in BOXES
        ]
    )
    ms = (
        torch.cat([vae._stages(z)["multiscale"] for z in crops.split(6)])
        .cpu()
        .numpy()
        .astype(np.float16)
    )
    z = np.split(ms, 6)
    return dict(eyes=np.concatenate(z[:4], axis=1), nose=z[4], mouth=z[5])


def codes(x, vae):
    return project_raw(raw_features(x, vae), WEIGHTS)


@torch.inference_mode()
def publish(x, vae, wm, profile="crc16"):
    wm.blender.scaling_w = 0.20
    bits = torch.from_numpy(release(codes(x, vae), profile)).to(x.device, torch.float32)
    return (
        wm.embed(x, msgs=bits, is_video=False)["imgs_w"].clamp(0, 1).mul(255).round()
        / 255
    )


@torch.inference_mode()
def inspect_image(x, vae, wm, profile="crc16", seed=20261119):
    logits = wm.detect(x, is_video=False)["preds"][:, 1:].cpu().numpy()
    return verify(codes(x, vae), logits, profile, seed)

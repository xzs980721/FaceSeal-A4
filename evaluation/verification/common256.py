"""Published dynamic-size path evaluated directly on the common RGB256 input.

The public app passes its image directly to EditGuard_Hide (no forced512 lift).
This interface keeps the SAME active weights/forward/localization1024 network.
Only template sizing and output crop follow the actual image dimensions.
"""

from pathlib import Path
import numpy as np


class Common256ImageReference:
    def __init__(self, source, image_weights, mask_weights, template, device):
        import torch
        from PIL import Image
        from .omni import load_models

        self.device = device
        self.image, self.mask, self.dwt, self.iwt, self.report = load_models(
            source, image_weights, mask_weights, device
        )
        self.report["input_size"] = dict(image=256, localization=1024)
        self.report["source_interface"] = (
            "official app direct image dimensions; no unconditional512 resize"
        )
        with Image.open(template) as im:
            values = np.array(im.convert("RGB").resize((256, 256))) / 255.0
        self.template = (
            torch.from_numpy(np.ascontiguousarray(values))
            .float()
            .permute(2, 0, 1)[None]
            .to(device)
        )

    def encode(self, cover):
        import torch

        if cover.shape != (1, 3, 256, 256) or cover.dtype != torch.float32:
            raise ValueError("one common RGB256 FP32 required")
        with torch.inference_mode():
            out, *_ = self.image(self.dwt(cover), self.dwt(self.template))
        values = out[0].permute(1, 2, 0).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite embedding")
        return (np.clip(values, 0, 1) * 255.0).astype(np.uint8)

    def decode(self, attacked):
        import torch
        from .omni import mask_preprocess

        if attacked.shape != (1, 3, 256, 256) or attacked.dtype != torch.float32:
            raise ValueError("one common RGB256 FP32 required")
        with torch.inference_mode():
            restored = self.image(self.dwt(attacked), rev=True)
            artifact = self.iwt(restored[:, :12])[0].permute(1, 2, 0).cpu().numpy()
            container = attacked[0].permute(1, 2, 0).cpu().numpy()
            prediction = self.mask(
                torch.from_numpy(mask_preprocess(artifact)).to(self.device),
                torch.from_numpy(mask_preprocess(container)).to(self.device),
            )[:, :, :256, :256]
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("nonfinite localization")
        return prediction[0, 0].cpu().numpy()

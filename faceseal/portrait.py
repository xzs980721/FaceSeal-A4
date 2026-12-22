"""Local-only portrait release and verification."""

from pathlib import Path
import argparse, json
import torch
from PIL import Image
from faceseal.images import SDVAEMultiscaleExtractor, publish, inspect_image
from faceseal.native import load_native
from torchvision.transforms.functional import to_tensor, to_pil_image

CONFIG = {
    "official_revision": "870ca7fb33578b90f14c602016b6c2788096226e",
    "model_card_sha256": "3a56b678a44183c82dfb09e644fecfda3ce40134f484e818541197109d159c25",
    "checkpoint_sha256": "3d2ff2523d2a89e3532c6dfdcf693098799326e9b3e74c185e815e9baa8340a3",
}


def load(root, device):
    vae = SDVAEMultiscaleExtractor(
        root / "sd_vae_ft_mse.safetensors",
        device=device,
        expected_sha256="a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
    )
    model, _ = load_native(root / "videoseal_source", root / "y_256b_img.pth", CONFIG)
    return vae, model.to(device).eval()


def read(path, device):
    with Image.open(path) as im:
        if im.size != (256, 256):
            raise ValueError("Provide an aligned RGB256 portrait")
        return to_tensor(im.convert("RGB")).unsqueeze(0).to(device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["publish", "verify", "roundtrip"])
    p.add_argument("image", type=Path)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=Path("marked.png"))
    p.add_argument("--profile", choices=["legacy240", "crc16"], default="crc16")
    a = p.parse_args()
    torch.set_num_threads(4)
    vae, wm = load(a.assets, a.device)
    path = a.image
    if a.mode != "verify":
        y = publish(read(path, a.device), vae, wm, a.profile)
        with a.output.open("xb") as stream:
            to_pil_image(y[0].cpu().mul(255).round().byte()).save(stream, format="PNG")
        path = a.output
    if a.mode != "publish":
        r, i, k = inspect_image(read(path, a.device), vae, wm, a.profile)
        print(
            json.dumps(
                dict(
                    accepted=bool(k[0]),
                    image=bool(i[0]) if k[0] else None,
                    regions=(
                        [o for o, v in zip(["eyes", "nose", "mouth"], r[0]) if v]
                        if k[0]
                        else None
                    ),
                )
            )
        )

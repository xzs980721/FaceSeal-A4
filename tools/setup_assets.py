"""Check locally provisioned assets or fetch missing files from upstream."""

import argparse, hashlib, json, shutil, tempfile
from pathlib import Path
from urllib.request import urlopen

REVISION = "870ca7fb33578b90f14c602016b6c2788096226e"
VAE = "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815"
WM = "3d2ff2523d2a89e3532c6dfdcf693098799326e9b3e74c185e815e9baa8340a3"


def entries():
    yield "sd_vae_ft_mse.safetensors", VAE, "https://huggingface.co/stabilityai/sd-vae-ft-mse/resolve/main/diffusion_pytorch_model.safetensors"
    yield "y_256b_img.pth", WM, "https://dl.fbaipublicfiles.com/videoseal/y_256b_img.pth"
    for name, digest in json.loads(
        Path(__file__).with_name("upstream.json").read_text()
    ).items():
        yield "videoseal_source/" + name, digest, f"https://raw.githubusercontent.com/facebookresearch/videoseal/{REVISION}/{name}"


def check(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {path}")


def prepare(root, offline):
    for name, digest, url in entries():
        path = root / name
        if not path.exists() and not offline:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                part = Path(tmp) / "download"
                with urlopen(url, timeout=120) as response, part.open("wb") as out:
                    shutil.copyfileobj(response, out)
                check(part, digest)
                part.rename(path)
        check(path, digest)
    print("Asset verification passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    prepare(a.assets, a.offline)

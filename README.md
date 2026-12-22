# FaceSeal-A4

Frozen inference for self-contained facial appearance verification on aligned 256 × 256 RGB portraits.

A4 uses signed CELL residuals, joint and conditional likelihoods, weak-addition filtering and image recovery. Optional geometric alignment is off by default and available through alignment.py.

## CPU quick start

Python 3.10+ from this directory. No network or GPU is needed after installing the dependencies.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
python verifier.py demo.npz decisions.npz --profile crc16 --seed 20261119
~~~

The demo uses synthetic descriptors and simulated ideal logits for an interface check. Remove existing demo outputs before rerunning. For real queries provide an NPZ with two aligned arrays:

* codes: finite N × 192 current descriptors in eyes, nose, mouth order, 64 values per region.
* logits: finite N × 256 decoder outputs, excluding the watermark presence channel. Positive means one.

Use **legacy240** for zero-padded releases and **crc16** for checksum releases. Set this from the known release format. The default seed is 20261119, with four more frozen seeds through 20261123.

Output contains **regions** (N × 3 raw flags), **image** (N raw alarms) and **accepted** (N validity flags). Report abstention whenever accepted is false. Image and region thresholds differ. The checksum detects accidental errors and does not authenticate the publisher.


## Image demo

Use a fresh Python 3.11 environment. Install the CPU or CUDA build of PyTorch suitable for your machine. Run the following in the repository root.

~~~sh
python -m pip install -r requirements-full.txt
python setup_assets.py
python portrait.py roundtrip portrait.png --output marked.png
python portrait.py verify edited.png --profile crc16
~~~

The asset installer downloads missing files from [Video Seal](https://github.com/facebookresearch/videoseal) and [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse). Review their terms before use. Each file is checked against a pinned digest. Use --offline to validate existing assets. Supply --assets DIR to both programs for another location. No images are transmitted. The native image-only loader skips upstream training and augmentation initialization.

Use an aligned 256 × 256 RGB portrait. The tool does not align faces automatically. The roundtrip command embeds a reference, writes a new PNG and verifies the saved PNG. To test manipulation, edit the marked PNG externally and verify that copy. The publish command only embeds. CPU is the default. Select --device cuda:0 explicitly if desired. A rejected query returns null decisions.

## Research workflows

See [training and experiments](EXPERIMENTS.md) for FIT1505, calibration and paper metrics. The weights directory contains numeric parameters only. SHA256SUMS covers the release weights. Keep all local data under data/ and new models under runs/. Never commit portrait data.

Local validation used one aligned portrait and cached descriptors from the original research splits. The public-facing code does not include restricted portraits, identity mappings, private feature caches or third-party checkpoints. Synthetic tests check functionality only.

## Research tools

See [cache construction, baseline adapters, ablations and statistics](WORKFLOWS.md). Run python -m unittest -v with the full dependencies for a small synthetic CPU training and evaluation check.

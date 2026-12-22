# FaceSeal-A4

Frozen inference for self-contained facial appearance verification on aligned 256 × 256 RGB portraits.

A4 uses signed CELL residuals, joint and conditional likelihoods, weak-addition filtering and image recovery. Optional geometric alignment is off and omitted from this release.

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

## Optional image pipeline

Install PyTorch, diffusers and safetensors and provide a compatible native Video Seal model loaded with y_256b_img.pth. Obtain upstream code and checkpoints under their own terms from [Video Seal](https://github.com/facebookresearch/videoseal) and [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse). No upstream checkpoints or portrait data are bundled.

~~~python
from images import SDVAEMultiscaleExtractor, publish, inspect_image

# x and query are aligned float32 BCHW RGB tensors in [0,1].
# wm is a loaded native Video Seal instance on the same device.
vae = SDVAEMultiscaleExtractor(vae_path, device=x.device)
wm.eval()
marked = publish(x, vae, wm, profile="crc16")
regions, image, accepted = inspect_image(query, vae, wm, profile="crc16")
~~~

Store marked images losslessly for the baseline. Keep the first four crop descriptors in eye-core then brow order. The native model must support embed and detect with is_video=False and a 257-channel detection output.

## Scope and validation

The weights directory contains only numeric frozen projectors, normalization statistics, codebook and decision parameters. SHA256SUMS covers these files. No training identities, original images or private evaluation arrays are needed for the smoke tests.

Before packaging, raw region flags from cached descriptors and logits matched the frozen reference for 187 identities × 8 queries (seven edit combinations and one untouched release) × 5 seeds, 7,480 comparisons. This checks prediction parity, not accuracy. The image adapter requires separately supplied backbones and was not revalidated end to end during packaging. This release covers inference and evaluation, excluding the training and data-generation pipelines.


# FaceSeal-A4

**Which parts of a portrait changed after publication?** A publisher embeds a compact record of the eyes, nose and mouth. The recipient can check a shared copy without retrieving the original portrait.

[Quick start](#quick-start) · [Results](#comparing-the-two-verifiers) · [Training](docs/EXPERIMENTS.md) · [Evaluation](docs/WORKFLOWS.md) · [Companion repository](https://github.com/xzs980721/ORef-CoEdit)

![FaceSeal-A4 architecture with publication and verification paths](docs/figures/system.svg)

FaceSeal checks whether each proposed region adds evidence after accounting for the other regions. A smile can move the nose crop, for example. Conditional scoring helps decide whether that movement warrants a separate nose alarm.

The **240-bit reference** stores 20 four-bit coordinates per region. At verification, CELL measures how far a coordinate has crossed its stored interval. The decoder also checks confidence and, for checksum-bearing releases, CRC-16. An unreliable reference leads to abstention. [Optional reference alignment](faceseal/alignment.py) selects among four precomputed spatial candidates. It is off for the comparison below.

## Quick start

Run from the repository root using Python 3.11. The CPU example uses the bundled decision weights and synthetic descriptors. It flips one checksum bit in the fourth packet. No external checkpoints or face images are required.

~~~bash
git clone https://github.com/xzs980721/FaceSeal-A4.git
cd FaceSeal-A4
python -m pip install -r requirements.txt
python -m examples.demo
~~~

~~~text
sample 1  clear
sample 2  clear
sample 3  clear
sample 4  abstain
accepted 3/4
~~~

### Verify a real portrait

Start with an aligned 256 × 256 RGB image. The setup command downloads the upstream model files and checks their digests. Image processing runs locally on CPU by default.

~~~bash
python -m pip install -r requirements-full.txt
python -m tools.setup_assets
python -m faceseal.portrait roundtrip portrait.png --output marked.png
# Edit the marked copy, save it as edited.png, then run
python -m faceseal.portrait verify edited.png --profile crc16
~~~

These outputs come from the local CPU checks on an untouched marked portrait and a separate eye-and-nose edit. The example images are excluded from the repository.

~~~json
{"accepted": true, "image": false, "regions": []}
~~~

~~~json
{"accepted": true, "image": true, "regions": ["eyes", "nose"]}
~~~

Use **legacy240** for releases with zero padding. For rejected queries the image and region fields are null. A passing CRC checks transmission integrity. Publisher authentication requires a separate trust mechanism.

## Comparing the two verifiers

[O-Ref + Co-Edit](https://github.com/xzs980721/ORef-CoEdit) and [FaceSeal A4](https://github.com/xzs980721/FaceSeal-A4) share the carrier, regional projections and two heads. The difference is how they accept additional regions. Both repositories are private during review and require separate access.

Across five seeds, FaceSeal improves multi-edit exact match by **2.25 percentage points** and target recall by **2.84 points**. On WAN direct edits, the rate of off-target alarms falls from **16.10% to 7.50%**. Image-level BA on the controlled benchmark is unchanged.

| Measure (%) | O-Ref | FaceSeal | Δ (pp) | O-Ref mean | FaceSeal mean | Δ mean (pp) |
|:---|---:|---:|---:|---:|---:|---:|
| Image detection BA ↑ | 98.00 | 98.00 | +0.00 | 97.86 | 97.86 | +0.00 |
| Single-edit BA4 ↑ | 97.02 | 97.82 | +0.80 | 96.53 | 97.33 | +0.80 |
| Exact attribution · 284 edits ↑ | 96.83 | 97.89 | +1.06 | 96.27 | 97.32 | +1.06 |
| Untouched FP · 288 ↓ | 5.56 | 5.56 | +0.00 | 5.35 | 5.35 | +0.00 |
| Benign FP · 2,016 ↓ | 2.38 | 2.38 | +0.00 | 2.65 | 2.64 | -0.01 |
| Single · 561 ↑ | 95.90 | 96.26 | +0.36 | 95.65 | 96.01 | +0.36 |
| Dual · 561 ↑ | 87.17 | 88.24 | +1.07 | 86.02 | 87.70 | +1.68 |
| Triple · 187 ↑ | 80.21 | 80.75 | +0.53 | 77.22 | 81.18 | +3.96 |
| Multi · 748 ↑ | 85.43 | 86.36 | +0.94 | 83.82 | 86.07 | +2.25 |
| Target recall · 1,683 ↑ | 91.38 | 92.57 | +1.19 | 89.58 | 92.42 | +2.84 |
| Extra regions · 748 ↓ | 1.87 | 1.60 | -0.27 | 2.03 | 1.82 | -0.21 |
| CRC coverage · 748 ↑ | 90.78 | 90.78 | +0.00 | 90.78 | 90.78 | +0.00 |
| End-to-end exact · 748 ↑ | 79.01 | 79.01 | +0.00 | 77.75 | 78.90 | +1.15 |
| WAN exact · 200 ↑ | 64.50 | 73.50 | +9.00 | 63.00 | 71.90 | +8.90 |
| WAN extra · 200 ↓ | 15.50 | 7.00 | -8.50 | 16.10 | 7.50 | -8.60 |
| Geometric BA4 · 3 × 96 pairs ↑ | 51.65 | 63.28 | +11.63 | 51.93 | 63.99 | +12.07 |

The first three numeric columns use seed **20261119**. Means cover seeds **20261119–20261123** on the same images. Δ is FaceSeal minus O-Ref, calculated before rounding. Lower is better for false positives and extra regions. These are descriptive comparisons.

- **Controlled single edits** use 288 identities and 36 edit types. BA4 averages strict eye, nose and mouth attribution and the benign clear rate. Image detection BA uses a separate image alarm.
- **Simultaneous edits** use 187 identities. Multi pools 561 dual and 187 triple edits. Exact match requires the entire target set. Recall counts individual targets. Extra counts images with any unrelated alarm. Coverage and end-to-end exact use CRC-bearing releases, with abstentions counted as errors for the latter.
- **Direct edits and geometry** use 200 visually approved WAN edits and three geometric conditions (shift, rotation, crop). Geometry uses the default release strength without optional alignment.

All other rows use pre-abstention blind predictions. O-Ref here means the **Co-Edit configuration** throughout. The primary-only row in the raw files is a separate ablation.

[ORef-CoEdit results](https://github.com/xzs980721/ORef-CoEdit/blob/main/results/results.json) · [FaceSeal-A4 results](https://github.com/xzs980721/FaceSeal-A4/blob/main/results/results.json)

## Reproduce and extend

~~~bash
python -m unittest discover -s tests -v
python -m evaluation.report tables results/results.json runs/tables
~~~

The table command exports Markdown, CSV and LaTeX from the bundled five-seed results. Full training and per-image evaluations require authorized inputs. See [input formats and fitting](docs/EXPERIMENTS.md) and [baseline adapters, ablations and paired statistics](docs/WORKFLOWS.md).

| Directory | Contents |
|---|---|
| [faceseal/](faceseal/) | Image pipeline, carrier adapter and frozen verifier |
| [training/](training/) | Regional projections, quantization and decision fitting |
| [evaluation/](evaluation/) | Replays, comparator ablations, spatial baselines and reporting |
| [tools/](tools/) | Asset setup, cache construction and clean installation checks |
| [weights/](weights/) | Frozen parameters and [SHA-256 checksums](SHA256SUMS) |
| [examples/](examples/) and [tests/](tests/) | Synthetic demo and CPU integration tests |

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite this software and include the commit you evaluated. The project software follows the [Apache License 2.0](LICENSE). Data and upstream checkpoints remain subject to their own terms. See [Video Seal](https://github.com/facebookresearch/videoseal) and [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) before downloading assets.

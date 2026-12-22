# FaceSeal-A4

**Which parts of a portrait changed after publication?** A publisher embeds a compact record of the eyes, nose and mouth. The recipient can check a shared copy without retrieving the original portrait.

[Quick start](#quick-start) · [Results](#comparing-the-two-verifiers) · [Training](docs/EXPERIMENTS.md) · [Evaluation](docs/WORKFLOWS.md) · [Companion repository](https://github.com/xzs980721/ORef-CoEdit)

![FaceSeal-A4 architecture with publication and verification paths](docs/figures/system.svg)

FaceSeal checks whether each proposed region adds evidence after accounting for the other regions. A smile can move the nose crop, for example. Conditional scoring helps decide whether that movement warrants a separate nose alarm.

The **240-bit reference** stores 20 four-bit coordinates per region. At verification, CELL measures how far a coordinate has crossed its stored interval. The decoder also checks confidence and, for checksum-bearing releases, CRC-16. An unreliable reference leads to abstention. [Optional reference alignment](faceseal/alignment.py) selects among four precomputed spatial candidates. It is off for the comparison below.

## What FaceSeal A4 changes

FaceSeal reuses the same carrier, reference bits, CELL residuals, primary head and Co-Edit proposal head. A4 changes how the verifier accepts additions and when it can recover an image alarm.

1. **Joint evidence** tests whether the signed residual pattern fits the proposed set of changes.
2. **Conditional evidence** tests whether a proposed region adds evidence after accounting for the other regions. For example, it helps distinguish a separate nose edit from movement around the nose when the mouth changes.
3. **Weak-addition filtering** removes proposals with both weak conditional evidence and a small proposal margin when the primary image alarm has a single region.
4. **Image alarm recovery** allows a surviving set of at least two supported regions to trigger an alarm when joint evidence is positive and every region has positive conditional support from another member.

## Paper

**Towards Trustworthy Portrait Sharing: Proactive Watermarking for Self-Contained Facial Appearance Verification**

- [Paper PDFs and supplementary material](paper/FaceSeal_PDF.zip)
- [Complete LaTeX sources](paper/FaceSeal_sources.zip)

This local submission snapshot includes the English main paper (6 pages), English supplement (4 pages) and Chinese reading versions.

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

| Benchmark and metric | Summary | R0 | ORef-CoEdit | FaceSeal-A4 | External baselines |
|:---|:---|---:|---:|---:|:---|
| Controlled image detection BA ↑ | Main seed | 98.00% | 98.00% | 98.00% | — |
| Controlled single-edit exact ↑ | Main seed | 278/284 | 275/284 | 278/284 | WAM matched 267/284 · WAM default 276/284 · OmniGuard 258/284 |
| Controlled single-edit BA4 ↑ | Main seed | 97.82% | 97.02% | 97.82% | WAM matched 94.81% · WAM default 97.22% · OmniGuard 92.22% |
| Controlled single-edit BA4 ↑ | Five-seed mean | 97.39% | 96.53% | 97.33% | — |
| Untouched false alarms ↓ | Five-seed mean | 15.4/288 | 15.4/288 | 15.4/288 | — |
| Benign false alarms ↓ | Five-seed mean | 53.2/2,016 | 53.4/2,016 | 53.2/2,016 | — |
| WAN direct exact ↑ | Main seed | 154/200 | 129/200 | 147/200 | — |
| WAN direct exact ↑ | Five-seed mean | 75.80% | 63.00% | 71.90% | — |
| WAN direct BA4 ↑ | Five-seed mean | 81.28% | 71.24% | 78.18% | — |
| WAN direct extra alarms ↓ | Five-seed mean | 3.20% | 16.10% | 7.50% | — |
| Geometric BA4 ↑ | Five-seed mean | 74.11% | 51.93% | 63.99% | — |
| Multi-edit exact ↑ | Main seed | 23.93% | 85.43% | 86.36% | WAM matched 2.27% · WAM default 17.65% · OmniGuard 38.50% |
| Multi-edit exact ↑ | Five-seed mean | 24.28% | 83.82% | 86.07% | — |
| Multi-edit target recall ↑ | Five-seed mean | 56.33% | 89.58% | 92.42% | — |
| Multi-edit extra alarms ↓ | Five-seed mean | 0.99% | 2.03% | 1.82% | — |

The main seed is **20261119**. Five-seed means use **20261119–20261123**. All attribution rows use blind predictions before abstention. BA4 averages strict eye, nose and mouth attribution and the benign clear rate. On the controlled benchmark, the primary image alarm yields the same image BA for all three variants.

- **WAN direct edits** cover 200 visually approved, unmasked edits across 32 types. The external baseline column is unfilled for WAN because the matched WAM and OmniGuard values shown come from the controlled or simultaneous-edit protocols. The historical 144-query image detection benchmark uses a separate protocol.
- **Geometry** averages shift, rotation and crop over 96 pairs per condition with optional alignment disabled. On FaceSeal with optional RGA-4, the five-seed geometric BA4 is 76.16%.
- **Simultaneous edits** pool 561 dual and 187 triple edits. Exact match requires the entire target set. Recall counts 1,683 targets. Extra alarms count queries with at least one unrelated region. External values use the existing spatial readouts.
- **WAM matched** uses 44.06 dB release PSNR. Default WAM uses 37.64 dB and OmniGuard uses 48.49 dB on the controlled attribution comparison. Entries shown as em dashes have no matched external result in this table.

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

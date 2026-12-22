# Local research workflows

Install requirements-full.txt and follow README for model assets. The CPU integration test needs no weights from external providers, face data or network. Run **python -m unittest -v tests.test_workflow**. It creates synthetic RGB textures, constructs caches, trains a small proposal model and four short comparator fits, exercises two spatial heads on a mock detector, and checks statistical and table utilities. Scores from these fixtures have no scientific meaning.

## Build matched caches

Use a local JSON Lines file, one identity per line, with paths relative to the manifest. Use pseudonymous IDs. Supply only material authorized for local research. Use an empty edits list for controls. Example lines:

~~~json
{"pid":"f01","split":"fit","fold":0,"source":"a.png","edits":[{"region":"mouth","image":"a_edit.png","mask":"mouth.png"}]}
{"pid":"c01","split":"CAL","source":"b.png","edits":[]}
{"pid":"s01","split":"single","source":"c.png","edits":[{"region":"eyes","image":"c_edit.png","mask":"eyes.png","approved":true}]}
~~~

All inputs are aligned 256 by 256. Masks are grayscale, 255 selects the edit. Supply the original unmasked edit for each target. For multi, provide one edit each in eyes, nose, mouth order. All seven nonempty subsets are produced. At overlaps color is weighted by opacity and applied once at maximum opacity. Preserve the frozen identity order, folds 0–4 and edit ordering when recreating a specific cohort. The builder never manufactures missing identities, edits or review labels.

~~~sh
python -m tools.build_cache data/manifest.jsonl runs/native --assets assets
python -m evaluation.reproduce runs/native --all > runs/metrics.json
python -m evaluation.report tables runs/metrics.json runs/tables
~~~

Output directories must be new. FIT includes raw pooled features, projected codes, unmasked codes, marked originals and seven benign operators. The primary fit uses original-image controls and the actual marked originals as specified in EXPERIMENTS.md. CAL and evaluation edits use marked releases. Multi uses CRC. The other splits use the 240-bit format. The manifest must satisfy the fixed cohort counts for full training and paper replay. For testing only a few images use portrait.py or inspect the output arrays directly. Previously generated edits, approved flags and masks remain external inputs. Direct WAN and history-switch caches have distinct protocols documented in EXPERIMENTS.md.

## Spatial baselines

Create a trusted local Python module my_backend.py defining create(device). It must return a model with embed(uint8_HWC) producing a marked uint8 RGB array, and detect(uint8_HWC) returning a 256x256 response increasing with tampering. Use evaluation.benchmark.WAM(net, message, transform, unnormalize, device) with a loaded native network, fixed message and upstream normalization functions, or evaluation.benchmark.OmniGuard(net, device) with the original encode/decode wrapper. Keep the upstream checkpoints and initialization code local. The wrappers assume the same contracts as the research runners. The user supplies the upstream weights, strength and preprocessing. No arbitrary plugin is loaded unless --adapter is explicitly supplied.

~~~sh
python -m tools.build_cache data/manifest.jsonl runs/wam --adapter my_backend
python -m evaluation.benchmark runs/wam runs/wam_scores --head cnn
python -m evaluation.benchmark runs/omni runs/omni_scores --head 512
~~~

Build runs/omni separately with the corresponding module. Spatial caches store 86 features and flattened 6 x 16 x 16 ROI responses. Heads 32, 128, 512 and cnn use FIT only for training, CAL for the two negative budgets and single for scoring. Choose the readout before evaluating TEST. These commands do not perform a new cross-validation search or tune embedding strength.

## Comparators and statistics

~~~sh
python -m evaluation.ablate runs/native runs/comparators --all
python -m evaluation.report predict runs/native/single.npz runs/native_predictions.npz
python -m evaluation.report paired runs/native_predictions.npz runs/wam_scores/cnn_20261210.npz > runs/paired.json
~~~

The ablation command refits the primary head separately for interval, one-sided center, PCA coordinate center and symmetric center distances. It isolates the comparator and does not refit the multi-edit extension. Use --steps 2 for plumbing checks only. The predictor exports raw default-seed region sets before abstention. Use a common manifest across methods. Pairing checks query keys (including source and edit bindings), identity IDs and targets. Output contrasts are first minus second in percentage points. Intervals use 20,000 paired identity bootstrap draws, two-sided exact sign flips use identity sums, and Holm correction covers only the metrics in this invocation. Exact McNemar is emitted only for independent binary pairs. Do not interpret this as the separate eleven-test analysis reported in the paper.

For tables without private data, run **python -m evaluation.report tables results/results.json runs/released**. This writes CSV, Markdown, a full LaTeX listing and one compact LaTeX tabular per experiment with first-seed results and sample SD. Include individual table files inside your own table floats. The underlying JSON determines units and denominators. No external competitor scores are invented.


## Optional reference alignment

Run python -m faceseal.alignment candidates.npz selected.npz --profile crc16. Input candidates has shape (4,N,192) in original, inverse shift, inverse rotation and inverse crop order. Supply original logits of shape (N,256). Candidate extraction is external. The default verifier does not enable alignment.

For an optional clean online installation test, run python -m tools.check_install with Python 3.11. Add --fetch-assets to test upstream downloads and CPU loading. The temporary environment and its downloads are removed on exit.

# Reproducing the frozen protocol

## Inputs

Use numeric NPZ arrays without pickle. The original private caches are required for numerical reproduction. Preserve ordering, fold assignments and label definitions. Region order is eyes, nose, mouth. Never fit on evaluation identities.

* data/fit.npz contains 15,426 ordered rows. pid is a Unicode identity vector. fold is a vector of identity folds 0–4. op identifies wm_clean (1,505 marked releases), seven benign operators (10,535 rows) or an edit (3,386 rows). target is a boolean N × 3 matrix. ref and cur are integer indices into codes, the unique-unit matrix with 192 columns. wm_codes and wm_logits follow wm_clean row order (1,505 × 192 and 1,505 × 256).
* data/CAL.npz contains codes, logits and boolean clean (112 untouched, 784 benign). The training script refits regional and image cutoffs and proposal norm thresholds. The confidence cutoff tau_g remains frozen.
* Optional data/raw/{eyes,nose,mouth}.npy are float16 descriptor matrices in unit order, widths 16896, 4224, 4224. Run projection fitting separately to audit the frozen front end. The first 13,921 FIT rows form the PCA split. Head training uses the supplied frozen codebook and cached descriptors. A changed front end requires regeneration of downstream caches.
* Run from the repository root. Use a new output directory each time. The projection stage needs several GiB of RAM.

~~~sh
python -m training.train_projection data/raw data/fit.npz runs/projection
python -m training.train data/fit.npz data/CAL.npz runs/heads --all
~~~

The second command fits H32 proposal thresholds on out-of-fold single edits and trains both heads for seeds 20261119–23. Without --all it trains only the canonical seed.

## Joint verification

Supply unmasked.npy (3,386 × 192) for unmasked single edits in FIT edit order. The signed cache also uses seven matched benign transforms per identity. Fit all five head seeds first.

~~~sh
python -m training.prepare_signed data/fit.npz data/unmasked.npy runs/signed.npz
python -m training.train_joint runs/signed.npz runs/heads
~~~

The joint fit estimates Gaussian statistics, set cutoffs and the weak-addition filter. Independent alarm recovery is active. Optional geometric alignment is excluded.

## Paper metrics

~~~sh
python -m evaluation.reproduce data --all
~~~

This command always evaluates the released weights. To compare retrained weights use python -m training.compare_weights runs/heads. All percentages are on the 0–100 scale. Input archives must use these filenames.

* single.npz has codes, logits, packet (true 256-bit payload), boolean target and benign, optional boolean approved. Include 284 controlled single edits, 288 untouched and 2,016 benign queries. The exact-packet branch bypasses channel errors. Image AUC uses the maximum primary score and half credit for ties.
* Optional wan.npz has codes, logits and target for 200 approved direct edits. Extra counts images with an off-target alarm.
* Optional switch.npz has 48 targets and 96 alternating historical/self pairs of codes and logits. The four-way check crosses both sets of features and decoded references.
* Optional multi.npz has codes, logits and target for 187 × 15 queries, one of every nonempty target subset per identity plus eight negative controls. Dual and triple require exact set equality. Recall uses all 1,683 target occurrences. Coverage and end-to-end accuracy use 748 multi-edit queries and the checksum format.

These commands reproduce model-side metrics from caches. They do not regenerate edits, retrain competing systems or reproduce all supplementary ablations. Expected per-seed results are in results/results.json.

Optional rob*.npz files contain codes, logits and target for 32 edits per region and 96 matched negatives with CRC. File prefixes rob20, rob35 and rob50 denote release strengths 0.20, 0.35 and 0.50. BA4 averages the four groups before rejection. End-to-end BA4 counts abstentions as errors. Optional local_*.npz files contain 284 negative queries each for clear-rate measurement. primary_only reports frozen primary single-edit attribution before proposal expansion.

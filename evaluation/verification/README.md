# Verification audits and runtime comparison

Run the modules below from the repository root. Use the full inference environment and trusted local assets. The original portrait data, ordered caches, external source trees and fitted baseline checkpoints are private or supplied separately. Only load trusted checkpoints because the fitted readouts contain Python objects. Use a fresh working copy for timing outputs.

## CPU replay

    python -m evaluation.verification.audit CACHE TEST_FLAGS.npz PRED.npz
    python -m evaluation.verification.cases CACHE/multi.npz

CACHE contains signed.npz (see training.prepare_signed), single, fit, multi, wan and rob20_clean NPZ files. TEST_FLAGS has E/C/B row indices and one matrix per seed (20261119 through 20261123): primary margin, final margin, image flag, packed region mask. PRED contains testSEED and trSEED arrays (arms by queries by 3 flags). The sorted TEST rows have 2,588 queries. Transfer predictions retain the first eight of 15 queries per identity, ordered E, N, M, EN, EM, NM, ENM, untouched.

Cross counts are neither, regions only, image only, both. Arms 0/1/4 are primary, primary plus proposals and full verification. Rows show first seed, mean and sample SD. Columns are single, dual, triple, pooled multi, target recall and extra (%). Cases reports the first matching query per direction and edit count, with zero-based indices, truth, J, D, L, cutoff, proposal surplus and norm. The mouth-to-nose examples are indices 32 and 5 in the original ordering.

## CUDA latency and memory

    python -m evaluation.verification.bench ASSETS PORTRAIT.png
    python -m evaluation.verification.run WAM BASELINES PORTRAIT.png
    python -m evaluation.verification.run WAM_iso BASELINES PORTRAIT.png
    python -m evaluation.verification.run OmniGuard BASELINES PORTRAIT.png

Use one aligned RGB256 source and a separate process per command. ASSETS follows faceseal.portrait. BASELINES contains WAM/source (including checkpoints/params.json and YAML configs), WAM/wam_coco.pth, OmniGuard/source, OmniGuard/image.pt, OmniGuard/mask.pt (tensor-only model envelope), OmniGuard/bluesky_white2.png, WAM_cv_selected_fit1505.pt, OmniGuard_cv_selected_fit1505.pt, wam_roi.pt and wam_summary.json. Install the corresponding upstream dependencies first.

Each method marks the input before timing. After four warm-ups, 24 synchronized trials measure verification including host processing. Output reports median and P95 milliseconds, peak allocated and reserved MiB, and predictions. times0/1/2.csv correspond to default, serial and batched alignment. Baseline CSV filenames use the arm name. Each file contains per-trial milliseconds.

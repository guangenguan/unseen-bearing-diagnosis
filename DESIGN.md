# Revision-2 experiment design (2026-12-22, written before running)

User-mandated four improvements. Results reported as they come out; no seed/fold/task selection.

## 4. PU folds with K006 (done first; all PU numbers re-run)
- Healthy: K001-K006 (6), outer: KA04/15/16/22/30 (5 real-damage only), inner: KI04/14/16/17/18/21 (6).
- 6 folds, fold i holds healthy[i], outer[i mod 5], inner[i]:
  f0 K001/KA04/KI04, f1 K002/KA15/KI14, f2 K003/KA16/KI16,
  f3 K004/KA22/KI17, f4 K005/KA30/KI18, f5 K006/KA04/KI21.
- No triple and no healthy/inner bearing repeats; KA04 repeats (f0/f5) because only
  five real-damage outer bearings exist. The old f4/f5 shared pair (K005+KA30) is gone.
  This residual dependence is stated in the paper.
- Same tasks/caps/epochs/batch/seed scheme as run_full.py. K006 windows/anchored
  features built with the identical pipeline; audit vs existing cache on overlap.

## 3. Added baselines (same double hold-out, 6 folds x 6 tasks x 3 seeds = 108 each)
- env_cnn: envelope spectrum (order axis 0-30, 512 bins, log power, from the same
  1-s segments and band-pass as anchored features) fed directly to a 1-D CNN of the
  same block structure; no augmentation/adversary/pool. Tests the representation a
  reviewer would propose instead of hand-anchored features.
- rf_anch / svm_anch: random forest (300 trees) and RBF-SVM (C=1, gamma=scale,
  standardised) on the 20 anchored features. Deterministic given seed.
- irm: waveform CNN + IRMv1 penalty (environments = training bearings, penalty
  weight 1.0 after 5-epoch warm-up... see runner; implementation ours, labelled as such).
- mixstyle: waveform CNN + MixStyle (Zhou et al. 2021) after first conv block,
  p=0.5, alpha=0.1; implementation ours following the paper, labelled as such.
- DG baselines use no target pool and no anchored features (as published).

## Re-run set (PU, 108 units per variant)
Main: source, adabn, coral, dann, anchored_ridge, groupdro, method_full,
abl_no_anchored, abl_no_augadv.
Supplementary controls kept: dann_anch (strongest anchored baseline previously),
method_no_adabn, method_anch025, ridge_anch025. (source/coral/groupdro anchored
and 64-ms segment controls dropped from the paper to bound compute; not hidden -
the section reports only the controls run under the new folds.)
Split ablation: abl_aug_only, abl_adv_only (2x2 with abl_no_augadv/method_full).
Speed error: method_full checkpoints saved during the main run; target-side anchored
features recomputed at shaft-frequency factors 0.95/0.97/0.99/1.01/1.03/1.05,
AdaBN re-estimated per factor, paired within the same trained model.

## 2. HUST second dataset
Feasibility first (hust_data/FEASIBILITY.md). If >=3 bearings/class and >=2 conditions:
double hold-out, method vs dann_anch vs env_cnn (+rf_anch), 3 seeds.
Else strictest feasible bearing hold-out with limitation stated.

## 1. Measurement uncertainty (GUM-style budget, from re-run results)
Components: repeatability across seeds (Type A, SD of seed means / sqrt(3) and raw SD),
bearing-to-bearing dispersion across folds (Type A, SD of fold means),
shaft-speed error sensitivity (Type B, from measured +-1% response, rectangular),
finite test-sample binomial term. Combined standard uncertainty by root-sum-square,
expanded interval k=2. Stated as an uncertainty budget for the reported accuracy,
with the caveat that fold dispersion is population variability, not only estimation error.

## Execution
Local CPU, 2 workers, torch threads 1/worker, each unit appended to results.jsonl + fsync,
checkpoint-resume skips done units, never kill a running process.
Vectorised augmentation/mixup (same distributions; RNG stream differs from run_full,
noted in paper implementation details if relevant).

## Items 5-10 (added 2026-12-22 21:16, before main run)
7. Adversary removed from the proposed method: headline = abl_aug_only
   (anchoring + fingerprint-destroying augmentation + AdaBN), re-run under new
   folds; method_full (with adversary) kept only as comparison cell.
   abl_no_anchored / method_no_adabn / method_anch025 likewise adversary-free.
   Speed-error checkpoints from abl_aug_only.
5. Outer-ring recall and fold-1 failure: per-bearing/per-class recall from saved
   checkpoints + anchored-feature (BPFO/BPFI energy) distributions by bearing;
   data-driven discussion, no speculation beyond measurements.
6. Hierarchical bootstrap: resample folds, then tasks within folds (seed-averaged
   cells), for headline margins; limitations stated (6 folds, KA04 repeats).
8. Fix Section 2 residual sentence and whole-paragraph bold.
9. Abstract: 32.45% (trained on target condition, held-out bearings) and 36.00%
   (AdaBN, source-trained) labelled as preliminary-audit settings, <=250 words.
10. Cover letter: explicit measurement-science contribution statement.
Gate reference: new dataset margin >=~5pp with interval excluding 0 supports
method claim; otherwise rewrite as evaluation-protocol study, reported as-is.
No repeated tuning for appearance; PU development of method stated.

# Measuring bearing diagnosis on unseen bearings and conditions: double hold-out evaluation with fault-frequency anchoring

Code and results for diagnosing unseen bearings under unseen operating conditions.

This repository accompanies a manuscript submitted to *Measurement* (MEAS-S-26-42432). It contains
the experiment scripts, the raw per-unit results, and the experiment reports.
Raw vibration data are **not** redistributed here; all datasets are public
(see below).

## What is evaluated

Standard cross-condition bearing diagnosis holds out an operating condition but
shares the same physical bearings between training and test, so a model can
succeed by recognising individual bearings. We evaluate under a **double
hold-out**: the test bearings and the test operating condition are both unseen
during training, with rotating held-out bearing triples (PU, healthy K001-K006)
and leave-one-bearing-model-out folds (HUST).

The proposed method combines:

1. **Fault-frequency anchoring** — envelope-spectrum features anchored to the
   speed-scaling BPFO/BPFI harmonic neighbourhoods (order-domain centres).
2. **Fingerprint-destroying augmentation** — random frequency-band masking
   and amplitude scaling in the waveform FFT domain and same-class
   cross-bearing mixup.
3. **AdaBN** — test-time batch-norm re-estimation on an unlabelled pool from
   the target condition (non-held-out bearings).

A gradient-reversal bearing-identity adversary was evaluated in a factorial
ablation; it would add +1.80 pp on PU but is not part of the proposed method
(see below).

Baselines: source-only, AdaBN, CORAL, DANN, GroupDRO, IRM, MixStyle,
envelope-spectrum CNN, anchored ridge / random forest / SVM, and
DANN + anchoring. IRM and MixStyle are our implementations following the
original papers, not official reproductions.

## Headline results (revision-2 folds)

Balanced accuracy, mean over folds × tasks × seeds:

| Dataset | Proposed | Strongest baseline | Margin |
|---|---|---|---|
| PU (108 runs/method) | **72.92%** | anchored random forest 65.63% | **+7.29 pp** |
| HUST (60 runs/method, nominal shaft freq. per load) | **82.71%** | anchored random forest 86.91% (DANN + anchoring 76.70%) | **-4.21 pp vs RF; +6.01 vs DANN+anch.** |
| CWRU (36 runs/method, earlier variant incl. adversary) | 76.20% | DANN 74.18% | +2.02 pp (same direction only) |

Ablations on PU: removing anchoring −27.05 pp; removing augmentation
−7.13 pp; removing AdaBN/pool −3.72 pp. Worst PU fold: 37.31%.
Factorial ablation: neither augmentation nor adversary 65.79%,
augmentation only (proposed) 72.92%, adversary only 66.43%, both 74.72%.

Shaft-speed sensitivity (paired within trained models): ±1% speed-assumption
error costs about 0.6 pp on average, ±3% about 8-15 pp and ±5% about
12-17 pp, so deployment requires shaft speed known to about 1%.

Measurement uncertainty (GUM-style budget for the PU mean): seed
repeatability 0.06 pp, bearing-to-bearing dispersion 8.70 pp, shaft-speed
term 0.36 pp, finite-sample term 0.18 pp; combined standard uncertainty
8.71 pp, expanded interval (k = 2) 55.5-90.4%. Bearing dispersion dominates.

Caveats: PU was used during method development; HUST hold-out is by bearing
model (identity confounded with model), its condition axis is load, shaft
frequency is nominal per load (24.9/24.2/22.9 Hz; per-file estimates had
clustered outliers, 12/45 outside 22.6-24.9 Hz), and records came from a segmented mirror
verified against the publisher manifest. CWRU diameter hold-out is a
pseudo-bearing hold-out.

## Data sources (public, not included)

- **Paderborn University (PU) bearing data** — real-damage bearings plus
  healthy K001-K006, 4 operating conditions, 64 kHz vibration. Download from
  the Paderborn University bearing data centre (KAt DataCenter).
- **HUST bearing data** (Thuan & Hong 2023, Hanoi University of Science and
  Technology) — Mendeley Data doi:10.17632/cbv7jyx4p9, CC-BY-4.0.
- **Case Western Reserve University (CWRU) bearing data** — drive-end,
  normal/inner/outer, loads 0-3, fault diameters 0.007/0.014/0.021 in.

## Files

- `run_rev2.py` / `revision2_results.jsonl` — revision-2 PU runs
  (2,160 main + 648 shaft-speed units, K006 folds, added baselines).
- `run_hust.py` / `hust_results.jsonl` — HUST double hold-out (300 units).
- `analyze_final.py` / `revision2_analysis.txt` — recomputation, paired
  margins, hierarchical bootstrap and uncertainty budget.
- `DESIGN.md` — revision-2 design written before running.
- `run_full.py` / `results.json` / `report.md` — earlier full study
  (PU previous folds + CWRU, 1,296 units).
- `supplementary_report.md` / `supplementary_results.jsonl`,
  `queue2_report.md` / `queue2_results.jsonl` — earlier supplementary
  controls under the previous folds (superseded for PU headline numbers).

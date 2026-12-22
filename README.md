# Measuring bearing diagnosis on unseen bearings and conditions: double hold-out evaluation with fault-frequency anchoring

Code and results for diagnosing unseen bearings under unseen operating conditions.

This repository accompanies a manuscript prepared for submission to *Measurement*. It contains
the full experiment script, the raw per-unit results, and the experiment report.
Raw vibration data are **not** redistributed here; both datasets are public
(see below).

## What is evaluated

Standard cross-condition bearing diagnosis holds out an operating condition but
shares the same physical bearings between training and test, so a model can
succeed by recognising individual bearings. We evaluate under a **double
hold-out**: the test bearings and the test operating condition are both unseen
during training, with rotating held-out bearing triples (PU) / fault diameters
(CWRU).

The method combines two components:

1. **Fault-frequency anchoring** — envelope-spectrum features anchored to the
   speed-scaling BPFO/BPFI harmonic neighbourhoods (order-domain centres).
2. **Fingerprint-destroying augmentation** — random frequency-band masking
   and amplitude scaling in the waveform FFT domain and same-class
   cross-bearing mixup. A gradient-reversal bearing-identity adversary is
   also trained, but the factorial ablation below shows it adds no clear
   gain beyond the augmentation, so it is not claimed as effective. Light
   test-time AdaBN uses an unlabelled pool from the target condition
   (non-held-out bearings).

Baselines: source-only, AdaBN, CORAL, DANN, anchored-feature ridge regression,
and GroupDRO (grouped by bearing). Ablations remove each of the two components.

## Headline results

Balanced accuracy, mean over folds × tasks × seeds (see `report.md` for the
full tables, per-task breakdown, paired wins and worst folds):

| Dataset | Method | Strongest baseline | Margin |
|---|---|---|---|
| PU (972 units) | **70.90%** | anchored ridge 58.24% | **+12.66 pp** |
| CWRU (324 units) | **76.20%** | DANN 74.18% | +2.02 pp (same direction only) |

Ablations on PU: removing anchoring −23.03 pp; removing augmentation +
adversarial −10.06 pp. Worst PU fold: 42.76%.

## Supplementary controls (1,152 + 324 units)

Anchored-feature baselines on PU (108 runs each) reach at most 58.52%
(DANN + anchored features); the method leads the strongest of them by
+12.38 pp (wins 86/108, bootstrap interval [8.15, 16.58] pp). Removing
AdaBN and the target pool gives 62.12% on PU (−8.78 pp) but 77.84% on
CWRU (above the method's 76.20%), so that component is dataset-dependent.
Shortening the anchored segment to 0.25 s gives 60.70% and to 64 ms
48.28%, so deployment needs about one second of signal.

A 2×2 factorial ablation (PU, anchoring and AdaBN fixed, 108 runs per
cell) attributes the gain to the augmentation: neither component 60.85%,
augmentation only 70.25% (+9.40 pp alone, interval [6.46, 12.78]),
adversary only 62.60% (+1.75 pp), both 70.90%. The adversary's marginal
gain on top of augmentation is +0.65 pp (interval [−0.72, 2.15], including
zero), so it is not claimed as effective.

Shaft-speed sensitivity: a ±1% speed-assumption error costs about
1.6 pp, ±3% about 12 pp and ±5% about 16 pp, so deployment requires
shaft speed known to about 1%.

CWRU caveat: each class/diameter has a single physical bearing, so diameter
hold-out is a pseudo-bearing hold-out; CWRU is same-direction corroboration,
not evidence of the same strength as PU.

## Data sources (public, not included)

- **Paderborn University (PU) bearing data** — real-damage bearings,
  4 operating conditions (A=N15_M07_F10, B=N09_M07_F10, C=N15_M01_F10,
  D=N15_M07_F04), 64 kHz vibration. Download from the Paderborn University
  bearing data centre (KAt DataCenter).
- **Case Western Reserve University (CWRU) bearing data** — drive-end,
  normal/inner/outer, loads 0–3, fault diameters 0.007/0.014/0.021 in.
  Download from the CWRU Bearing Data Center.

## Reproducing

Requirements: Python 3.12, PyTorch, NumPy, SciPy.

1. Download the PU data and place the extracted `.mat` files under
   `../data/` relative to `run_full.py` (the script builds/reuses a window
   cache `_cache_pu_4096.npz`; delete the cache if the data change).
   Place the CWRU drive-end `.mat` files under `./cwru_data/`.
2. Run:

   ```bash
   python run_full.py --dataset both
   ```

   Options: `--dataset pu|cwru|both`, `--smoke`, `--variants a,b`,
   `--folds 0,1`, `--tasks 'A>B'`, `--seeds 0`.

The run is incremental: each completed unit is written to `results.json`
immediately and `report.md` is regenerated, so an interrupted run resumes by
skipping finished units. The full run is 1,296 units (PU 972 + CWRU 324) and
was executed on a local CPU.

## Files

- `run_full.py` — full experiment script (protocol, baselines, method, ablations).
- `results.json` — raw per-unit results for all 1,296 units.
- `report.md` — pre-specified criteria and full result tables (in Chinese).
- `supplementary_report.md` / `supplementary_results.jsonl` — supplementary
  controls (1,152 units: anchored-feature baselines, no-AdaBN, segment length).
- `queue2_report.md` / `queue2_results.jsonl` — factorial augmentation vs
  adversary ablation and shaft-speed sensitivity (324 units).

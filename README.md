# unseen-bearing-diagnosis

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
2. **Fingerprint-destroying augmentation + bearing-adversarial training** —
   random frequency-band masking and amplitude scaling in the waveform FFT
   domain, same-class cross-bearing mixup, and a gradient-reversal head that
   penalises bearing-identity information. Light test-time AdaBN uses an
   unlabelled pool from the target condition (non-held-out bearings).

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
- `report.md` — preregistered criteria and full result tables (in Chinese).

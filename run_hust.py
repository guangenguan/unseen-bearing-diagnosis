#!/usr/bin/env python3
"""Hanoi HUST double hold-out: leave-one-bearing-model-out (6204-6208) x load tasks.
Data: HF mirror segments of Mendeley cbv7jyx4p9 (original .mat blocked by Cloudflare,
retried 2026-12-23, still blocked). Shaft frequency not in mirror and per-file
estimates were unreliable (12/45 outside 22.6-24.9 Hz, clustered), so a single
nominal shaft frequency per load is used: 0W 24.9, 200W 24.2, 400W 22.9 Hz.
Classes N/I/O only. Variants: abl_aug_only (proposed), dann_anch, env_cnn, rf_anch, source.
5 folds x 4 tasks (0>400,400>0,0>200,200>0 W) x 3 seeds = 60/variant.
Windows 4096 @51.2kHz, caps train192/test192/pool96 per bearing-condition as PU.
Train: source load, non-held models, first half of windows; test: target load,
held model, second half; pool: target load, non-held, first half.
"""
import os, sys, json, time, ast, csv, zlib
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "full_run"))
import run_full as rf
import run_rev2 as rr

CACHE = HERE / "hust_cache"; CACHE.mkdir(exist_ok=True)
MODELS = ["6204", "6205", "6206", "6207", "6208"]
GEOM = {  # BPFO, BPFI, BSF orders from dimensions in Thuan & Hong 2023
 "6204": (3.09, 4.91, 2.09), "6205": (3.59, 5.41, 2.37), "6206": (3.62, 5.38, 2.46),
 "6207": (3.57, 5.43, 2.33), "6208": (3.60, 5.40, 2.41)}
TASKS = [("0", "400"), ("400", "0"), ("0", "200"), ("200", "0")]
VARIANTS = ["abl_aug_only", "dann_anch", "env_cnn", "rf_anch", "source"]
RESULTS = HERE / "hust_results.jsonl"

def estimate_shaft(sig, fs=51200):
    x = sig - sig.mean(); n = len(x); win = np.hanning(n)
    spec = np.fft.rfft(x * win); freqs = np.fft.rfftfreq(n, 1 / fs)
    H = np.zeros_like(spec); bp = (freqs >= 800) & (freqs <= 12000)
    H[bp] = 2 * spec[bp]
    env = np.abs(np.fft.irfft(H, n)); env -= env.mean()
    espec = np.abs(np.fft.rfft(env * win)) ** 2
    m = (freqs >= 15) & (freqs <= 35)
    return float(freqs[m][np.argmax(espec[m])])

def build():
    meta_p = CACHE / "meta.npz"
    if meta_p.exists():
        d = np.load(meta_p, allow_pickle=True)
        return {k: d[k] for k in d.files}
    csv_path = HERE.parent / "hust_data/hanoi_hf_mirror/HUST.csv"
    segs = {}  # filename -> {idx: array}
    info = {}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["fault_type"] not in ("NORMAL", "IR", "OR"):
                continue
            fn = row["filename"]
            segs.setdefault(fn, {})[int(row["segment_idx"])] = np.array(
                ast.literal_eval(row["vibration_raw"]), dtype=np.float64)
            info[fn] = (row["fault_type"], row["bearing_type"],
                        row["load_condition"].replace("W", ""))
    print(f"files {len(segs)}", flush=True)
    X, A, E, y, bearing, cond, half = [], [], [], [], [], [], []
    shaft_rec = {}
    cls_map = {"NORMAL": 0, "OR": 1, "IR": 2}  # match PU: healthy, outer, inner
    for fn in sorted(segs):
        fault, model, load = info[fn]
        sig = np.concatenate([segs[fn][i] for i in sorted(segs[fn])])
        shaft = {"0": 24.9, "2": 24.2, "4": 22.9}[fn.split(".")[0][-1]]
        shaft_rec[fn] = shaft
        bpfo, bpfi, bsf = GEOM[model]
        nwin = len(sig) // 4096
        w = sig[:nwin * 4096].reshape(nwin, 4096)
        w = (w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-8)
        nseg = max(1, len(sig) // 51200)
        a_feats, e_feats = [], []
        for si in range(nseg):
            seg = sig[si * 51200:(si + 1) * 51200]
            if len(seg) < 51200:
                seg = np.pad(seg, (0, 51200 - len(seg)))
            a_feats.append(rf.seg_anchored(seg, 51200, shaft, bpfo, bpfi, bsf, (800, 12000)))
            e_feats.append(rr.env_spectrum_seg(seg, 51200, shaft))
        seg_idx = np.minimum((np.arange(nwin) * 4096) // 51200, nseg - 1)
        X.append(w.astype(np.float32)); A.append(np.array(a_feats)[seg_idx])
        E.append(np.array(e_feats)[seg_idx])
        y += [cls_map[fault]] * nwin
        bearing += [f"{fault}_{model}"] * nwin
        cond += [load] * nwin
        half += [0] * (nwin // 2) + [1] * (nwin - nwin // 2)
        print(fn, fault, model, load, f"shaft={shaft:.2f}Hz win={nwin}", flush=True)
    out = dict(X=np.concatenate(X), anchored=np.concatenate(A), env=np.concatenate(E),
               y=np.array(y), bearing=np.array(bearing), cond=np.array(cond),
               half=np.array(half))
    np.savez(meta_p, **out)
    (CACHE / "shaft_freq.json").write_text(json.dumps(shaft_rec, indent=1))
    print("hust cache", out["X"].shape, flush=True)
    return out

def split(d, fold_i, task):
    model = MODELS[fold_i]; src, tgt = task
    held = np.array([b.endswith(model) for b in d["bearing"]])
    def pick(mask, cap, tag):
        out = []
        for b in sorted(set(d["bearing"].tolist())):
            idx = np.where(mask & (d["bearing"] == b))[0]
            if len(idx):
                out.append(rf.subsample(idx, cap, f"hust|{tag}|{b}"))
        return np.concatenate(out)
    tr = pick((d["cond"] == src) & ~held & (d["half"] == 0), 192, f"tr{src}")
    te = pick((d["cond"] == tgt) & held & (d["half"] == 1), 192, f"te{tgt}")
    pool = pick((d["cond"] == tgt) & ~held & (d["half"] == 0), 96, f"pool{tgt}")
    return tr, te, pool

def main():
    import argparse
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--build", action="store_true"); a = ap.parse_args()
    d = build()
    if a.build:
        return
    rr.DATA.update(dict(X=d["X"], anchored=d["anchored"], env=d["env"],
                        y=d["y"].astype(np.int64), bearing=d["bearing"]))
    units = [(v, fi, t, s) for s in rf.SEEDS for fi in range(5)
             for t in TASKS for v in VARIANTS]
    done = set()
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    def key(u):
        return f"hust|{u[0]}|f{u[1]}|{u[2][0]}>{u[2][1]}|s{u[3]}"
    todo = [u for u in units if key(u) not in done]
    print(f"hust planned={len(units)} done={len(done)} todo={len(todo)}", flush=True)
    # sequential in-process (data already loaded; queue PU uses CPU - run after PU)
    with open(RESULTS, "a") as fh:
        for u in todo:
            v, fi, t, s = u; t0 = time.time()
            tr, te, pool = split(d, fi, t)
            m = rr.train_eval(v, tr, te, pool, s)
            m["secs"] = round(time.time() - t0, 1)
            m["n_train"] = int(len(tr)); m["n_pool"] = int(len(pool))
            fh.write(json.dumps({"key": key(u), **m}) + "\n"); fh.flush(); os.fsync(fh.fileno())
            print(key(u), m["bacc"], m["secs"], flush=True)
    print("HUST DONE", flush=True)

if __name__ == "__main__":
    main()

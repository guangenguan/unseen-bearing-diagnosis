#!/usr/bin/env python3
"""Revision-2 PU experiments: K006 folds, added baselines, controls, split ablation,
speed error via method checkpoints. Design: DESIGN.md. 2 workers, fsync per unit,
resume skips done. Never kill a running process."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, json, math, shutil, sys, time, zipfile, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "full_run"))
import run_full as rf  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

# ---- new folds with K006 ----
REAL = {0: ["K001", "K002", "K003", "K004", "K005", "K006"],
        1: ["KA04", "KA15", "KA16", "KA22", "KA30"],
        2: ["KI04", "KI14", "KI16", "KI17", "KI18", "KI21"]}
BEARINGS = [b for c in range(3) for b in REAL[c]]
B2C = {b: c for c, bs in REAL.items() for b in bs}
FOLDS = [[REAL[0][i], REAL[1][i % 5], REAL[2][i]] for i in range(6)]
RESULTS = HERE / "results.jsonl"
CKPT = HERE / "ckpt"; CKPT.mkdir(exist_ok=True)
SPEED_FACTORS = [0.95, 0.97, 0.99, 1.01, 1.03, 1.05]

# variant config: input wave/env, anchored, aug, adv, da
CFG = {
 "source":          dict(inp="wave", anch=False, aug=False, adv=False, da="none"),
 "adabn":           dict(inp="wave", anch=False, aug=False, adv=False, da="adabn"),
 "coral":           dict(inp="wave", anch=False, aug=False, adv=False, da="coral"),
 "dann":            dict(inp="wave", anch=False, aug=False, adv=False, da="dann"),
 "groupdro":        dict(inp="wave", anch=False, aug=False, adv=False, da="groupdro"),
 "anchored_ridge":  dict(inp="none", anch=True,  aug=False, adv=False, da="ridge"),
 "method_full":     dict(inp="wave", anch=True,  aug=True,  adv=True,  da="adabn"),
 "abl_no_anchored": dict(inp="wave", anch=False, aug=True,  adv=False, da="adabn"),
 "abl_no_augadv":   dict(inp="wave", anch=True,  aug=False, adv=False, da="adabn"),
 "env_cnn":         dict(inp="env",  anch=False, aug=False, adv=False, da="none"),
 "rf_anch":         dict(inp="none", anch=True,  aug=False, adv=False, da="rf"),
 "svm_anch":        dict(inp="none", anch=True,  aug=False, adv=False, da="svm"),
 "irm":             dict(inp="wave", anch=False, aug=False, adv=False, da="irm"),
 "mixstyle":        dict(inp="wave", anch=False, aug=False, adv=False, da="mixstyle"),
 "dann_anch":       dict(inp="wave", anch=True,  aug=False, adv=False, da="dann"),
 "method_no_adabn": dict(inp="wave", anch=True,  aug=True,  adv=False, da="none"),
 "method_anch025":  dict(inp="wave", anch=True,  aug=True,  adv=False, da="adabn", seg="025"),
 "ridge_anch025":   dict(inp="none", anch=True,  aug=False, adv=False, da="ridge", seg="025"),
 "abl_aug_only":    dict(inp="wave", anch=True,  aug=True,  adv=False, da="adabn"),
 "abl_adv_only":    dict(inp="wave", anch=True,  aug=False, adv=True,  da="adabn"),
}
MAIN_VARIANTS = list(CFG)

# ---------------- extended cache (old windows + K006) ----------------
def load_meta_old():
    with zipfile.ZipFile(rf.PU_CACHE) as z:
        meta = {}
        for k in ("y", "cond", "bearing", "rep"):
            with z.open(f"{k}.npy") as f:
                meta[k] = np.load(f, allow_pickle=True)
    return meta

def build_ext():
    """Append K006 windows/anchored to copies of existing caches. Returns meta ext."""
    meta_path = HERE / "meta_ext.npz"
    if meta_path.exists() and (HERE / "X_ext.npy").exists() and (HERE / "anchored_ext.npy").exists():
        d = np.load(meta_path, allow_pickle=True)
        return {k: d[k] for k in d.files}
    k006 = sorted((rf.PU_ROOT / "K006").glob("*.mat"))
    assert len(k006) == 80, f"K006 files {len(k006)} != 80"
    meta = load_meta_old()
    code2shaft = {code: shaft for code, shaft in rf.PU_CONDS.values()}
    rows_x, rows_a, m = [], [], dict(y=[], cond=[], bearing=[], rep=[])
    for p in k006:
        code, b, r = rf.PAT.match(p.name).groups()
        assert b == "K006" and code in code2shaft, p
        s = rf.pu_load_signal(p)
        nwin = len(s) // 4096
        w = s[:nwin * 4096].reshape(nwin, 4096)
        w = (w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-8)
        rows_x.append(w.astype(np.float32))
        nseg = max(1, len(s) // 64000)
        seg_feats = []
        for si in range(nseg):
            seg = s[si * 64000:(si + 1) * 64000]
            if len(seg) < 64000:
                seg = np.pad(seg, (0, 64000 - len(seg)))
            seg_feats.append(rf.seg_anchored(seg, 64000, code2shaft[code],
                                              3.054, 4.946, 1.997, (800, 12000)))
        seg_idx = np.minimum((np.arange(nwin) * 4096) // 64000, nseg - 1)
        rows_a.append(np.array(seg_feats)[seg_idx])
        m["y"] += [0] * nwin; m["cond"] += [code] * nwin
        m["bearing"] += [b] * nwin; m["rep"] += [int(r)] * nwin
    X_new = np.concatenate(rows_x); A_new = np.concatenate(rows_a)
    # X_ext: copy old memmap file then append
    src = HERE.parent / "supplementary" / "X_pu.npy"
    dst = HERE / "X_ext.npy"
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as f:
        f.seek(0, 2); f.write(X_new.tobytes())
    # fix npy header shape
    import numpy.lib.format as fmt
    with open(dst, "r+b") as f:
        version = fmt.read_magic(f)
        shape, fortran, descr = fmt._read_array_header(f, version)
        assert shape == (79542, 4096), shape
        header = fmt.header_data_from_array_1_0(
            np.empty((79542 + len(X_new), 4096), dtype=np.float32))
        f.seek(0); fmt.write_array_header_1_0(f, header)
    A_old = np.load(rf.ANCHORED_CACHE)["anchored"]
    np.save(HERE / "anchored_ext.npy", np.concatenate([A_old, A_new]).astype(np.float32))
    ext = dict(y=np.concatenate([meta["y"], np.array(m["y"])]),
               cond=np.concatenate([meta["cond"], np.array(m["cond"])]),
               bearing=np.concatenate([meta["bearing"], np.array(m["bearing"])]),
               rep=np.concatenate([meta["rep"], np.array(m["rep"])]))
    np.savez(meta_path, **ext)
    print(f"ext built: +{len(X_new)} K006 windows, total {len(ext['y'])}", flush=True)
    return ext

def split_idx(meta, fold_i, task):
    code2letter = {code: letter for letter, (code, _) in rf.PU_CONDS.items()}
    cond = np.array([code2letter[c] for c in meta["cond"]])
    src, tgt = task
    hold = np.isin(meta["bearing"], FOLDS[fold_i])
    def pick(mask, cap, tag):
        out = []
        for b in BEARINGS:
            idx = np.where(mask & (meta["bearing"] == b))[0]
            if len(idx):
                out.append(rf.subsample(idx, cap, f"pu|{tag}|{b}"))
        return np.concatenate(out)
    tr = pick((cond == src) & ~hold & (meta["rep"] <= 10), rf.PU_CAP["train"], f"tr{src}")
    te = pick((cond == tgt) & hold & (meta["rep"] > 10), rf.PU_CAP["test"], f"te{tgt}")
    pool = pick((cond == tgt) & ~hold & (meta["rep"] <= 10), rf.PU_CAP["pool"], f"pool{tgt}")
    return tr, te, pool

def needed_windows(meta):
    need = set()
    for fi in range(6):
        for t in rf.PU_TASKS:
            for idx in split_idx(meta, fi, t):
                need.update(idx.tolist())
    return np.array(sorted(need))

def env_spectrum_seg(seg, fs, shaft):
    """Log envelope power on order axis 0-30, 512 bins. Same band-pass as anchored."""
    x = seg - seg.mean(); n = len(x); win = np.hanning(n)
    spec = np.fft.rfft(x * win); freqs = np.fft.rfftfreq(n, 1 / fs)
    H = np.zeros_like(spec); bp = (freqs >= 800) & (freqs <= 12000)
    H[bp] = 2 * spec[bp]
    env = np.abs(np.fft.irfft(H, n)); env = env - env.mean()
    espec = np.abs(np.fft.rfft(env * win)) ** 2
    orders = freqs / shaft
    tot = espec[(orders >= 0.5) & (orders <= 30)].sum() + 1e-20
    bins = np.linspace(0, 30, 513)
    idx = np.clip(np.digitize(orders, bins) - 1, 0, 511)
    out = np.zeros(512)
    np.add.at(out, idx, espec)
    return np.log10(out / tot + 1e-12).astype(np.float32)

def build_aux(meta, need):
    """env spectra, 0.25s anchored, speed-factor anchored for needed windows."""
    caches = {"env": HERE / "env_ext.npy", "025": HERE / "anchored025_ext.npy"}
    for f in SPEED_FACTORS:
        caches[f"sp{f}"] = HERE / f"anchored_speed{f}_ext.npy"
    if all(p.exists() for p in caches.values()):
        return {k: np.load(p, mmap_mode="r") for k, p in caches.items()}
    N = len(meta["y"])
    arrs = {"env": np.full((N, 512), np.nan, np.float32),
            "025": np.full((N, 20), np.nan, np.float32)}
    for f in SPEED_FACTORS:
        arrs[f"sp{f}"] = np.full((N, 20), np.nan, np.float32)
    need_set = set(need.tolist())
    code2shaft = {code: shaft for code, shaft in rf.PU_CONDS.values()}
    # file -> global window offset: old files in sorted order then K006 appended sorted
    old_files = sorted(p for p in rf.PU_ROOT.rglob("*.mat")
                       if rf.PAT.match(p.name) and rf.PAT.match(p.name).group(2) != "K006"
                       and rf.PAT.match(p.name).group(2) in B2C
                       and rf.PAT.match(p.name).group(1) in code2shaft)
    k006_files = sorted((rf.PU_ROOT / "K006").glob("*.mat"))
    # counts per (cond,bearing,rep) from meta for offsets
    from collections import Counter
    cnt = Counter(zip(meta["cond"].tolist(), meta["bearing"].tolist(),
                      meta["rep"].astype(int).tolist()))
    offset = 0; t0 = time.time()
    for fi, p in enumerate(old_files + k006_files):
        code, b, r = rf.PAT.match(p.name).groups()
        nwin = cnt[(code, b, int(r))]
        idxs = [i for i in range(offset, offset + nwin) if i in need_set]
        if idxs:
            s = rf.pu_load_signal(p)
            assert len(s) // 4096 == nwin, (p, len(s), nwin)
            shaft = code2shaft[code]
            seg_cache = {}
            for gi in idxs:
                wi = gi - offset
                si = min((wi * 4096) // 64000, max(1, len(s) // 64000) - 1)
                if ("env", si) not in seg_cache:
                    seg = s[si * 64000:(si + 1) * 64000]
                    if len(seg) < 64000:
                        seg = np.pad(seg, (0, 64000 - len(seg)))
                    seg_cache[("env", si)] = env_spectrum_seg(seg, 64000, shaft)
                    for f in SPEED_FACTORS:
                        seg_cache[(f, si)] = rf.seg_anchored(
                            seg, 64000, shaft * f, 3.054, 4.946, 1.997, (800, 12000))
                arrs["env"][gi] = seg_cache[("env", si)]
                for f in SPEED_FACTORS:
                    arrs[f"sp{f}"][gi] = seg_cache[(f, si)]
                si25 = (wi * 4096) // 16000
                if ("025", si25) not in seg_cache:
                    seg = s[si25 * 16000:(si25 + 1) * 16000]
                    if len(seg) < 16000:
                        seg = np.pad(seg, (0, 16000 - len(seg)))
                    seg_cache[("025", si25)] = rf.seg_anchored(
                        seg, 64000, shaft, 3.054, 4.946, 1.997, (800, 12000))
                arrs["025"][gi] = seg_cache[("025", si25)]
        offset += nwin
        if (fi + 1) % 200 == 0:
            print(f"aux files {fi+1} elapsed {time.time()-t0:.0f}s", flush=True)
    assert offset == N, (offset, N)
    for k, a in arrs.items():
        assert not np.isnan(a[need]).any(), k
        np.save(caches[k], a)
    print(f"aux built need={len(need)} elapsed {time.time()-t0:.0f}s", flush=True)
    return {k: np.load(p, mmap_mode="r") for k, p in caches.items()}

DATA = {}
def load_all():
    meta = build_ext()
    need = needed_windows(meta)
    print(f"needed windows {len(need)}/{len(meta['y'])}", flush=True)
    aux = build_aux(meta, need)
    code2letter = {code: letter for letter, (code, _) in rf.PU_CONDS.items()}
    DATA["meta"] = meta
    DATA["X"] = np.load(HERE / "X_ext.npy", mmap_mode="r")
    DATA["anchored"] = np.load(HERE / "anchored_ext.npy", mmap_mode="r")
    DATA.update(aux)
    DATA["y"] = meta["y"].astype(np.int64)
    DATA["bearing"] = meta["bearing"]
    print("data loaded", DATA["X"].shape, flush=True)

# ---------------- model ----------------
class MixStyle(nn.Module):
    def __init__(self, p=0.5, alpha=0.1):
        super().__init__(); self.p = p; self.alpha = alpha
    def forward(self, x, gen):
        if not self.training or torch.rand((), generator=gen) > self.p:
            return x
        mu = x.mean(dim=2, keepdim=True); var = x.var(dim=2, keepdim=True)
        sig = (var + 1e-6).sqrt()
        x_norm = (x - mu) / sig
        perm = torch.randperm(x.size(0), generator=gen)
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((x.size(0), 1, 1))
        mu_mix = lam * mu + (1 - lam) * mu[perm]
        sig_mix = lam * sig + (1 - lam) * sig[perm]
        return x_norm * sig_mix + mu_mix

class Net2(nn.Module):
    def __init__(self, cfg, n_bear):
        super().__init__()
        self.cfg = cfg
        def blk(i, o, k, s):
            return nn.Sequential(nn.Conv1d(i, o, k, s, k // 2), nn.BatchNorm1d(o),
                                 nn.ReLU(), nn.MaxPool1d(2))
        self.blk1 = blk(1, 16, 64, 16) if cfg["inp"] == "wave" else blk(1, 16, 15, 2)
        self.rest = nn.Sequential(blk(16, 32, 5, 1), blk(32, 64, 5, 1), blk(64, 64, 3, 1),
                                  nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.mixstyle = MixStyle() if cfg["da"] == "mixstyle" else None
        if cfg["anch"]:
            self.anch = nn.Sequential(nn.Linear(20, 32), nn.BatchNorm1d(32), nn.ReLU(),
                                      nn.Dropout(0.3))
            self.fuse = nn.Sequential(nn.Linear(96, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                      nn.Dropout(0.3))
        self.cls = nn.Linear(64, 3)
        self.bear_head = nn.Linear(64, n_bear)
        self.dom_head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
    def hidden(self, x, a, gen=None):
        h = self.blk1(x)
        if self.mixstyle is not None and gen is not None:
            h = self.mixstyle(h, gen)
        h = self.rest(h)
        if self.cfg["anch"]:
            h = self.fuse(torch.cat([h, self.anch(a)], 1))
        return h
    def forward(self, x, a, gen=None):
        h = self.hidden(x, a, gen)
        return self.cls(h), h

def augment_wave_vec(x, gen):
    n, _, L = x.shape
    spec = torch.fft.rfft(x[:, 0], dim=1); nb = spec.shape[1]
    do = torch.rand(n, generator=gen) < 0.7
    w = ((0.05 + 0.10 * torch.rand(n, generator=gen)) * nb).long()
    s = (torch.rand(n, generator=gen) * (nb - w).clamp(min=1)).long()
    cols = torch.arange(nb).unsqueeze(0)
    mask = ~((cols >= s.unsqueeze(1)) & (cols < (s + w).unsqueeze(1)) & do.unsqueeze(1))
    x = torch.fft.irfft(spec * mask.float(), n=L, dim=1).unsqueeze(1)
    scale = 0.7 + 0.7 * torch.rand(n, 1, 1, generator=gen)
    return x * scale

def mixup_vec(x, a, y, bear, gen):
    n = len(y); idx = np.arange(n)
    yn, bn = y.numpy(), bear.numpy()
    rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=gen)))
    for i in range(n):
        cand = np.where((yn == yn[i]) & (bn != bn[i]))[0]
        if len(cand):
            idx[i] = cand[rng.integers(len(cand))]
    lam = 0.3 + 0.4 * torch.rand(n, 1, 1, generator=gen)
    idx_t = torch.tensor(idx)
    return lam * x + (1 - lam) * x[idx_t], lam[:, 0] * a + (1 - lam[:, 0]) * a[idx_t]

def train_eval(variant, tr, te, pool, seed, save_ckpt_key=None):
    cfg = CFG[variant]
    ytr, yte = DATA["y"][tr], DATA["y"][te]
    anch_all = DATA["025"] if cfg.get("seg") == "025" else DATA["anchored"]
    if cfg["da"] in ("ridge", "rf", "svm"):
        Xtr = np.asarray(anch_all[tr], dtype=np.float64)
        Xte = np.asarray(anch_all[te], dtype=np.float64)
        if cfg["da"] == "ridge":
            pred = rf.ridge_pred(Xtr, ytr, Xte)
        else:
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            if cfg["da"] == "rf":
                from sklearn.ensemble import RandomForestClassifier
                clf = RandomForestClassifier(n_estimators=300, random_state=seed,
                                             n_jobs=1, class_weight="balanced")
            else:
                from sklearn.svm import SVC
                clf = SVC(C=1.0, gamma="scale", class_weight="balanced")
            clf.fit((Xtr - mu) / sd, ytr)
            pred = clf.predict((Xte - mu) / sd)
        return rf.metrics(yte, pred)
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    mu = np.asarray(anch_all[tr]).mean(0); sd = np.asarray(anch_all[tr]).std(0) + 1e-9
    inp_all = DATA["env"] if cfg["inp"] == "env" else DATA["X"]
    if cfg["inp"] == "env":
        emu = np.asarray(inp_all[tr]).mean(0); esd = np.asarray(inp_all[tr]).std(0) + 1e-9
    def tensors(idx):
        x = torch.tensor(np.asarray(inp_all[idx]), dtype=torch.float32)
        if cfg["inp"] == "env":
            x = (x - torch.tensor(emu, dtype=torch.float32)) / torch.tensor(esd, dtype=torch.float32)
        x = x.unsqueeze(1)
        a = torch.tensor((np.asarray(anch_all[idx]) - mu) / sd, dtype=torch.float32)
        return x, a
    Xtr, Atr = tensors(tr); Xte, Ate = tensors(te); Xpool, Apool = tensors(pool)
    ytr_t = torch.tensor(ytr)
    bear_tr = DATA["bearing"][tr]
    train_bearings = sorted(set(bear_tr.tolist()))
    bid = torch.tensor([train_bearings.index(b) for b in bear_tr])
    n_groups = len(train_bearings)
    cw = torch.tensor([len(ytr) / (3 * max((ytr == c).sum(), 1)) for c in range(3)],
                      dtype=torch.float32)
    net = Net2(cfg, n_groups)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    q = torch.ones(n_groups) / n_groups
    epochs, batch = rf.PU_EPOCHS, rf.PU_BATCH
    total_steps = epochs * math.ceil(len(ytr) / batch); step = 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(ytr), generator=gen)
        for idx in perm.split(batch):
            xb, ab = Xtr[idx], Atr[idx]
            yb, bb = ytr_t[idx], bid[idx]
            if cfg["aug"]:
                xb = augment_wave_vec(xb, gen)
                xb, ab = mixup_vec(xb, ab, yb, bb, gen)
            logits, h = net(xb, ab, gen)
            if cfg["da"] == "groupdro":
                per = F.cross_entropy(logits, yb, weight=cw, reduction="none")
                gl = torch.zeros(n_groups); present = torch.zeros(n_groups, dtype=torch.bool)
                for g in range(n_groups):
                    m = bb == g
                    if m.any():
                        gl[g] = per[m].mean(); present[g] = True
                with torch.no_grad():
                    q = q * torch.exp(0.05 * gl.detach()); q = q / q.sum()
                loss = (q[present] * gl[present]).sum() / q[present].sum()
            elif cfg["da"] == "irm":
                loss = F.cross_entropy(logits, yb, weight=cw)
                pen = 0.0; ng = 0
                for g in range(n_groups):
                    m = bb == g
                    if m.sum() >= 2:
                        scale = torch.ones(1, requires_grad=True)
                        lg = F.cross_entropy(logits[m] * scale, yb[m], weight=cw)
                        grad = torch.autograd.grad(lg, [scale], create_graph=True)[0]
                        pen = pen + grad.pow(2).sum(); ng += 1
                if ng:
                    loss = loss + 1.0 * pen / ng
            else:
                loss = F.cross_entropy(logits, yb, weight=cw)
            if cfg["adv"]:
                loss = loss + 0.5 * F.cross_entropy(net.bear_head(rf.GRL.apply(h, 1.0)), bb)
            if cfg["da"] in ("coral", "dann"):
                pidx = torch.randint(0, len(pool), (len(idx),), generator=gen)
                _, ht = net(Xpool[pidx], Apool[pidx])
                if cfg["da"] == "coral":
                    loss = loss + 1.0 * rf.coral_loss(h, ht)
                else:
                    alpha = float(2 / (1 + np.exp(-10 * step / max(total_steps, 1))) - 1)
                    z = torch.cat([rf.GRL.apply(h, alpha), rf.GRL.apply(ht, alpha)])
                    dy = torch.cat([torch.zeros(len(h)), torch.ones(len(ht))]).long()
                    loss = loss + 0.5 * F.cross_entropy(net.dom_head(z), dy)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
    if cfg["da"] == "adabn":
        adabn(net, Xpool, Apool)
    net.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(te), 512):
            logits, _ = net(Xte[i:i+512], Ate[i:i+512])
            preds.append(logits.argmax(1).numpy())
    if save_ckpt_key:
        torch.save(dict(state=net.state_dict(), mu=mu, sd=sd,
                        n_groups=n_groups), CKPT / f"{save_ckpt_key}.pt")
    return rf.metrics(yte, np.concatenate(preds))

def adabn(net, Xpool, Apool):
    net.train()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.reset_running_stats(); m.momentum = None
    with torch.no_grad():
        for i in range(0, len(Xpool), 256):
            if len(Xpool[i:i+256]) > 1:
                net(Xpool[i:i+256], Apool[i:i+256])

def speed_eval(factor, fi, task, seed):
    key = f"pu|abl_aug_only|f{fi}|{task[0]}>{task[1]}|s{seed}"
    ck = torch.load(CKPT / f"{key}.pt", weights_only=False)
    cfg = CFG["abl_aug_only"]
    net = Net2(cfg, ck["n_groups"]); net.load_state_dict(ck["state"])
    tr, te, pool = split_idx(DATA["meta"], fi, task)
    mu, sd = ck["mu"], ck["sd"]
    sp = DATA[f"sp{factor}"]
    def tensors(idx):
        x = torch.tensor(np.asarray(DATA["X"][idx]), dtype=torch.float32).unsqueeze(1)
        a = torch.tensor((np.asarray(sp[idx]) - mu) / sd, dtype=torch.float32)
        return x, a
    Xpool, Apool = tensors(pool); Xte, Ate = tensors(te)
    adabn(net, Xpool, Apool)
    net.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(te), 512):
            logits, _ = net(Xte[i:i+512], Ate[i:i+512])
            preds.append(logits.argmax(1).numpy())
    return rf.metrics(DATA["y"][te], np.concatenate(preds))

# ---------------- units / main ----------------
def unit_key(v, fi, task, s):
    return f"pu|{v}|f{fi}|{task[0]}>{task[1]}|s{s}"

def main_units():
    units = []
    for s in rf.SEEDS:
        for fi in range(6):
            for t in rf.PU_TASKS:
                for v in MAIN_VARIANTS:
                    units.append((v, fi, t, s))
    return units

def speed_units():
    return [(f"method_speed{f}", fi, t, s) for s in rf.SEEDS for fi in range(6)
            for t in rf.PU_TASKS for f in SPEED_FACTORS]

def worker_init():
    torch.set_num_threads(1)

def run_unit(u):
    v, fi, task, s = u
    t0 = time.time()
    if v.startswith("method_speed"):
        factor = float(v.replace("method_speed", ""))
        m = speed_eval(factor, fi, task, s)
    else:
        tr, te, pool = split_idx(DATA["meta"], fi, task)
        ck = unit_key(v, fi, task, s) if v in ("method_full", "abl_aug_only") else None
        m = train_eval(v, tr, te, pool, s, save_ckpt_key=ck)
        m["n_train"] = int(len(tr)); m["n_pool"] = int(len(pool))
    m["secs"] = round(time.time() - t0, 1)
    return unit_key(v, fi, task, s), m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--phase", default="main", choices=["main", "speed", "build"])
    ap.add_argument("--variants", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    load_all()
    if a.phase == "build":
        print("BUILD DONE", flush=True); return
    units = main_units() if a.phase == "main" else speed_units()
    if a.variants:
        vs = a.variants.split(","); units = [u for u in units if u[0] in vs]
    done = set()
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    todo = [u for u in units if unit_key(*u) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"phase={a.phase} planned={len(units)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        print("DONE nothing", flush=True); return
    n = len(done)
    with open(RESULTS, "a") as fh, Pool(a.workers, initializer=worker_init) as pool:
        for key, m in pool.imap_unordered(run_unit, todo, chunksize=1):
            fh.write(json.dumps({"key": key, **m}) + "\n"); fh.flush(); os.fsync(fh.fileno())
            n += 1
            print(f"[{n}] {key} bacc={m['bacc']} secs={m['secs']}", flush=True)
    print("DONE phase", a.phase, flush=True)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""轴承全量实验 (2026-12-20 预注册, 见 report.md 头部判据; 跑前写死, 不事后改).

主张两件 (情景训练已删, 判据版消融 abl_no_episodic 69.31 > method_full 68.80 无增益):
  1) 故障频率锚定分支 (包络谱 BPFO/BPFI 谐波邻域能量, 阶次中心随转速缩放)
  2) 毁指纹增广 (波形 FFT 域随机频带遮罩 + 幅值缩放 + 同类跨轴承 mixup) + 轴承身份对抗头 (GRL)
  测试时轻量 AdaBN (目标工况非留出轴承无标签池, transductive, 与 gate4 口径一致).

协议:
  PU: 6折轮换留出三元组 (同判据版 FOLDS) x 6任务 (A>B,B>A转速; A>C,C>A扭矩; A>D,D>A径向力)
      x seeds 0/1/2 x 9 variants = 972 units.
      训练源工况 reps1-10 非留出轴承, 测试目标工况 reps11-20 留出轴承,
      DA/AdaBN 池 = 目标工况非留出轴承 reps1-10 (无标签).
      工况映射 A=N15_M07_F10(25Hz) B=N09_M07_F10(15Hz) C=N15_M01_F10(25Hz) D=N15_M07_F04(25Hz).
      窗口4096@64kHz 复用 data/_cache_pu_4096.npz (逐窗口标准化);
      子采样上限 (跑前定死): 训练192/轴承/工况, 测试192/轴承/工况, 池96/轴承/工况,
      按 (cond,bearing) 组内确定性子采样 (seed=crc32(key)^20261220, 与 fold/task/seed 无关, 配对公平).
      epochs=30, batch=64, Adam lr1e-3 wd1e-3, 类别加权 CE.
  CWRU: drive-end, normal/inner/outer 三类, loads0-3 作工况, 故障直径 0.007/0.014/0.021 作伪轴承个体轮换留出
      (3折: 留出直径 d 的 inner+outer; normal 无直径, 不留出 -- 伪轴承局限, 见 report).
      任务 (跑前定死): load0>1, 1>0, 0>3, 3>0 x 3折 x 3seeds x 9variants = 324 units.
      窗口1024@12kHz; normal 文件为48kHz, 抗混叠降采样4倍到12kHz (频谱轴频峰核实, 见 manifest).
      每文件窗口按时间前后半分: 训练/池用前半, 测试用后半 (normal 池与测试不重叠).
      epochs=60 (训练样本少), batch=32, 其余同 PU. 不子采样 (全用半文件窗口).
  骨干: 小1D-CNN (16/32/64/64, 首层k64s16, 每块BN+ReLU+MaxPool2, 自适应平均池化 ->64d),
      锚定分支 MLP 20->32, 拼接融合 96->64 (abl_no_anchored / 基线为纯波形64d).
  基线: source/adabn/coral/dann (波形骨干) + anchored_ridge (锚定特征岭回归) +
      groupdro (GroupDRO 按轴承/伪轴承分组, 域泛化强基线, 跑前定名).
  消融: abl_no_anchored (去锚定, 留增广对抗+AdaBN), abl_no_augadv (去增广对抗, 留锚定+AdaBN).

锚定特征对齐: 每文件切1秒段 (PU 64000样@64k, CWRU 12000样@12k), 段内提20维锚定特征
  (diag_rescue 同法: 包络谱阶次中心邻域能量比对数 + 谐波和 + BPFO/BPFI对比);
  窗口归属其起始样本所在段 (seg = start//fs, 超界截到末段). PU 缓存 anchored_full.npz
  (与 _cache_pu_4096.npz 窗口逐行对齐, 生成时断言 meta 序列一致);
  CWRU 缓存 cwru_cache.npz (窗口+锚定+meta 一并).
  PU 6203: BPFO=3.054 BPFI=4.946 BSF=1.997 阶次, 包络带通800-12000Hz.
  CWRU 6205: BPFO=3.5848 BPFI=5.4152 BSF=2.3567 阶次, 包络带通800-5000Hz, 轴频=RPM/60.

增量落盘: 每 unit 完成写 results.json 并重生成 report.md; 已完成 unit 跳过 (断点续跑).
判据先落盘: main() 启动先写 report.md (含预注册判据) 再跑任何 unit.
限流: torch threads<=3, 外层 nice -n 10. 不杀进程/无僵死判定.
用法: venv/bin/python run_full.py [--dataset pu|cwru|both] [--smoke]
      [--variants a,b] [--folds 0,1] [--tasks A>B] [--seeds 0]
  --smoke = PU f0 A>B s0 全部variants + CWRU f0(留0.007) 0>1 s0 全部variants,
  同正式配置, 结果计入 results.json 正式结果 (不单独标注为废弃).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import argparse, json, math, re, resource, time, zlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(3)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

HERE = Path(__file__).resolve().parent
PU_ROOT = HERE.parent / "data"
PU_CACHE = PU_ROOT / "_cache_pu_4096.npz"
ANCHORED_CACHE = HERE / "anchored_full.npz"
CWRU_DIR = HERE / "cwru_data"
CWRU_CACHE = HERE / "cwru_cache.npz"
RESULTS = HERE / "results.json"
REPORT = HERE / "report.md"

# ---------------- 预注册配置 (跑前定死) ----------------
REAL = {0: ["K001", "K002", "K003", "K004", "K005"],
        1: ["KA04", "KA15", "KA16", "KA22", "KA30"],
        2: ["KI04", "KI14", "KI16", "KI17", "KI18", "KI21"]}
BEARINGS = [b for c in range(3) for b in REAL[c]]
B2C = {b: c for c, bs in REAL.items() for b in bs}
HOLD = ["K005", "KA30", "KI21"]
PU_FOLDS = [[REAL[0][i], REAL[1][i], REAL[2][i]] for i in range(5)] + [HOLD]
PU_CONDS = {"A": ("N15_M07_F10", 25.0), "B": ("N09_M07_F10", 15.0),
            "C": ("N15_M01_F10", 25.0), "D": ("N15_M07_F04", 25.0)}
PU_TASKS = [("A", "B"), ("B", "A"), ("A", "C"), ("C", "A"), ("A", "D"), ("D", "A")]
PU_CAP = {"train": 192, "test": 192, "pool": 96}   # 每轴承每工况窗口上限
PU_EPOCHS, PU_BATCH = 30, 64
CWRU_TASKS = [("0", "1"), ("1", "0"), ("0", "3"), ("3", "0")]
CWRU_DIAMS = ["007", "014", "021"]                  # fold i 留出直径 CWRU_DIAMS[i]
CWRU_EPOCHS, CWRU_BATCH = 60, 32
SEEDS = [0, 1, 2]
SUBSAMPLE_SEED = 20261220
# variant: (use_anchored, aug_adv, da)  da in none/adabn/coral/dann/ridge/groupdro
VARIANTS = {
    "source":         (False, False, "none"),
    "adabn":          (False, False, "adabn"),
    "coral":          (False, False, "coral"),
    "dann":           (False, False, "dann"),
    "anchored_ridge": (True,  False, "ridge"),
    "groupdro":       (False, False, "groupdro"),
    "method_full":    (True,  True,  "adabn"),
    "abl_no_anchored": (False, True, "adabn"),
    "abl_no_augadv":  (True,  False, "adabn"),
}
BASELINES = ["source", "adabn", "coral", "dann", "anchored_ridge", "groupdro"]

CRITERIA = """# 轴承全量实验报告（原始波形骨干 + PU 全工况 + CWRU 第二数据集）

## 预注册判据（跑前写死，阈值不事后改）

- **二区推进**：PU 上 method_full（两件版）均值比最强基线（source/adabn/coral/dann/anchored_ridge/groupdro
  中最高者）高 **≥5pp**，且 CWRU 上 method_full 均值比其最强基线同方向为正（>0pp，不要求同幅），
  且两件消融（abl_no_anchored、abl_no_augadv）在 PU 上各掉 **≥2pp**。
- **降三区/改协议论文**：PU 高 **<3pp**，或 CWRU 反转（≤0pp），或任一消融在 PU 上掉 <2pp（主张撑不住）。
- 中间地带（PU 高 3–5pp 且其余条件满足等）如实报，不调阈值、不挑折、不挑 seed、不挑任务。
- 成功率口径不上调：跑赢基线二区估 25%–35%，只靠协议三区 20%–30%（沿用判据过后预注册）。

## 主张（两件，情景训练已删）

1. **故障频率锚定**：包络谱特征锚到随转速成比例移动的 BPFO/BPFI 谐波邻域，给跨转速物理先验；
2. **毁指纹增广 + 轴承对抗**：波形 FFT 域随机频带遮罩 + 幅值缩放 + 同类跨轴承 mixup，
   轴承身份对抗头（GRL）惩罚认轴承身份，逼模型学故障本身。测试时轻量 AdaBN。
- 情景训练（留一轴承 MLDG 式）已从主方法删除：判据版消融 abl_no_episodic 69.31 反高于
  method_full 68.80，未证明增益；只在此如实报告，不写进主张。
- 判据版背景（特征级 MLP、A/B 两工况、PU 单数据集）：method 68.80 vs anchored_ridge 56.39
  （+12.41pp），锚定约 +6.6pp、毁指纹增广+对抗约 +6.2pp。全量数字不可与判据版/gate4 直接对比宣称提升。

## 协议（跑前定死）

- PU：6 折轮换留出三元组（同判据版）× 6 任务（A>B,B>A 转速；A>C,C>A 扭矩；A>D,D>A 径向力）
  × seeds 0/1/2 × 9 variants = 972 units。训练源工况 reps1–10 非留出轴承，
  测试目标工况 reps11–20 留出轴承；DA/AdaBN 无标签池 = 目标工况非留出轴承 reps1–10
  （transductive，与 gate4 口径一致）。工况 A=N15_M07_F10(25Hz) B=N09_M07_F10(15Hz)
  C=N15_M01_F10(25Hz) D=N15_M07_F04(25Hz)。窗口 4096@64kHz，子采样上限
  训练/测试 192、池 96（每轴承每工况，确定性子采样 seed 固定），epochs=30，batch=64。
- CWRU：drive-end，normal/inner/outer 三类，loads 0–3 作工况，故障直径
  0.007/0.014/0.021 作伪轴承个体轮换留出（3 折），任务 load0>1,1>0,0>3,3>0
  × 3 seeds × 9 variants = 324 units。窗口 1024@12kHz（normal 48kHz 抗混叠降采样 4 倍），
  每文件前半窗训练/池、后半窗测试，epochs=60，batch=32。
  **伪轴承局限（如实）**：CWRU 每类每直径只有一个物理轴承/一条记录，直径留出只是伪个体留出；
  normal 无直径、从不留出（其池/测试靠同文件前后半不重叠）；同文件窗口相关，
  CWRU 只能作同方向复核，不能等同 PU 的真留一轴承证据。
- 骨干：小 1D-CNN（16/32/64/64→64d）；锚定分支 MLP 20→32，拼接融合 96→64。
  基线含近年域泛化强基线 **GroupDRO**（按轴承/伪轴承分组，跑前定名）。
- 指标：平衡准确率 bacc% + 逐类 recall；报均值/最差折/配对胜场（同折同任务同 seed）。
- 增量落盘、断点续跑跳过已完成 unit；本地 torch 线程 ≤3 + nice -n 10；不杀进程。
"""

# ---------------- 锚定特征 (diag_rescue 同法) ----------------
def anchored_centers(bpfo, bpfi, bsf):
    return ([1.0, 2.0] + [bpfo * k for k in (1, 2, 3, 4)] + [bpfi * k for k in (1, 2, 3, 4)]
            + [bpfi - 1, bpfi + 1, 2 * bpfi - 1, 2 * bpfi + 1, bsf, 2 * bsf])

def seg_anchored(x, fs, shaft, bpfo, bpfi, bsf, band):
    """x: 1秒段. 返回20维锚定特征 (与 diag_rescue.seg_features 的 anchored 一致)."""
    x = x - x.mean()
    n = len(x)
    win = np.hanning(n)
    spec = np.fft.rfft(x * win)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    H = np.zeros_like(spec)
    bp = (freqs >= band[0]) & (freqs <= band[1])
    H[bp] = 2 * spec[bp]
    env = np.abs(np.fft.irfft(H, n))
    env = env - env.mean()
    espec = np.abs(np.fft.rfft(env * win)) ** 2
    orders = freqs / shaft
    tot = espec[(orders >= 0.5) & (orders <= 30)].sum() + 1e-20
    anch = []
    for c in anchored_centers(bpfo, bpfi, bsf):
        m = (orders >= c - 0.18) & (orders <= c + 0.18)
        anch.append(np.log(espec[m].sum() / tot + 1e-12))
    anch = np.array(anch)
    r = np.exp(anch)
    extra = np.log([r[2:6].sum(), r[6:10].sum(), r[10:14].sum(),
                    (r[2:6].sum() + 1e-12) / (r[6:10].sum() + 1e-12)])
    return np.concatenate([anch, extra]).astype(np.float32)

# ---------------- PU 数据 ----------------
PAT = re.compile(r"^(N\d\d_M\d\d_F\d\d)_(K[AI]?\d{2,3})_(\d+)\.mat$")

def pu_load_signal(path):
    from scipy.io import loadmat
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    obj = next(v for k, v in m.items() if not k.startswith("__"))
    for ch in obj.Y:
        if str(getattr(ch, "Name", "")) == "vibration_1":
            return np.asarray(ch.Data, dtype=np.float64).ravel()
    raise RuntimeError(path)

def build_pu_anchored(meta):
    """按 gate_pu.build 的文件顺序逐文件提锚定特征, 与窗口缓存逐行对齐并断言 meta 一致."""
    if ANCHORED_CACHE.exists():
        d = np.load(ANCHORED_CACHE, allow_pickle=True)
        return d["anchored"]
    code2shaft = {code: shaft for code, shaft in PU_CONDS.values()}
    files = sorted(p for p in PU_ROOT.rglob("*.mat") if PAT.match(p.name))
    rows, m_cond, m_bear, m_rep = [], [], [], []
    t0 = time.time()
    for fi, p in enumerate(files):
        code, b, r = PAT.match(p.name).groups()
        if b not in B2C or code not in code2shaft:
            continue
        s = pu_load_signal(p)
        nwin = len(s) // 4096
        nseg = max(1, len(s) // 64000)
        seg_feats = []
        for si in range(nseg):
            seg = s[si * 64000:(si + 1) * 64000]
            if len(seg) < 64000:
                seg = np.pad(seg, (0, 64000 - len(seg)))
            seg_feats.append(seg_anchored(seg, 64000, code2shaft[code],
                                           3.054, 4.946, 1.997, (800, 12000)))
        seg_feats = np.array(seg_feats)
        seg_idx = np.minimum((np.arange(nwin) * 4096) // 64000, nseg - 1)
        rows.append(seg_feats[seg_idx])
        m_cond += [code] * nwin; m_bear += [b] * nwin; m_rep += [int(r)] * nwin
        if (fi + 1) % 160 == 0:
            print(f"anchored files {fi+1}/{len(files)} elapsed {time.time()-t0:.0f}s", flush=True)
    anchored = np.concatenate(rows)
    assert len(anchored) == len(meta["y"]), (len(anchored), len(meta["y"]))
    assert (np.array(m_cond) == meta["cond"]).all(), "cond 序列与窗口缓存不一致"
    assert (np.array(m_bear) == meta["bearing"]).all(), "bearing 序列与窗口缓存不一致"
    assert (np.array(m_rep) == meta["rep"]).all(), "rep 序列与窗口缓存不一致"
    np.savez(ANCHORED_CACHE, anchored=anchored)
    print(f"anchored_full built {anchored.shape} elapsed {time.time()-t0:.0f}s", flush=True)
    return anchored

def load_pu():
    d = np.load(PU_CACHE, allow_pickle=True)
    meta = {k: d[k] for k in ("y", "cond", "bearing", "rep")}
    anchored = build_pu_anchored(meta)
    code2letter = {code: letter for letter, (code, _) in PU_CONDS.items()}
    return dict(X=d["X"], anchored=anchored, y=meta["y"].astype(np.int64),
                cond=np.array([code2letter[c] for c in meta["cond"]]),
                bearing=meta["bearing"], rep=meta["rep"].astype(np.int64))

# ---------------- CWRU 数据 ----------------
# 文件编号经官方目录核实 (见 cwru_data/README_manifest.md): 每行 loads 0,1,2,3
CWRU_FILES = {  # (class, diam) -> [load0..3] 文件号; class 0 normal 1 inner 2 outer(6点钟)
    (0, "000"): [97, 98, 99, 100],
    (1, "007"): [105, 106, 107, 108], (1, "014"): [169, 170, 171, 172],
    (1, "021"): [209, 210, 211, 212],
    (2, "007"): [130, 131, 132, 133], (2, "014"): [197, 198, 199, 200],
    (2, "021"): [234, 235, 236, 237],
}
CWRU_RPM_NOMINAL = {0: 1797, 1: 1772, 2: 1750, 3: 1730}

def build_cwru():
    if CWRU_CACHE.exists():
        d = np.load(CWRU_CACHE, allow_pickle=True)
        return {k: d[k] for k in d.files}
    from scipy.io import loadmat
    from scipy.signal import decimate
    X, A, y, cond, bearing, half = [], [], [], [], [], []
    manifest = []
    for (cls, diam), fids in sorted(CWRU_FILES.items()):
        for load, fid in enumerate(fids):
            p = CWRU_DIR / f"{fid}.mat"
            m = loadmat(p)
            key = f"X{fid:03d}_DE_time"
            assert key in m, f"{p} 缺 {key}, keys={list(m)}"
            s = np.asarray(m[key], dtype=np.float64).ravel()
            rpm_key = f"X{fid:03d}RPM"
            rpm = int(np.asarray(m[rpm_key]).ravel()[0]) if rpm_key in m else CWRU_RPM_NOMINAL[load]
            raw_len = len(s)
            if cls == 0:
                s = decimate(s, 4, ftype="fir")  # normal 48kHz -> 12kHz 抗混叠降采样
            fs, win = 12000, 1024
            nwin = len(s) // win
            w = s[:nwin * win].reshape(nwin, win)
            w = (w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-8)
            nseg = max(1, len(s) // fs)
            seg_feats = []
            for si in range(nseg):
                seg = s[si * fs:(si + 1) * fs]
                if len(seg) < fs:
                    seg = np.pad(seg, (0, fs - len(seg)))
                seg_feats.append(seg_anchored(seg, fs, rpm / 60.0,
                                               3.5848, 5.4152, 2.3567, (800, 5000)))
            seg_feats = np.array(seg_feats)
            seg_idx = np.minimum((np.arange(nwin) * win) // fs, nseg - 1)
            bear = "normal" if cls == 0 else f"{'inner' if cls == 1 else 'outer'}{diam}"
            X.append(w.astype(np.float32)); A.append(seg_feats[seg_idx])
            y += [cls] * nwin; cond += [str(load)] * nwin; bearing += [bear] * nwin
            half += [0] * (nwin // 2) + [1] * (nwin - nwin // 2)
            manifest.append(dict(file=f"{fid}.mat", cls=cls, diam=diam, load=load,
                                 raw_len=int(raw_len), rpm=rpm, windows=int(nwin)))
            print(f"cwru {fid}.mat cls{cls} diam{diam} load{load} raw{raw_len} rpm{rpm} win{nwin}", flush=True)
    out = dict(X=np.concatenate(X), anchored=np.concatenate(A), y=np.array(y),
                cond=np.array(cond), bearing=np.array(bearing), half=np.array(half),
                manifest_json=np.array(json.dumps(manifest)))
    np.savez(CWRU_CACHE, **out)
    print(f"cwru_cache built X{out['X'].shape} anchored{out['anchored'].shape}", flush=True)
    return out

# ---------------- 子采样 / 划分 ----------------
def subsample(idx, cap, key):
    if cap is None or len(idx) <= cap:
        return idx
    rng = np.random.default_rng(SUBSAMPLE_SEED ^ zlib.crc32(key.encode()))
    return np.sort(rng.choice(idx, size=cap, replace=False))

def pu_split(d, fold_i, task):
    src, tgt = task
    hold = np.isin(d["bearing"], PU_FOLDS[fold_i])
    def pick(mask, cap, tag):
        out = []
        for b in BEARINGS:
            idx = np.where(mask & (d["bearing"] == b))[0]
            if len(idx):
                out.append(subsample(idx, cap, f"pu|{tag}|{b}"))
        return np.concatenate(out) if out else np.array([], dtype=int)
    tr = pick((d["cond"] == src) & ~hold & (d["rep"] <= 10), PU_CAP["train"], f"tr{src}")
    te = pick((d["cond"] == tgt) & hold & (d["rep"] > 10), PU_CAP["test"], f"te{tgt}")
    pool = pick((d["cond"] == tgt) & ~hold & (d["rep"] <= 10), PU_CAP["pool"], f"pool{tgt}")
    return tr, te, pool

def cwru_split(d, fold_i, task):
    src, tgt = task
    diam = CWRU_DIAMS[fold_i]
    held = np.isin(d["bearing"], [f"inner{diam}", f"outer{diam}"])
    tr = np.where((d["cond"] == src) & ~held & (d["half"] == 0))[0]
    te = np.where((d["cond"] == tgt) & (held | (d["bearing"] == "normal")) & (d["half"] == 1))[0]
    pool = np.where((d["cond"] == tgt) & ~held & (d["half"] == 0))[0]
    return tr, te, pool

# ---------------- 模型 ----------------
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None

class Net(nn.Module):
    def __init__(self, use_anchored, n_bear):
        super().__init__()
        def blk(i, o, k, s):
            return nn.Sequential(nn.Conv1d(i, o, k, s, k // 2), nn.BatchNorm1d(o),
                                 nn.ReLU(), nn.MaxPool1d(2))
        self.wave = nn.Sequential(blk(1, 16, 64, 16), blk(16, 32, 5, 1),
                                  blk(32, 64, 5, 1), blk(64, 64, 3, 1),
                                  nn.AdaptiveAvgPool1d(1), nn.Flatten())  # ->64
        self.use_anchored = use_anchored
        if use_anchored:
            self.anch = nn.Sequential(nn.Linear(20, 32), nn.BatchNorm1d(32), nn.ReLU(),
                                      nn.Dropout(0.3))
            self.fuse = nn.Sequential(nn.Linear(96, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                      nn.Dropout(0.3))
        self.cls = nn.Linear(64, 3)
        self.bear_head = nn.Linear(64, n_bear)
        self.dom_head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

    def hidden(self, x, a):
        h = self.wave(x)
        if self.use_anchored:
            h = self.fuse(torch.cat([h, self.anch(a)], 1))
        return h

    def forward(self, x, a):
        h = self.hidden(x, a)
        return self.cls(h), h

def augment_wave(x, gen):
    """毁指纹增广 (波形域): FFT 随机频带遮罩 + 幅值缩放. x: (n,1,L)"""
    n, _, L = x.shape
    spec = torch.fft.rfft(x[:, 0], dim=1)
    nb = spec.shape[1]
    mask = torch.ones(n, nb)
    for i in range(n):
        if torch.rand((), generator=gen) < 0.7:
            w = int((0.05 + 0.10 * torch.rand((), generator=gen)) * nb)
            s = int(torch.randint(0, max(nb - w, 1), (1,), generator=gen))
            mask[i, s:s + w] = 0.0
    x = torch.fft.irfft(spec * mask.to(x.device), n=L, dim=1).unsqueeze(1)
    scale = (0.7 + 0.7 * torch.rand(n, 1, 1, generator=gen)).to(x.device)
    return x * scale

def mixup_same_class(x, a, y, bear, gen):
    idx = torch.arange(len(y))
    for i in range(len(y)):
        cand = ((y == y[i]) & (bear != bear[i])).nonzero().flatten()
        if len(cand):
            idx[i] = cand[torch.randint(len(cand), (1,), generator=gen)]
    lam = (0.3 + 0.4 * torch.rand(len(y), 1, 1, generator=gen)).to(x.device)
    lam_a = lam[:, 0]
    idx = idx.to(x.device)
    return lam * x + (1 - lam) * x[idx], lam_a * a + (1 - lam_a) * a[idx]

def coral_loss(hs, ht):
    def cov(h):
        h = h - h.mean(0)
        return (h.T @ h) / max(len(h) - 1, 1)
    dd = hs.shape[1]
    return ((cov(hs) - cov(ht)) ** 2).sum() / (4 * dd * dd)

def ridge_pred(Xtr, ytr, Xte, alpha=10.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    classes = np.unique(ytr)
    Y = np.zeros((len(ytr), len(classes)))
    for j, c in enumerate(classes):
        Y[ytr == c, j] = 1
    w = np.array([len(ytr) / (len(classes) * max((ytr == c).sum(), 1)) for c in ytr])
    sw = np.sqrt(w)[:, None]
    Xb = np.hstack([Xtr, np.ones((len(Xtr), 1))]) * sw
    reg = alpha * np.eye(Xb.shape[1]); reg[-1, -1] = 1e-6
    W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ (Y * sw))
    return classes[(np.hstack([Xte, np.ones((len(Xte), 1))]) @ W).argmax(1)]

def metrics(yte, pred):
    rec = [float((pred[yte == c] == c).mean()) if (yte == c).any() else 0.0 for c in range(3)]
    return dict(bacc=round(float(np.mean(rec)) * 100, 2),
                recall=[round(r, 4) for r in rec], n_test=int(len(yte)))

def train_eval(d, variant, tr, te, pool, seed, epochs, batch):
    use_anch, aug_adv, da = VARIANTS[variant]
    ytr, yte = d["y"][tr], d["y"][te]
    if da == "ridge":
        pred = ridge_pred(d["anchored"][tr].astype(np.float64), ytr,
                          d["anchored"][te].astype(np.float64))
        return metrics(yte, pred)
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    mu = d["anchored"][tr].mean(0); sd = d["anchored"][tr].std(0) + 1e-9
    def tensors(idx):
        x = torch.tensor(d["X"][idx], dtype=torch.float32).unsqueeze(1)
        a = torch.tensor((d["anchored"][idx] - mu) / sd, dtype=torch.float32)
        return x, a
    Xtr, Atr = tensors(tr); Xte, Ate = tensors(te); Xpool, Apool = tensors(pool)
    ytr_t = torch.tensor(ytr)
    bear_tr = d["bearing"][tr]
    train_bearings = sorted(set(bear_tr.tolist()))
    bid = torch.tensor([train_bearings.index(b) for b in bear_tr])
    n_groups = len(train_bearings)
    cw = torch.tensor([len(ytr) / (3 * max((ytr == c).sum(), 1)) for c in range(3)],
                      dtype=torch.float32, device=DEV)
    net = Net(use_anch, n_groups).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    q = torch.ones(n_groups, device=DEV) / n_groups  # GroupDRO 权重
    total_steps = epochs * math.ceil(len(ytr) / batch)
    step = 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(ytr), generator=gen)
        for idx in perm.split(batch):
            xb, ab = Xtr[idx].to(DEV), Atr[idx].to(DEV)
            yb, bb = ytr_t[idx].to(DEV), bid[idx].to(DEV)
            if aug_adv:
                xb = augment_wave(xb, gen)
                xb, ab = mixup_same_class(xb, ab, yb, bb, gen)
            logits, h = net(xb, ab)
            if da == "groupdro":
                per = F.cross_entropy(logits, yb, weight=cw, reduction="none")
                gl = torch.zeros(n_groups, device=DEV); present = torch.zeros(n_groups, dtype=torch.bool, device=DEV)
                for g in range(n_groups):
                    m = bb == g
                    if m.any():
                        gl[g] = per[m].mean(); present[g] = True
                with torch.no_grad():
                    q = q * torch.exp(0.05 * gl.detach())
                    q = q / q.sum()
                loss = (q[present] * gl[present]).sum() / q[present].sum()
            else:
                loss = F.cross_entropy(logits, yb, weight=cw)
            if aug_adv:
                loss = loss + 0.5 * F.cross_entropy(net.bear_head(GRL.apply(h, 1.0)), bb)
            if da in ("coral", "dann"):
                pidx = torch.randint(0, len(pool), (len(idx),), generator=gen)
                _, ht = net(Xpool[pidx].to(DEV), Apool[pidx].to(DEV))
                if da == "coral":
                    loss = loss + 1.0 * coral_loss(h, ht)
                else:
                    alpha = float(2 / (1 + np.exp(-10 * step / max(total_steps, 1))) - 1)
                    z = torch.cat([GRL.apply(h, alpha), GRL.apply(ht, alpha)])
                    dy = torch.cat([torch.zeros(len(h)), torch.ones(len(ht))]).long().to(DEV)
                    loss = loss + 0.5 * F.cross_entropy(net.dom_head(z), dy)
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
    if da == "adabn":
        net.train()
        for m in net.modules():
            if isinstance(m, (nn.BatchNorm1d,)):
                m.reset_running_stats(); m.momentum = None
        with torch.no_grad():
            for i in range(0, len(pool), 256):
                if len(pool[i:i + 256]) > 1:
                    net(Xpool[i:i + 256].to(DEV), Apool[i:i + 256].to(DEV))
    net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(te), 512):
            logits, _ = net(Xte[i:i + 512].to(DEV), Ate[i:i + 512].to(DEV))
            preds.append(logits.argmax(1).cpu().numpy())
    return metrics(yte, np.concatenate(preds))

# ---------------- 汇总 / 报告 ----------------
def unit_key(ds, v, fi, task, s):
    return f"{ds}|{v}|f{fi}|{task[0]}>{task[1]}|s{s}"

def all_units():
    units = []
    for s in SEEDS:
        for v in VARIANTS:
            for fi in range(len(PU_FOLDS)):
                for t in PU_TASKS:
                    units.append(("pu", v, fi, t, s))
            for fi in range(len(CWRU_DIAMS)):
                for t in CWRU_TASKS:
                    units.append(("cwru", v, fi, t, s))
    return units

def summarize(R):
    lines = [CRITERIA, "", "## 结果（增量落盘，已完成 unit 自动汇总）", ""]
    agg = {}
    for ds, folds, tasks in (("pu", PU_FOLDS, PU_TASKS), ("cwru", CWRU_DIAMS, CWRU_TASKS)):
        lines.append(f"### {ds.upper()}")
        lines.append("| variant | mean bacc% | std | worst fold | n units |")
        lines.append("|---|---|---|---|---|")
        for v in VARIANTS:
            vals = [u["bacc"] for k, u in R["units"].items() if k.startswith(f"{ds}|{v}|")]
            fold_means = []
            for fi in range(len(folds)):
                fv = [u["bacc"] for k, u in R["units"].items()
                      if k.startswith(f"{ds}|{v}|f{fi}|")]
                if fv:
                    fold_means.append(float(np.mean(fv)))
            if vals:
                agg[(ds, v)] = float(np.mean(vals))
                lines.append(f"| {v} | {np.mean(vals):.2f} | {np.std(vals):.2f} | "
                             f"{min(fold_means):.2f} | {len(vals)} |")
            else:
                lines.append(f"| {v} | - | - | - | 0 |")
        # 配对胜场 method vs 各基线
        lines.append("")
        lines.append("配对（同折同任务同 seed，method_full − 对照）：")
        for v in BASELINES + ["abl_no_anchored", "abl_no_augadv"]:
            diffs = []
            for k, u in R["units"].items():
                if k.startswith(f"{ds}|method_full|"):
                    k2 = k.replace("|method_full|", f"|{v}|")
                    if k2 in R["units"]:
                        diffs.append(u["bacc"] - R["units"][k2]["bacc"])
            if diffs:
                wins = sum(1 for x in diffs if x > 0)
                lines.append(f"- vs {v}: mean {np.mean(diffs):+.2f}pp, 胜 {wins}/{len(diffs)}")
        # 逐任务
        lines.append("")
        lines.append("| task | " + " | ".join(VARIANTS) + " |")
        lines.append("|---|" + "---|" * len(VARIANTS))
        for t in tasks:
            row = []
            for v in VARIANTS:
                vals = [u["bacc"] for k, u in R["units"].items()
                        if k.startswith(f"{ds}|{v}|") and f"|{t[0]}>{t[1]}|" in k]
                row.append(f"{np.mean(vals):.1f}" if vals else "-")
            lines.append(f"| {t[0]}>{t[1]} | " + " | ".join(row) + " |")
        lines.append("")
    total = len(all_units())
    lines.append(f"进度：{len(R['units'])}/{total} units "
                 f"(PU {sum(1 for k in R['units'] if k.startswith('pu|'))}/972, "
                 f"CWRU {sum(1 for k in R['units'] if k.startswith('cwru|'))}/324)")
    if len(R["units"]) == total:
        pu_best = max(BASELINES, key=lambda v: agg[("pu", v)])
        cw_best = max(BASELINES, key=lambda v: agg[("cwru", v)])
        pu_diff = agg[("pu", "method_full")] - agg[("pu", pu_best)]
        cw_diff = agg[("cwru", "method_full")] - agg[("cwru", cw_best)]
        abl_a = agg[("pu", "method_full")] - agg[("pu", "abl_no_anchored")]
        abl_g = agg[("pu", "method_full")] - agg[("pu", "abl_no_augadv")]
        lines += ["", "## 预注册判据判定",
                  f"- PU method {agg[('pu','method_full')]:.2f} vs 最强基线 {pu_best} "
                  f"{agg[('pu',pu_best)]:.2f}，差 {pu_diff:+.2f}pp（阈值 ≥5）",
                  f"- CWRU method {agg[('cwru','method_full')]:.2f} vs 最强基线 {cw_best} "
                  f"{agg[('cwru',cw_best)]:.2f}，差 {cw_diff:+.2f}pp（须 >0）",
                  f"- PU 消融掉点：去锚定 {abl_a:+.2f}pp，去增广对抗 {abl_g:+.2f}pp（各须 ≥2）"]
        if pu_diff >= 5 and cw_diff > 0 and abl_a >= 2 and abl_g >= 2:
            verdict = "二区推进（过预注册判据）"
        elif pu_diff < 3 or cw_diff <= 0 or abl_a < 2 or abl_g < 2:
            verdict = "降三区/改协议论文（未过判据）"
        else:
            verdict = "中间地带（如实报，不调阈值）"
        lines.append(f"- **结论：{verdict}**")
        R["verdict"] = dict(pu_diff=pu_diff, pu_best=pu_best, cwru_diff=cw_diff,
                            cwru_best=cw_best, abl_no_anchored_drop=abl_a,
                            abl_no_augadv_drop=abl_g, verdict=verdict)
    return "\n".join(lines) + "\n"

def save(R):
    RESULTS.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    REPORT.write_text(summarize(R))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="both", choices=["pu", "cwru", "both"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--variants", default=None)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    HERE.mkdir(parents=True, exist_ok=True)
    R = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"units": {}}
    save(R)  # 判据先落盘再跑
    print(f"report criteria written; existing units {len(R['units'])}", flush=True)
    data = {}
    if a.dataset in ("pu", "both"):
        data["pu"] = load_pu()
        print(f"PU loaded X{data['pu']['X'].shape} anchored{data['pu']['anchored'].shape}", flush=True)
    if a.dataset in ("cwru", "both"):
        data["cwru"] = build_cwru()
        print(f"CWRU loaded X{data['cwru']['X'].shape}", flush=True)
    units = [u for u in all_units() if u[0] in data]
    if a.smoke:
        units = [u for u in units if u[2] == 0 and u[4] == 0
                 and ((u[0] == "pu" and u[3] == ("A", "B"))
                      or (u[0] == "cwru" and u[3] == ("0", "1")))]
    if a.variants:
        vs = a.variants.split(","); units = [u for u in units if u[1] in vs]
    if a.folds:
        fs = [int(x) for x in a.folds.split(",")]; units = [u for u in units if u[2] in fs]
    if a.tasks:
        ts = [tuple(x.split(">")) for x in a.tasks.split(",")]
        units = [u for u in units if u[3] in ts]
    if a.seeds:
        ss = [int(x) for x in a.seeds.split(",")]; units = [u for u in units if u[4] in ss]
    # 冒烟/正式同序: 先 method 与基线交错? 保持 VARIANTS 顺序, seed 外层已在 all_units
    for ds, v, fi, task, s in units:
        key = unit_key(ds, v, fi, task, s)
        if key in R["units"]:
            print("skip", key, flush=True); continue
        d = data[ds]
        tr, te, pool = (pu_split(d, fi, task) if ds == "pu" else cwru_split(d, fi, task))
        epochs, batch = (PU_EPOCHS, PU_BATCH) if ds == "pu" else (CWRU_EPOCHS, CWRU_BATCH)
        t0 = time.time()
        m = train_eval(d, v, tr, te, pool, s, epochs, batch)
        m["secs"] = round(time.time() - t0, 1)
        m["n_train"] = int(len(tr)); m["n_pool"] = int(len(pool))
        m["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        R["units"][key] = m
        save(R)
        print(key, m, flush=True)
    print("DONE", R.get("verdict"), f"units {len(R['units'])}/{len(all_units())}", flush=True)

if __name__ == "__main__":
    main()

# 轴承全量实验报告（原始波形骨干 + PU 全工况 + CWRU 第二数据集）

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


## 结果（增量落盘，已完成 unit 自动汇总）

### PU
| variant | mean bacc% | std | worst fold | n units |
|---|---|---|---|---|
| source | 43.36 | 14.65 | 32.14 | 108 |
| adabn | 42.68 | 14.83 | 33.73 | 108 |
| coral | 41.61 | 15.90 | 28.07 | 108 |
| dann | 43.97 | 17.75 | 29.30 | 108 |
| anchored_ridge | 58.24 | 25.17 | 33.56 | 108 |
| groupdro | 43.42 | 14.04 | 33.48 | 108 |
| method_full | 70.90 | 21.04 | 42.76 | 108 |
| abl_no_anchored | 47.87 | 14.27 | 38.95 | 108 |
| abl_no_augadv | 60.85 | 22.47 | 32.44 | 108 |

配对（同折同任务同 seed，method_full − 对照）：
- vs source: mean +27.54pp, 胜 98/108
- vs adabn: mean +28.23pp, 胜 100/108
- vs coral: mean +29.30pp, 胜 99/108
- vs dann: mean +26.93pp, 胜 97/108
- vs anchored_ridge: mean +12.66pp, 胜 74/108
- vs groupdro: mean +27.48pp, 胜 100/108
- vs abl_no_anchored: mean +23.03pp, 胜 90/108
- vs abl_no_augadv: mean +10.06pp, 胜 95/108

| task | source | adabn | coral | dann | anchored_ridge | groupdro | method_full | abl_no_anchored | abl_no_augadv |
|---|---|---|---|---|---|---|---|---|---|
| A>B | 42.2 | 44.1 | 43.5 | 43.1 | 48.3 | 41.7 | 68.7 | 51.5 | 59.5 |
| B>A | 43.8 | 40.8 | 40.6 | 48.1 | 51.5 | 43.4 | 66.2 | 43.6 | 59.7 |
| A>C | 40.8 | 41.5 | 38.0 | 40.2 | 61.5 | 41.1 | 74.5 | 45.8 | 63.6 |
| C>A | 35.1 | 35.1 | 38.0 | 38.5 | 59.2 | 39.6 | 72.1 | 43.4 | 64.7 |
| A>D | 53.1 | 48.5 | 45.8 | 48.6 | 62.5 | 51.2 | 73.5 | 51.8 | 63.2 |
| D>A | 45.1 | 46.0 | 43.8 | 45.4 | 66.5 | 43.5 | 70.4 | 51.1 | 54.5 |

### CWRU
| variant | mean bacc% | std | worst fold | n units |
|---|---|---|---|---|
| source | 69.85 | 18.04 | 59.52 | 36 |
| adabn | 73.21 | 16.44 | 60.56 | 36 |
| coral | 73.55 | 17.99 | 60.22 | 36 |
| dann | 74.18 | 18.39 | 61.46 | 36 |
| anchored_ridge | 68.25 | 12.99 | 65.08 | 36 |
| groupdro | 70.30 | 17.02 | 59.30 | 36 |
| method_full | 76.20 | 12.84 | 65.68 | 36 |
| abl_no_anchored | 65.44 | 13.71 | 59.49 | 36 |
| abl_no_augadv | 70.13 | 9.27 | 65.49 | 36 |

配对（同折同任务同 seed，method_full − 对照）：
- vs source: mean +6.36pp, 胜 24/36
- vs adabn: mean +3.00pp, 胜 21/36
- vs coral: mean +2.65pp, 胜 16/36
- vs dann: mean +2.02pp, 胜 17/36
- vs anchored_ridge: mean +7.96pp, 胜 21/36
- vs groupdro: mean +5.90pp, 胜 24/36
- vs abl_no_anchored: mean +10.77pp, 胜 28/36
- vs abl_no_augadv: mean +6.08pp, 胜 17/36

| task | source | adabn | coral | dann | anchored_ridge | groupdro | method_full | abl_no_anchored | abl_no_augadv |
|---|---|---|---|---|---|---|---|---|---|
| 0>1 | 75.3 | 75.3 | 78.1 | 78.1 | 62.4 | 76.1 | 77.5 | 78.7 | 70.1 |
| 1>0 | 78.0 | 74.4 | 73.6 | 76.1 | 66.7 | 76.3 | 73.2 | 63.6 | 68.7 |
| 0>3 | 66.7 | 71.0 | 71.3 | 70.6 | 61.9 | 66.7 | 81.7 | 67.8 | 74.4 |
| 3>0 | 59.5 | 72.1 | 71.2 | 71.9 | 82.0 | 62.1 | 72.4 | 51.7 | 67.2 |

进度：1296/1296 units (PU 972/972, CWRU 324/324)

## 预注册判据判定
- PU method 70.90 vs 最强基线 anchored_ridge 58.24，差 +12.66pp（阈值 ≥5）
- CWRU method 76.20 vs 最强基线 dann 74.18，差 +2.02pp（须 >0）
- PU 消融掉点：去锚定 +23.03pp，去增广对抗 +10.06pp（各须 ≥2）
- **结论：二区推进（过预注册判据）**

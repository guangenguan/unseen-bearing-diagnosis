# 轴承补实验报告（设计见 DESIGN.md，跑前写死）

进度: 1152/1152 units (PU 972/972, CWRU 180/180)

## PU

| variant | mean | sd | worst fold | n | method_full−variant pp | W/T/L |
|---|---|---|---|---|---|---|
| source_anch | 56.16 | 20.38 | 36.84 | 108 | +14.74 | 88/0/20 |
| coral_anch | 57.23 | 22.34 | 34.16 | 108 | +13.67 | 85/1/22 |
| dann_anch | 58.52 | 22.44 | 33.44 | 108 | +12.38 | 86/2/20 |
| groupdro_anch | 55.27 | 20.64 | 36.36 | 108 | +15.63 | 89/2/17 |
| method_no_adabn | 62.12 | 22.91 | 39.19 | 108 | +8.78 | 77/0/31 |
| method_anch025 | 60.70 | 19.92 | 35.34 | 108 | +10.20 | 86/0/22 |
| method_anch0064 | 48.28 | 13.08 | 40.64 | 108 | +22.62 | 94/1/13 |
| ridge_anch025 | 58.18 | 22.82 | 41.06 | 108 | +12.72 | 85/2/21 |
| ridge_anch0064 | 41.11 | 18.22 | 28.24 | 108 | +29.80 | 105/0/3 |
| (ref) method_full | 70.90 | 21.04 | 42.76 | 108 | | |
| (ref) abl_no_augadv | 60.85 | 22.47 | 32.44 | 108 | | |
| (ref) anchored_ridge | 58.24 | 25.17 | 33.56 | 108 | | |
| (ref) dann | 43.97 | 17.75 | 29.30 | 108 | | |
| (ref) source | 43.36 | 14.65 | 32.14 | 108 | | |

## CWRU

| variant | mean | sd | worst fold | n | method_full−variant pp | W/T/L |
|---|---|---|---|---|---|---|
| source_anch | 67.59 | 11.62 | 60.30 | 36 | +8.61 | 26/5/5 |
| coral_anch | 67.61 | 13.52 | 56.66 | 36 | +8.59 | 26/4/6 |
| dann_anch | 69.99 | 11.36 | 63.11 | 36 | +6.21 | 22/6/8 |
| groupdro_anch | 67.25 | 11.67 | 59.27 | 36 | +8.95 | 26/4/6 |
| method_no_adabn | 77.84 | 15.42 | 67.85 | 36 | -1.63 | 11/8/17 |
| (ref) method_full | 76.20 | 12.84 | 65.68 | 36 | | |
| (ref) dann | 74.18 | 18.39 | 61.46 | 36 | | |

## PU 段长配对（同折同任务同 seed）

- method_full − method_anch025: +10.20pp, 胜/平/负 86/0/22, bootstrap95% [6.68,13.95]
- method_full − method_anch0064: +22.62pp, 胜/平/负 94/1/13, bootstrap95% [16.48,28.93]
- method_anch025 − method_anch0064: +12.42pp, 胜/平/负 87/1/20, bootstrap95% [8.14,16.79]
- anchored_ridge − ridge_anch025: +0.06pp, 胜/平/负 51/6/51, bootstrap95% [-2.21,2.42]
- anchored_ridge − ridge_anch0064: +17.13pp, 胜/平/负 99/0/9, bootstrap95% [12.54,21.74]

## PU 锚定版基线配对 bootstrap

- method_full − source_anch: +14.74pp [10.18,19.21]
- method_full − coral_anch: +13.67pp [9.28,18.01]
- method_full − dann_anch: +12.38pp [8.15,16.58]
- method_full − groupdro_anch: +15.63pp [10.79,20.32]
- method_full − method_no_adabn: +8.78pp [4.81,12.84]

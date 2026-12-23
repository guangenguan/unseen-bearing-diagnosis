# HUST 轴承数据集可行性核对（第二数据集 / 双留出协议）

核对日期：2026-12-22。结论先行：**名为 HUST 的轴承数据集有两个，必须区分。**

1. **华中科技大学版（HUSTbearing）不能做双留出**：每种健康状态只有 1 只实体轴承
   （中度/严重损伤各 1 只），健康类只有 1 只。留一轴承则该类训练集为空。
2. **河内科技大学版（Hanoi HUST）能做双留出，且是合适的第二数据集**：
   健康/内圈/外圈每类 5 只实体轴承（6204–6208 五种型号各 1 只）× 3 个负载工况
   （0/200/400 W）。但轴承身份与轴承型号/尺寸混杂，须如实写成
   leave-one-bearing-model-out（留一轴承型号），与 PU 的同型号不同个体留出不是同一种偏移。

---

## 1. 华中科技大学版 HUSTbearing（任务原指的数据集）

### 来源
- GitHub 仓库（作者 Chao Zhao 实验室自采开源）：https://github.com/CHAOZHAO-1/HUSTbearing-dataset
- 引用论文：Chao Zhao, Enrico Zio, Weiming Shen, "Domain Generalization for
  Cross-Domain Fault Diagnosis: an Application-oriented Perspective and a Benchmark
  Study", Reliability Engineering and System Safety (2024),
  doi:10.1016/j.ress.2024.109964。作者单位含华中科技大学数字制造装备与技术国家重点实验室
  （OpenAlex 记录核实：https://api.openalex.org/works/doi:10.1016%2FJ.RESS.2024.109964）。
- 数据下载：Google Drive 文件夹
  https://drive.google.com/drive/folders/1UMOvyfstYJRyR0rPw0OfH-tIjJg2_0aN?usp=sharing
  （另有夸克网盘 https://pan.quark.cn/s/0c7578963014）。

### 结构（README + 已下载数据本身核对一致）
- 9 种健康状态 × 11 种工况 = 99 个文件。
  健康状态：正常 H；内圈 I / 外圈 O / 滚珠 B / 复合（内+外）C 各分中度（0.5X 前缀，
  内外圈 0.15 mm、滚珠 0.25 mm）与严重（无前缀，内外圈 0.3 mm、滚珠 0.5 mm）。
- 工况：电机设定频率 20/25/30/35/40/60/65/70/75/80 Hz 共 10 个恒速 +
  1 个时变转速 0-40-0 Hz（文件名 VS_0_40_0Hz）。无负载变化。
- 轴承型号 ER-16K（轴径 38.52 mm、球径 7.94 mm、9 球），SpectraQuest 故障模拟台。
- 采样率 25.6 kHz，每文件 262144 点（10.24 s）。
- **每类实体轴承数：每种健康状态 1 只。** README 2026-10-29 更新明文：
  "同一故障状态下，不同转速的文件均采自同一只轴承；中度损伤与严重损伤分别加工在
  不同的轴承上。" 即全数据集共 9 只轴承。折成健康/内圈/外圈 3 类后：
  健康 1 只、内圈 2 只（中/严重各 1，损伤尺寸不同）、外圈 2 只。
- 文件格式：扩展名 .xls，实为制表符分隔纯文本。22 行文件头（Title / DAQ Settings /
  Total Data Rows 262144 等），其后 262144 行 × 5 列：
  时间(s)、Speed（README 明说恒速下该列冗余无意义，以文件名为准）、X、Y、Z 三向振动。
  读法：`np.loadtxt(path, skiprows=22)`，列 2–4 为三向信号。时间步长中位数
  3.9e-5 s 与 25.6 kHz 一致（实测）。

### 下载与完整性（已完成）
- 路径：`~/workspace/gate_pu/hust_data/huazhong/`，99/99 文件，总量 1.24 GB。
- 校验：逐文件核对文件头 Total Data Rows=262144 且总行数=262166，99 个全部通过；
  9 状态 × 11 工况网格完整（25 Hz 有一个文件名为 H_25hz.xls，小写 hz）。
- 文件清单：`huazhong/file_list.txt`（文件名+字节数）。

### 双留出判断：不能
健康类只有 1 只轴承，留出它则训练集无健康类；内/外圈各 2 只且损伤尺寸不同，
留一即同时留出损伤尺寸。能做的最严划分只有**留一转速工况**（轴承身份全程泄漏，
同一只轴承出现在训练与测试），或内/外圈的损伤程度留出。这与论文双留出协议
（轴承+工况同时未见）不符，**不适合作为第二数据集验证双留出主张**；
至多作跨转速补充，不能与 PU 双留出数字并列宣称。

---

## 2. 河内科技大学版 HUST bearing（同名另一数据集，能做双留出）

### 来源
- 论文：Nguyen Duc Thuan, Hoang Si Hong, "HUST bearing: a practical dataset for
  ball bearing fault diagnosis", BMC Research Notes 16:138 (2023),
  doi:10.1186/s13104-023-06400-4，开放获取全文：
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10327369/
  作者单位：Hanoi University of Science and Technology（河内科技大学），非华中。
- 数据：Mendeley Data, doi:10.17632/cbv7jyx4p9（现 version 3），
  https://data.mendeley.com/datasets/cbv7jyx4p9/3 ，CC-BY-4.0。
- 元数据 API（本次实际取数处）：
  https://data.mendeley.com/public-api/datasets/cbv7jyx4p9

### 结构（Mendeley API 文件清单 + HF 镜像数据本身核对）
- 99 个 .mat 文件（另有 defects.png / testbench.png 两张图），总下载量约 697 MB
  （.mat 合计约 671 MB）。
- 故障类型 7 类：健康 N、内圈 I、外圈 O、滚珠 B、复合 IO / IB / OB
  （线切割 0.2 mm 微裂纹，单一损伤尺寸）。
- 轴承型号 5 种：6204/6205/6206/6207/6208（KG Bearing India），
  每种故障×型号组合 1 只实体轴承，同一只轴承在 3 个负载下各采一次。
- 工况：负载 0/200/400 W（粉末制动器模拟负载；转速随负载略变，
  实际轴频存在 .mat 的 `fs` 变量里，见下）。
- 采样率 51.2 kHz，单通道竖直方向加速度（PCB 325C33），名义每文件 10 s
  （512000 点）；个别文件实际更短/更长（文件大小 3.6–7.8 MB 不等）。
- 缺失组合：6204 无滚珠 B 与内+滚珠 IB（作者明说）。故实体轴承数：
  **N=5、I=5、O=5、IO=5、OB=5、B=4、IB=4，共 33 只。**
  注：论文正文写"27 只故障轴承+3 只健康轴承"，与实际文件清单（33 个组合，
  健康 5 只）不一致；以数据文件本身为准，论文引用时不要照抄 27+3。
- 文件名编码：`{故障字母}{型号末位}0{负载百位}.mat`，如 I402.mat =
  内圈、6204、200 W；N=健康（注意不是 H）。
- .mat 内容（论文说明）：`data` 为振动信号；`fs` 是**轴频 Hz（不是采样率！）**，
  采样率恒为 51200 Hz；部分文件另有 `rpm`/`ru`/`ru_raw`（升速段，文档不全）。
  读法：`scipy.io.loadmat(path)['data'].ravel()`，转速 rpm = `fs`*60。

### 下载状态（部分完成，原始 .mat 被拦）
- **原始 .mat 未能从本机下载**：Mendeley 元数据 API 可达，但文件主机
  data.mendeley.com/public-files/... 对本机 IP 返回 Cloudflare 人机验证页
  （99 个文件全部如此，单文件重试亦然）。这不是数据不存在，是下载通道被拦。
- 已保存完整清单 `hanoi/mendeley_manifest.tsv`（101 个文件的文件名、字节数、
  SHA-256、下载 URL），后续从浏览器/用户网络下载后可逐文件验哈希。
- **已下载第三方分段镜像作备用**：HuggingFace `odysseywt/HUST` 的 HUST.csv
  （https://huggingface.co/datasets/odysseywt/HUST），
  路径 `~/workspace/gate_pu/hust_data/hanoi_hf_mirror/HUST.csv`，1.03 GB，
  SHA-256 与 HF LFS 记录一致（aaa26b96...340a，已实测）。
  内容：19095 行分段，每行 = filename / fault_type / bearing_type /
  load_condition / segment_idx / label / features(23 维) / vibration_raw(2560 点)。
  核对结果：99 个源文件齐全；N/I/O 每类 15 文件（5 型号×3 负载）且每文件恰
  200 段（200×2560=512000 点=10 s，完整）；其余类个别文件段数 47–219 不等
  （与原始文件大小差异方向一致）；segment_idx 连续无缺号。
  按 segment_idx 拼接可近似还原每文件信号，但**这是第三方加工版、未经原始
  .mat 逐点核对**，正式实验/写论文前应换回 Mendeley 原始 .mat 并验哈希；
  镜像可用于先行跑通管线与可行性试算。镜像不含 `fs` 轴频，锚定/阶次处理
  需要的实际转速须从原始 .mat 取。

### 双留出判断：能（3 类主协议）
健康/内圈/外圈每类 5 只 ≥3，负载工况 3 个 ≥2，满足协议门槛。
建议划分（与 PU 方向性任务对齐）：
- **轴承折**：按型号留出，5 折。每折测试轴承 = 该型号的 N/I/O 各 1 只，
  训练 = 其余 4 个型号的 N/I/O。同一型号三类同时留出，避免型号信息泄漏。
- **工况任务**：负载有序对 6 个（0→200、0→400、200→0、200→400、400→0、
  400→200 W），训练负载 a、测试负载 b，锚定段取自测试轴承在负载 b 的信号
  （与 PU 锚定协议一致）。主协议共 5 折 × 6 任务 = 30 个任务；
  可另报留一负载（训 2 负载测 1 负载，5×3=15）作次协议。
- 复合故障类（IO/OB，及缺 6204 的 B/IB）不进 3 类主协议，可作附录扩展。

### 必须披露的局限（写进论文，别藏）
1. **轴承身份与型号/尺寸混杂**：留出的不只是"另一只轴承"，还是另一尺寸型号
   （内径 20–40 mm、球数 8–9 不同，特征频率随之变）。这是比 PU 更强也不同质的
   偏移，须称 leave-one-bearing-model-out，不能宣称与 PU 完全同协议复现。
2. 工况偏移是**负载**（0–400 W）而非 PU 的转速/扭矩/径向力组合；转速仅随负载
   小幅变化。双留出成立，但工况轴的物理含义不同，须明说。
3. 作者明说各轴承裂纹深度不一致、幅值差异明显；无环境噪声与机械不完美。
4. 单通道、51.2 kHz，与 PU 通道/采样不同，窗口与特征管线需适配（下采样或
   按转速定窗长），适配方式须在方法节交代，不能默默改。

---

## 3. 本地文件总览

| 路径 | 内容 | 状态 |
|---|---|---|
| `hust_data/huazhong/` | 华中版 99 个 .xls（纯文本），1.24 GB | 已下载，完整性校验通过 |
| `hust_data/huazhong/file_list.txt` | 华中版文件清单+字节数 | 已生成 |
| `hust_data/hanoi/mendeley_manifest.tsv` | 河内版 101 文件清单+SHA-256+URL | 已生成，原始 .mat 待下载 |
| `hust_data/hanoi_hf_mirror/HUST.csv` | 河内版 HF 分段镜像，1.03 GB | 已下载，哈希与计数校验通过 |
| `hust_data/FEASIBILITY.md` | 本文件 | — |

## 4. 建议
- 第二数据集选**河内 HUST**做双留出（5 折型号留出 × 6 负载有序对，3 类），
  论文中明确区分"PU 同型号个体留出"与"HUST 型号留出+负载留出"，
  并引用 Thuan & Hong 2023 与 Mendeley DOI。注意两数据集同名，文中首次出现
  必须写全称 Hanoi University of Science and Technology，避免与华中版混淆。
- 华中版已下载但**不建议**进双留出对比；若要用，只能作跨转速（同轴承）补充，
  且须标注身份未留出。
- 下一步（未做，待确认）：从可达网络下载河内原始 99 个 .mat 并按 manifest
  验 SHA-256，提取每文件 `fs` 轴频核对实际转速随负载变化，再定窗长/下采样。

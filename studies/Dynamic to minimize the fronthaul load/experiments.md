# 扩拓扑研究实验索引

Claude 运行前登记，完成后写结论；Codex 审查。结果目录为主题根 `results/<名称>_YYYYMMDD[_tag]/`（不进 git）。每个目录含：

- `metadata.json`：命令、参数、环境、git 与运行维度；
- `src/`：快照，包括 `dfh_tradeoff/*.py`、已导入的仓库内依赖副本和 `deps_sha256.json`；
- `log.txt`、`status`、`exit_info.json`，以及原始逐作业数据。

历史子研究的索引见 `gnn_compression/experiments.md` 与 `Validation/experiments.md`。

## DFH-20261202-02 · 8 RU 配对先导与验收（任务书 `tasks/brief_DFH-20261202-02.md`，计划 `plan.md` 同名节）

代码在 `src/dfh_tradeoff/`，各文件职责如下：

| 文件 | 职责 |
| --- | --- |
| `common_dfh.py` | 路径、维度适配、运行目录 |
| `model_dfh.py` | 格式与裕度、按 RU 数动态生成的 D05、局部打分、逐 RU 账单、序列化核对、盲评 |
| `search_dfh.py` | 参考、固定扫描、嵌套加 RU、同预算换掩码、逐 PRB |
| `run_dfh.py` | 先导与汇总 |
| `summary_dfh.py` | 只读汇总 |
| `accept_dfh.py` | 验收 |

### 只读复用

- `gnn_compression/m2`：env2、zf2。
- `gnn_compression/m3`：cand3、exp3、ledger3、fast3、proto3、parse3、codec3、se3。
- `gnn_compression/m4`：score4 的 local71/local72。
- 仓库根目录的 `oran/compression`。

### 维度适配

- 在进程内用 `set_dims(M)` 改写 `cand3.M` 与 `cand3.N_RU`，K = U = 4 保持不变；`exp3` 在调用时读取这些常量。
- 不使用写死 M = 16 的部分：lib4、lib50 与 ws/core_ws。
- 4/8 RU 形状检查见验收 A1；4 RU 与 WS-01 保存表的逐位回归见验收 A12。

### 固定口径（WS-01 沿用）

- 拓扑与场景：env2 M = 32（8 RU × 4 天线，n_col = 8，4 行，320 m × 138.56 m），U = 4，B = 50，PRG = 2，64QAM，完美 CSI。
- 激活：整 RU。
- 预编码：ZF 用同一 PRG 首个 PRB 的 Ĥ。
- 功率：逐天线 P_max = 10 mW/PRB；功率限值为 1 − 3·m_q，以 16 slot 冻结功率样本核对，c 按 PRG 收缩。
- SE：选码样本 1 slot 的真实重构，取相关增益与干扰失真的 PRB 平均 Shannon SE；判据为 SE ≥ T·(1 + δ)，δ 取 qmap 所用格式的最大值。
- D05 门限：每个 PRG 在 255 个整 RU 子集上取 ZF 与合法 MRT 的理想最大值，T = 0.98·max(ZF, MRT)/B。整 RU ZF 理想上限低于 T 的状态不做 BFP9 扫描，但计入分母。
- Cat A = 7-1 天线 IQ（ST 1）。
- Cat B = 7-2x 层 IQ + SE 11 fx16 权值，权值整包含 4 个 TRX。
- 格式：BFP、BSC、μ-law 各 9→3 bit，另有 fx16；Cat B 另含调制压缩 mod（64QAM 数据 3 bit，DMRS 另计）。
- 主指标：线路字节 wire_bytes = MAC 帧字节 + 20·帧数。同时保存 frame_bytes、C/U-plane 分列、帧数、峰值 RU 链路。

### 先导裕度

- 工程启动值取历史裕度，来源逐配置写入行文件的 `margin_table`：
  - m_q：M3-V1r，缺失时取 WS-P；
  - δ：WS-01 校准。
- 缺失配置用下列回退规则：
  - 7-1 bs/mu 的 m_q = m(bfp w) × max(1, 同族/BFP 在 w = 5, 7, 9 处之比的最大值)；
  - 7-2x bs/mu 的 m_q = max(m₇₂(bfp w), m₇₁(同格式))；
  - bs/mu 的 δ = max(δ(bfp w), δ(bfp w−1))。
- 正式阶段须在校准布局 4220–4235 上重新校准 8 RU 的裕度，本轮不运行。

### 随机流

| 用途 | 种子 |
| --- | --- |
| 信道 | 根 20261129；env2 对 M ≠ 16 在种子末尾追加 M：UE `[20261129, d, 0, 32]`，LOS/阴影 `[20261129, d, 1, 4, 32]`，小尺度 `[20261129, d, 2, 32]` |
| 选码样本 | `[1, d, |噪声|, i]` |
| 复核样本 | `[2, d, |噪声|, i]` |
| 冻结功率样本 | `[3, d, |噪声|, i]` |
| 独立功率流 | `[194, d, |噪声|, i]` |

### DFH-A1 · 验收 `results/dfh_accept_20261202/`（登记 2026-12-02，运行前）

- 命令：`cd src/dfh_tradeoff && ../../../../.venv/bin/python accept_dfh.py`。单进程，另起一个 M = 16 的子进程。
- 内容：A1–A12，各项定义见 `accept_dfh.py` 文件头。
- 使用的布局：
  - 先导布局 4200–4202（A2 用三档噪声，其余主要用 4200/−70 dBm）；
  - A7 用 4201/−70 dBm 的 B = 6 小实例；
  - A12 只读 WS-01 测试布局 3100–3102 的保存表。
- 不读取校准布局与盲测布局。
- 判据：
  - D05 与独立实现的相对差 ≤ 1e-10，与 Codex 表的绝对差 ≤ 5e-9；
  - 手算与编码器整数逐位相同；
  - 序列化核对项全为 0；
  - 快慢账本 0 B；
  - 局部与整状态 SE 相对差 ≤ 1e-8；
  - 4 RU 局部表逐位相同。
- 结果（2026-12-02 22:43–22:44，失败，原始目录保留不改）：
  - `status` 停在 `running`，外层记录的真实退出码 `exit_code` = 1。A1–A11 的判定写在 `accept.json`，其中 11 项通过。暴露出三个问题：
    1. A12 读取了 WS-01 未保存的表 `3100_-70.npz`（WS 只保存了 7 个状态），子进程失败；
    2. 结束时依赖清单遇到 torch 内部模块的相对 `__file__`（`_ops.py`）而崩溃，`finish` 未写入 status；
    3. A7 所选的 B = 6 实例（4201/−70 dBm）在 B = 6 下由 MRT 主导，ZF 达不到 T，参考不存在，穷举检验因而为空；通过判定无效。
  - A9 另有发现：未经估计量处理的原始经验均值最大为 1.010（7-1）和 1.016（7-2x），超过 1 的项分别有 14 和 12 个；历史估计量最大为 0.9997。
- 修正：
  - A12 改用 WS 实有的 (3100, −90)、(3101, −70)、(3102, −50)；
  - 依赖清单跳过非绝对路径或不存在的模块文件；
  - A7 改用 4200/−50 dBm 的 B = 6 实例。运行前已探查：BFP9 参考存在，bfp7/6/5 在选码侧失败，均可加 RU；
  - A9 改为用显式循环独立重算历史估计量（7-1 比率、7-2x 差分），对照 `exp3.indep_power`，并报告理想信号原始均值相对解析值的偏差，用以说明抽样波动。

### DFH-A1r2 · 验收重跑 `results/dfh_accept_20261202_r2/`（登记 2026-12-02，运行前）

- 命令：`cd src/dfh_tradeoff && ../../../../.venv/bin/python accept_dfh.py --tag r2`。其余同 DFH-A1，判据不变；A9 判据改为“重算与 exp3 差 ≤ 1e-12 且 ≤ 1”。
- 结果（22:46–22:50，status `failed`，`exit_code` = 1）：
  - A1–A11 及 A1(M = 16) 全部通过。
  - A7：参考、bfp7/6/5 加 RU 与逐 PRB 均取到有限库穷举最优，`optimal` = true；逐 PRB 穷举 4096 个组合，最优仍为统一格式。
  - A9：重算与 exp3 的差为 0 和 8.9e-16。原始经验均值最大 1.010 和 1.016，理想信号原始均值相对解析值的偏差最大 1.77%，属同一抽样量级。
  - A12：1125 项局部表逐位相同。我自加的 T 逐位相等检查在 3100/−90 和 3101/−70 失败，差为 3.6e-15 和 3.6e-15（相对约 1e-16），属求和顺序造成的末位差，因此退出码为 1。
- 修正：A12 的 T 改为相对差 ≤ 1e-12，并保留逐位标志；新增 `--only`，只重跑 A12。

### DFH-A1r3 · A12 定向重跑 `results/dfh_accept_20261202_r3_a12/`（登记 2026-12-02，运行前）

- 命令：`accept_dfh.py --only A12 --tag r3_a12`，含 M = 16 子进程。其余各项以 r2 为准，代码只改了 A12 的 T 判据和 `--only` 选项。
- 结果（22:53，status `done`，`exit_code` = 0）：A1(M = 16) 与 A12 通过。1125 项局部表逐位相同；T 的相对差分别为 1.1e-16、1.7e-16，3102/−50 逐位相同。
- 验收结论：A1–A12 全部通过（A1–A11 见 r2，A12 见 r3）。

### DFH-P1 · 8 RU 先导 `results/dfh_pilot_20261202/`（登记 2026-12-02，运行前）

- 命令：`cd src/dfh_tradeoff && timeout 1200 ../../../../.venv/bin/python run_dfh.py --phase pilot --workers 16`，由外层把真实退出码写入 `exit_code`。
- 作业：布局 4200–4202 × 噪声 −90/−70/−50 dBm × 2 个切分 × 3 个族，共 54 个作业，每作业单线程，最多 16 个进程。
- 预算：先导运行阶段墙钟 ≤ 20 分钟。
- 调试计时：此前在 scratchpad 用同一代码的前身对 4200/−70 dBm 计时（Cat A bfp 作业 78 s，Cat B bfp 作业 17 s，未登记），据此按 16 进程一次提交全部作业。
- 每个作业的流程：
  1. 计算 D05，选出 BFP9 参考 S0 并冻结；
  2. 在 S0 上做本族格式的固定扫描；
  3. 对选码侧失败的格式做嵌套加 RU（同一统一 qmap）和同预算换掩码诊断；
  4. 取族内统一两臂；
  5. 做逐 PRB 搜索：固定臂在 S0 上，可增臂在其统一最佳的掩码上；
  6. 把可增臂的逐 PRB qmap 回放到 S0；
  7. 盲评：复核样本 SE、128 slot 独立功率、完整序列化/反解析、整状态直算。完整盲评覆盖 BFP9 参考、族内 q9 基准、全库固定最佳、族内固定最佳、全部加 RU 结果与逐 PRB 解；其余固定格式只评复核样本 SE；
  8. 做见证分类。
- 产出：`rows/*.json`（含逐配置裕度及来源 `margins`、工作进程依赖哈希 `deps_sha256`）、`failures.json`。

### DFH-S1 · 先导汇总 `results/dfh_pilot_summary_20261202/`（登记 2026-12-02，运行前）

- 命令：`run_dfh.py --phase summary --name dfh_pilot_summary --src dfh_pilot_20261202`。
- 只读汇总，不重新计算，产出 `summary.json` 与 `tables.md`。

## DFH-20261203-01 · 16 RU 位宽扫描与 Cat A/B 对照图（任务书 `tasks/brief_DFH-20261203-01.md`，计划 `plan.md` 同名节）

新增代码（`src/dfh_tradeoff/`，不改动已有文件）：

| 文件 | 职责 |
| --- | --- |
| `sweep16.py` | D05（65535 个整 RU 子集，分块，三档噪声共用 S/I 项）、后向删除链、逐 n 扫描、选点独立复核、同族降位增补见证 |
| `accept16.py` | 16 RU 验收 B1–B10（独立 D05 与链、形状、手算编解码、序列化、SE、功率、账本、两切分一致） |
| `plot16.py` | 只读汇总：配对表、全部样本表、每 codec 一份 PDF/PNG 图 |

口径：plan.md DFH-20261203-01。env2 M = 64（16 RU × 4，n_col = 8，8 行），U = 4，B = 50，PRG = 2，64QAM，完美 CSI，P_max = 10 mW/天线/PRB；信道根种子 20261129，M ≠ 16 时种子末尾追加 64；符号流同 DFH-20261202-02（选码 `[1, d, |噪声|, i]`、复核 `[2, …]`、冻结功率 `[3, …]`、独立功率 `[194, …]`）。

- 链：每个 PRG 从全开逐级删 1 个 RU，保留删后理想 ZF 值最大者（并列取掩码整数最小者）；每个 (布局, 噪声) 一条链，两切分与全部 codec 共用。
- 扫描：BFP/BSC/μ-law 各 9…3 bit、两切分，Cat B 另有固定 64QAM 调制压缩单点；每个格式在全部 n = 1…16 上算选码指标（冻结功率样本 16 slot、限值 1 − 3·m_q、选码样本 1 slot 真实重构 SE ≥ T·(1 + δ)），不提前停止。
- 裕度：历史工程值（`model_dfh.margin_table`，m_q 来自 M3-V1r/WS-P，δ 来自 WS-01，缺失配置按 DFH-20261202-02 回退规则），逐格式与来源写入行文件；未在 16 RU 上重新校准。
- 选点：最小筛选达标 n；独立复核 = 复核样本 SE ≥ T 且 128 slot 独立功率最大比 ≤ 1。状态：`pass_verified`、`recheck_fail`、`no_candidate`，另标 `d05_zf_below_T`。只有 `pass_verified` 计入图中 RU 数。
- 见证：9 位 `pass_verified` 于 n9；低位 w 于 n_w > n9 `pass_verified`；固定低位臂（w 于 n9 链状态）独立 SE < T；逐 PRG 超集；wire(w, n_w) < wire(9, n9)。初步见证补齐三臂 128 slot 功率与完整序列化/逐帧反解析。
- 资源：每进程单线程，最多 16 个进程。墙钟额度：先导 ≤ 20 分钟，总运行 ≤ 100 分钟；若先导显示不足，正式只跑 4410–4415（全部噪声与 codec）。
- 外层包装：`timeout` 保护，真实退出码写入结果目录 `exit_code`。

### S16-A1 · 验收 `results/s16_accept_20261203/`（登记 2026-12-03，运行前）

- 命令：`cd src/dfh_tradeoff && timeout 1500 ../../../../.venv/bin/python accept16.py`，2 个单线程进程。
- 内容：B1–B10，见 `accept16.py` 文件头；布局只用先导 4400（−70 dBm 的链状态 n = 8 做状态级检查，B2/B3 用三档噪声）。
- 判据：独立 D05 的 T、ZF 上限与 MRT 参考相对差 ≤ 1e-10，主导者相同；分块与不分块相对差 ≤ 1e-12（另报逐位），单噪声与三噪声同算逐位相同；链与独立重推相同，嵌套、每档恰 n 个 RU；手算与编码器整数逐位相同；序列化核对错误项全为 0；局部与整状态 SE 相对差 ≤ 1e-8；功率重算差 ≤ 1e-12 且 ≤ 1；快慢账本 0 B；两切分同一输入；计费条目一致。
- 结果（08:54:27–08:58:30 UTC，`status` = done，`exit_code` = 0，墙钟 243 s，`accept.json` 的 `all_ok` = true）：
  - B2/B3：4400 三档噪声的 T 与独立 SVD 伪逆实现相对差 ≤ 2.3e-16，ZF 上限相对差 ≤ 1.7e-16，三档均为 ZF 主导、ZF 可达 T；
    分块与不分块逐位相同，单噪声与三噪声同算逐位相同；链与独立重推逐项相同，嵌套、每档恰 n 个、n = 16 全开均成立；
    每步最大与次大候选的最小相对间隔 4.9e-9（−70 dBm），无精确并列。链状态的理想 SE 在 n ≥ 2 时与同 RU 数最佳子集相同（该布局）。
  - B1 形状、B4（`A3_hand_iq`）、B5（`A4`/`A5`）、B6（`A8`，相对差 ≤ 3e-16）、B7（`A9`，差 ≤ 3.3e-16，最大 0.99993）、
    B8（`A10`，384 个 RU、6 次完整序列化，0 B）、B9（`A11`，27 例逐位相同）、B10（两切分同一信道/符号/权值，计费条目一致）全部通过。
  - A9 另报：原始经验均值最大 1.014（7-1）和 1.015（7-2x），理想信号原始均值相对解析值的偏差最大 1.99%，属层符号抽样波动。

### S16-P1 · 先导 `results/s16_pilot_20261203/`（登记 2026-12-03，运行前）

- 命令：`cd src/dfh_tradeoff && timeout 1200 ../../../../.venv/bin/python sweep16.py --phase pilot --workers 16 --ser all`。`--ser all`：全部选点另做完整序列化/逐帧反解析（单点约 0.8 s），选点状态要求逐帧核对也通过；见证三臂同样补齐。
- 作业：D05 2 个布局（4400、4401）；扫描 2 布局 × 3 噪声 × 2 切分 × 3 族 = 36 个作业。
- 产出：`d05/<布局>.json`、`rows/<布局>_<噪声>_<切分>_<族>.json`、`failures.json`、`log.txt`、`exit_code`。
- 结果（08:58:46–09:06:38 UTC，墙钟 472 s，`status` = done，`exit_code` = 0，36 行、0 失败）：
  - D05：4400 三档均 ZF 主导且 ZF 可达 T；4401 三档均 MRT 主导，整 RU ZF 理想上限低于 T（`d05_zf_below_T`），其 18 行全部无解。
  - 4400 的 9 位在两切分、三族均 `pass_verified`（n = 4、4、5，对应 −90/−70/−50 dBm；Cat B μ-law 9 位在 −90 dBm 需 n = 6）。
  - 初步净节省见证 6 个，三臂（9 位基准、固定低位、增补）的 128 slot 功率与完整序列化/逐帧反解析全部通过；另有增 RU 不省字节 1 例（Cat B μ-law 7，−70 dBm，+0.6%）、固定低位独立 SE 已达 T 的筛选保守例 5 个、Cat B μ-law 相邻位宽反转 2 例。
  - 汇总 `results/s16_summary_20261203_pilot/`（S16-S1 先导部分，`exit_code` = 0，图点核对 513 点 0 不一致）。该目录的图用的是修正分母标注位置之前的 `plot16.py`，数值不受影响。
  - 外推：先导 2 个布局 472 s，正式 12 个布局约 25 分钟，在总额度内，正式组按 12 个布局全部运行。

### S16-F1 · 正式扫描 `results/s16_formal_20261203/`（登记 2026-12-03，运行前）

- 命令：`cd src/dfh_tradeoff && timeout <剩余额度> ../../../../.venv/bin/python sweep16.py --phase formal --workers 16 --ser all [--layouts 4410 … 4415]`。
- 作业：4410–4421（或预算不足时 4410–4415）× 3 噪声 × 2 切分 × 3 族。布局为聚类单位。
- 结果（09:06:55–09:34:13 UTC，墙钟 1638 s，`status` = done，`exit_code` = 0，216 行、0 失败）：按先导外推全部 12 个布局运行。
  - D05：−90/−70/−50 dBm 分别有 9/11/11 个状态由 MRT 主导；整 RU ZF 理想上限可达 T 的只有 5/1/1 个（4412、4413、4417、4420、4421 于 −90；仅 4421 于 −70、−50）。ZF 理想上限与参考 max(ZF, MRT) 之比的中位数为 0.890/0.675/0.175。4413/−90 虽 ZF 可达 T，Cat A 全部无解，Cat B 只有 BFP8/7、BSC9、μ-law 8 与调制压缩在 n = 10 通过。
  - 1548 个（状态 × 切分 × 格式）选点：`pass_verified` 115、`recheck_fail` 1（4421/−90 Cat B μ-law 9，n = 5，复核 SE 比 T 低 4e-4）、`no_candidate` 1432（其中 1247 个在 ZF < T 的状态）。全部 115 个通过点的完整序列化核对错误项为 0，128 slot 功率最大比 0.99985，复核 SE 超出 T 的最小值 1.2e-4。
  - 初步净节省见证 27 个，三臂完整核对全部通过；增 RU 不省字节 3 例；固定低位在 9 位掩码上独立已达 T 的筛选保守例 9 个（不计为见证）；Cat B μ-law 相邻位宽反转 3 例；选码侧可行性对 n 不单调（加 RU 后反而不可行）14 例。

### S16-S1 · 汇总与图 `results/s16_summary_20261203/`（登记 2026-12-03，运行前）

- 命令：`cd src/dfh_tradeoff && ../../../../.venv/bin/python plot16.py --src s16_formal_20261203`（先导另以 `--src s16_pilot_20261203 --tag pilot` 汇总）。
- 只读汇总：`pairs.csv`（配对表）、`samples.csv`（全部样本 × 格式 × n 的扫描结果）、`tables.md`、每 codec 的 `fig_<codec>.pdf/png`、`replay.md`（重放命令）。
- 统计：图中 RU 数为两切分共同 `pass_verified` 的布局上的均值，95% 区间为按布局自举（10000 次，种子 20261203）；覆盖为各切分 `pass_verified` 数 / 状态数；零共同通过留空，共同通过 < 3 标注。
- 另附事后诊断表 `zf_target_sensitivity.csv`：只用行内保存的逐 n 选码侧值，以 0.98·ZF 理想上限代替 D05 的 T 重判最小 n；未做独立复核，不计入主结果（登记理由：正式组 D05 显示多数状态由 MRT 主导、ZF 达不到 T）。
- 结果：正式汇总 `results/s16_summary_20261203/`（09:34，`exit_code` = 0，图点核对 513 点 0 不一致）；`_r2`（09:36，只改调制图类目换行与脚注，`pairs.csv`、`samples.csv` 与首版逐字节相同）；`_r3` 见下条补充（09:39，`exit_code` = 0，图点 520 点 0 不一致，其中孤立点 7 个，`pairs.csv` 与首版逐字节相同）。`_r4` 见其后补充（09:50，`exit_code` = 0，图点 523 点 0 不一致，`pairs.csv`、`samples.csv`、`selected.csv`、`witnesses.csv` 与首版逐字节相同，`tables.md` 只差图点计数行）。交付图以 `_r4` 为准。

- 补充（2026-12-03，Codex 交付补记与任务书末尾先导图检查，运行前登记）：`plot16.py --src s16_formal_20261203 --tag r3` → `results/s16_summary_20261203_r3/`，只读已登记原始行重绘，不启动仿真。改动只在图：仅单个切分通过（共同通过为 0）的位宽点在 RU 面板以孤立菱形画该切分自身均值（虚线为其按布局自举区间）并标 k；三档噪声的 RU 面板共用纵轴；图注写明纵轴为“通过冻结筛选后完成独立复核的最小候选每 PRG RU 数”，菱形不可作配对比较。图点核对新增孤立点项。

- 补充 r4（2026-12-03，终稿核对，运行前登记）：r3 的调制压缩图 RU 行三档纵轴不同，也未注明冻结筛选加独立复核口径，不满足补记中“同一行共用 RU 纵轴”。`plot16.py --src s16_formal_20261203 --tag r4` → `results/s16_summary_20261203_r4/`，只读已登记原始行，不启动仿真。只改 `fig_mod`：RU 行与比值行各自三档共用纵轴，RU 行纵轴标签与图注写明口径，灰色 Cat B BFP9 参照点纳入图点核对。三张 codec 图与 r3 同代码。

### S16-D1 · 编解码失真诊断 `results/s16_diag_20261203/`（登记 2026-12-03，运行前）

- 命令：`cd src/dfh_tradeoff && ../../../../.venv/bin/python diag16.py`（单进程，正式组结束后运行，不超过 16 个进程）。
- 内容：4400/−70 dBm、链 n = 8 的选码样本上，BFP/BSC/μ-law 9…3 bit 对 Cat B 层符号（64QAM + DMRS）与 Cat A 天线 IQ 的往返失真：线性分解 x̂ = g·x + d 的 SDR、|g| 与功率比。
- 目的：检验先导中 Cat B 位宽非单调（同一状态 BFP6 的选码 SE 低于 BFP5、μ-law 9 位低于 8 位）是否来自离散星座载荷的量化，而 Cat A 类高斯载荷单调。
- 结果（09:34，`status` = done，`exit_code` = 0）：Cat A 天线 IQ 三族 SDR 均随位宽单调，约 6 dB/bit（BFP 49.6 → 13.3 dB）。Cat B 层符号：BFP 为 50.6、70.8、272.5、33.1、27.5、21.0、14.3 dB（9 → 3 bit），μ-law 为 46.5、272.5、36.9、30.3、31.5、25.6、15.6 dB，均非单调；BSC 单调（55.4 → 15.4 dB）。272.5 dB 即数值精度：BFP7 与 μ-law 8 把数据 RE 上的 64QAM 星座精确映射为同一比例（|g| = 1.0066）的副本（往返作用于整个层网格，分解只在数据 RE 上计算），BFP6 则带 |g| = 0.968 的缩放与 33 dB 失真。

## DFH-20261203-02 · 64 个单天线 O-RU、逐 PRB mean sum SE 曲线（任务书 `tasks/brief_DFH-20261203-02.md`，计划 `plan.md` 同名节）

新增代码均在 `src/dfh_tradeoff/`，不改已有文件、共享模块或其他主题：

| 文件 | 职责 |
| --- | --- |
| `model64.py` | K = 1 维度适配、逐 PRB 后向删除链（Python 整数/十六进制掩码）、逐点评估（冻结功率规程、复核/选码样本 SE、128 slot 独立功率逐 PRB 最大比）、K = 1 账本与完整序列化核对 |
| `fast64.py` | `gnn_compression/m3/fast3.py` 的副本，只把 SE 11 每 bundle 的 TRX 数改为参数（fast3 写死 4） |
| `sweep64.py` | 链阶段与扫描阶段（先导/正式） |
| `accept64.py` | 验收 C1–C10 |
| `plot64.py` | 汇总、按布局自举区间、绘图与机器可读图点（登记 P64-S1 时补） |
| `run64.sh` | 外层 `timeout` 包装，真实退出码写 `exit_code`，stdout 写 `stdout.txt`；目录已存在且非空时拒绝运行 |

只读复用：`gnn_compression/m2`（env2、zf2 的 ZF/评分）、`m3`（cand3、exp3 的 Score/Ledger.streams/recon_slot/indep_power、ledger3、parse3、proto3、codec3、se3、exp50.cs_init）、`m4/score4` 的 local71/local72、`model_dfh` 的 `margin_table`/`name`/`new_checks`/`bad_of`、仓库根 `oran/compression`。进程内把 cand3 的模块级常量设为 M = 64、K = 1、N_RU = 64（`model64.set_dims64`），状态以 `prg = 1` 构造（每 PRB 自己的 CSI、ZF、激活与 c_b）。

公共口径（全部 P64 运行）：

- 场景：`env2.drop(d, 64, 1, 4, 50, 0)`，64 个格点各一个单天线 O-RU，β 逐站点独立；4 UE、50 PRB、四径频选、完美 CSI、64QAM、P_max = 10 mW/天线/PRB、噪声 −90/−70/−50 dBm、信道根种子 20261129。
- 链：每个 (布局, 噪声, PRB) 从全开逐级删 1 根天线，保留该 PRB 理想 ZF sum SE 最大者，并列取删后掩码整数最小；N ∈ {4, 8, 16, 24, 32, 48, 64}，两切分和全部格式共用。
- 格式：Cat A（`7-1`）与 Cat B（`7-2x`，fx16 权值）各 BFP/BSC/μ-law 9…3 bit；Cat B 另有固定 64QAM 调制压缩（数据 3 bit/I 或 Q）。
- 每点：冻结功率规程（16 slot，限值 1 − 3·m_q，m_q 为 `margin_table` 历史值，不重新校准、不事后改动）；主值 Y = 复核样本（种子 [2, d, |噪声|, 0]）逐 PRB sum SE，另存选码样本值；独立功率 128 slot（种子基 194）逐 PRB 最大比，> 1 + 1e-6 标 `indep_power_exceed`，冻结规程 8 轮仍超限标 `frozen_infeasible`，均保留原始 SE；fast64 线路字节（frame + 20 B/帧）与逐 RU 字节。不设 SE 门限、不过滤样本。
- 资源：每进程单线程，最多 16 个进程；GPU 不用。

### P64-A1 · 验收 `results/p64_accept_20261203/`（登记 2026-12-03，运行前）

- 命令：`src/dfh_tradeoff/run64.sh p64_accept_20261203 1500 accept64.py`（单进程）。
- 布局只用先导 4400（链的独立重推用三档噪声，其余项用 −70 dBm）。
- 判据：C1 维度与站点（64 个互异站点 = 天线位置、β 每组 4 个互异、UE 与小尺度同 K = 4 布局、Ĥ ≡ H、50 个单 PRB 组）；C2 64 位掩码往返与边界，并记录旧 int64 路径失效；C3 链独立重推顺序逐项相同、理想值相对差 ≤ 1e-10、嵌套/恰 N 根/N = 64 全开、无精确并列；C4 理想发射时 se_prb 与 zf2 闭式值、压缩重构上 se_prb 与逐 RE 显式 se_indep 相对差 ≤ 1e-8；C5 Cat A/B 重构手算逐位相同、权值整数与误差界、1 TRX/bundle；C6 独立功率显式重算相对差 ≤ 1e-12 且与 exp3.indep_power 逐位相同；C7 逐 PRB 局部与整状态直算 c/可行性逐位相同、SE 相对差 ≤ 1e-8；C8 fast64 与完整序列化 + 逐帧反解析、ledger3 size_only 0 B，错误项 0，每 RU eAxC 数 1/4，并记录 fast3 原版对 Cat B 的差值；C9 共用输入同一对象、两个独立上下文逐位复现；C10 Cat B 调制压缩与理想前传 ZF 的 SE 相对差 ≤ 1e-3。`accept.json` 的 `all_ok` 为真才进入先导。
- 结果（11:33:00–11:35:16 UTC，`status` = done，`exit_code` = 0，`accept.json` 的 `all_ok` = true）：
  - C3：4400 三档噪声 × 50 PRB 的删除顺序与独立 SVD 伪逆重推逐项相同，理想值相对差 ≤ 8.4e-15；每步最大/次大最小相对间隔 6.7e-11（−90）、1.4e-10（−70）、4.6e-10（−50），无精确并列；嵌套、恰 N 根、N = 64 全开均成立。−70 dBm 下 50 个 PRB 的不同掩码数：N = 4 为 10、N = 8 为 32、N = 16 为 49、N = 48 为 50；逐 PRB 理想 SE 峰值落在 N = 60–64。
  - C1/C2/C4–C7/C9：64 个互异站点、β 逐站点独立、UE 与小尺度同 K = 4 布局；全开 = `ffffffffffffffff`；旧路径反例：`np.arange(1, 1<<64, dtype=np.int64)` 报 ValueError，`zf2.masks_to_keys(全开 64)` 得 −1，`np.int64(2^64−1)` 报 OverflowError。接收端相对差 ≤ 1.7e-15；重构手算逐位相同，fx16 权值误差 ≤ 2^-16·√P、无削波、每 bundle 1 TRX；独立功率显式重算相对差 ≤ 2.0e-15，且与 exp3.indep_power 逐位相同；局部与整状态 c/可行性逐位相同、SE 相对差 ≤ 2e-16；两个独立上下文逐位复现。
  - C8：7 个点（两切分、N = 4/8/24/64）完整序列化 + 逐帧反解析错误项 0，与 fast64、ledger3 size_only 均 0 B；每 RU eAxC 数 7-1 为 1、7-2x 为 4。fast3 原版对 Cat B 多计 9,820（BFP9，N = 4）至 157,824 B/slot（mod，N = 64），即每个发送的 fx16 bundle 多 12 B。
  - C10：Cat B 调制压缩与理想前传 ZF 的 SE 相对差 7.7e-5–1.1e-4（N = 64/24/4），c_b = 1。

### P64-P1 · 先导 `results/p64_pilot_20261203/`（登记 2026-12-03，运行前）

- 命令：`src/dfh_tradeoff/run64.sh p64_pilot_20261203 1200 sweep64.py --phase pilot --workers 16 --ser ends`。
- 作业：链 2 个布局（4400、4401）；扫描 2 布局 × 3 噪声 × (Cat A 3 族 + Cat B 4 族) = 42 个作业，每作业 7 格式（mod 为 1）× 7 个 N。`--ser ends`：全部格式在 N = 4 与 64 做完整序列化/逐帧反解析并与 fast64 比较。
- 产出：`chains/<布局>.json`、`rows/<布局>_<噪声>_<切分>_<族>.json`（每点布局级值与逐 PRB 的 SE/选码 SE/c/冻结比/独立功率/逐 RU 字节）、`failures.json`、`log.txt`、`exit_code`。
- 转全量门槛：验收已通过；先导 0 失败、退出码 0；全部序列化点错误项 0 且与 fast64 0 B；抽查点独立功率记录齐全。按先导各作业耗时之和 × 6 / 16 外推正式墙钟，≤ 63 分钟（70 分钟扫描额度留 10%）则正式跑 4410–4421，否则冻结为 4410–4415 并报告实际分母。

- 结果（11:35:46–11:47:32 UTC，墙钟 694.5 s，`status` = done，`exit_code` = 0，42 行、0 失败，1,806 个点）：
  - 链：每布局 8.5 s；每步最小相对间隔 6.7e-11–1.5e-9，无精确并列。
  - 516 个序列化点（全部格式 × N = 4、64）错误项 0，与 fast64 线路字节、帧字节、帧数全部 0 B。
  - 全部点都有 128 slot 独立功率记录，最大比 0.999986，没有超限；64 个点为 `frozen_infeasible`（冻结规程 8 轮后个别 PRB 的冻结样本比略超限值，例 4400/−70 Cat A BFP4 N = 8 的 PRB 24：0.98224 > 0.98058，c_b = 0.98098，独立功率 0.98695），其余 `ok`。
  - 汇总 `results/p64_summary_20261203_pilot/`（P64-S1 先导部分，`exit_code` = 0，图点 1,050 个、0 不一致）。
- 外推与决定（11:48 UTC）：按登记字面（先导作业耗时之和 10,157 s × 6 / 16）为 63.5 分钟，略超 63 分钟门槛。差额来自只在先导做的非 9 bit 序列化（`--ser ends`；正式为 `ends9`）：按逐点耗时，N = 64 的序列化约 Cat B 12 s/点、Cat A 3 s/点，先导中共约 1,630 worker·s。扣除后正式外推为 (10,157 − 1,630) × 6 / 16 = 53 分钟，最长作业 499 s，估计墙钟 55–57 分钟，低于计划的 70 分钟扫描额度，因此按计划“按先导速度能否在扫描预算内完成 12 个布局”的规则跑全部 4410–4421。字面值与修正值均记录于此和报告中。
- 先导后唯一代码改动：`sweep64.job_cost` 的提交顺序改为 Cat A 在前、同层内 4410–4415 在前（只影响调度，不影响任何数值）。若 70 分钟超时，缺失的作业落在后 6 个布局的 Cat B，前 6 个布局保持完整，可按计划冻结为 4410–4415 的分母。

### P64-F1 · 正式 `results/p64_formal_20261203/`（登记 2026-12-03，运行前）

- 命令：`src/dfh_tradeoff/run64.sh p64_formal_20261203 4200 sweep64.py --phase formal --workers 16 --ser ends9 [--layouts 4410 … 4415]`。
- 作业：12（或 6）个布局 × 3 噪声 × 7 族；`--ser ends9`：每作业 9 bit（mod 作业为 mod）在 N = 4 与 64 做完整序列化核对。
- 统计（汇总时）：每点先在 50 PRB 取均值得布局级值，再对布局等权平均；按布局自举 5,000 次（种子 20261203）给 95% 百分位区间；三档噪声分开。

### P64-S1 · 汇总与图 `results/p64_summary_20261203[_tag]/`（登记 2026-12-03，运行前）

- 命令：`src/dfh_tradeoff/run64.sh p64_summary_20261203[_tag] 900 plot64.py --src <扫描目录> [--tag <tag>]`（先导汇总用 `--tag pilot`）。只读已登记行文件，不启动仿真。
- 产出：`points.csv/json`（每 (噪声, 切分, 格式, N) 的均值、按布局自举 95% 区间、布局数、非 ok 布局数、理想前传参照、平均线路字节）、`layouts.csv`、`prb.csv.gz`、`compensation.csv`、`tables.md`、`figcheck.json`、`replay.md`；图 `fig_<bfp|bs|mu>_catA/catB`、`fig_mod_catB` 与注明不适用原因的 `fig_mod_catA`（PDF + PNG）。
- 图：三档噪声三面板，横轴 N，纵轴 mean sum SE，9…3 bit 各一条线（参考调色板类别槽 1–7 + 不同标记，经 dataviz 校验），灰色虚线为同掩码的理想前传 ZF；同 codec 同噪声的 Cat A 与 Cat B 共用纵轴范围；有布局状态非 ok 的点画空心。
- 派生表 `compensation.csv`：同 (布局, 噪声, 切分, 族)，9 bit 于 N 为基准，低位 w 于更大 N′ 的 SE 不低于基准且线路字节更少、两点状态均 ok 的最小 N′；只用已记录值。

- 补充（2026-12-03 11:55 UTC，运行前登记）：先导汇总后 `plot64.py` 只增加 `pairs.csv`（同布局 Cat A − Cat B 配对差与按布局自举区间）、`diagnostics.json`（两个独立符号 slot 的 SE 差、c_b 分位、状态分布、理想 SE 对 N 的非单调、掩码与线路字节对噪声档的依赖）及对应表段；图、`points.csv` 与 `compensation.csv` 的计算不变。正式组结束后以同一版本另跑 `run64.sh p64_summary_20261203_pilot_r2 900 plot64.py --src p64_pilot_20261203 --tag pilot_r2`，使先导诊断数字可追溯。

### P64-V1 · 正式组抽查重放 `results/p64_replay_20261203/`（登记 2026-12-03，运行前）

- 命令：`src/dfh_tradeoff/run64.sh p64_replay_20261203 900 replay64.py --src p64_formal_20261203 --summary p64_summary_20261203 --workers 8`（正式组与正式汇总结束后运行，总进程数不超过 16）。
- 选点（确定性，见 `replay64.py` 文件头）：每个 (噪声, 切分, 族) 的第一个补偿实例的基准与补偿两端；每个切分独立功率最大比的点、第一个 `frozen_infeasible` 点及至多 3 个独立功率超限点；首个正式布局 −90 dBm 的 Cat B BFP7、μ-law 8、BFP3 与 Cat A BFP3（N = 64），Cat B 调制压缩 N = 4。
- 判据：每点从链文件新建上下文重算，与行文件逐位相同（逐 PRB 的 SE、选码 SE、c_b、冻结可行/比、独立功率；布局级 SE、状态、线路字节、帧字节、帧数、逐 RU 字节）；完整序列化 + 逐帧反解析错误项 0，且与 fast64 一致。`replay.json` 的 `all_ok` 为真。补偿实例只有两端都通过才可用于前传权衡结论。
- P64-V1 补充（2026-12-03 12:10 UTC，运行前）：正式组运行中出现 Cat A μ-law 7、N = 8 的独立功率超限点（4413/−70 PRB 17 为 1.0001039，4412/−90 PRB 18 为 1.0000145），状态保持 `indep_power_exceed`。`replay64.py` 对每个超限 PRB 另做诊断（不改变状态与功率口径）：显式循环重算 128 slot 独立值与 16 slot 冻结值，须与行文件相对差 ≤ 1e-12；用未登记过的诊断流 `[195, d, |噪声|, i]`（1,024 slot）估计该 PRB 的最大天线比及其标准误。scratchpad 代码测试（单进程，与正式组并行，64 核机负载 16）已核对：4413/−70 PRB 17 显式 128 slot 1.0001039325549752、16 slot 0.9978485081111913，与行文件逐位相同；Cat B（先导 4400/−70 BFP6 N = 8，PRB 0/30）显式 Δ 二次型与行文件相对差 ≤ 1.2e-15。
- P64-V1 补充（2026-12-03 12:44:37 UTC 改动，正式组结束后、重放启动前；重放快照含此版本）：功率诊断的触发条件由“入选理由含 indep_exceed”改为“该点行文件中有任何 PRB 独立功率 > 1 + 1e-6”，使以“最大比”入选的超限点也做诊断；选点规则与判据不变。

### DFH-20261203-02 运行结果（2026-12-03 运行后补记；详见 `tasks/report_DFH-20261203-02.md`）

- **P64-F1** `results/p64_formal_20261203/`：11:49:08–12:44:04 UTC（Python 11:49:13–12:44:00），墙钟 3,287 s（链阶段 9.1 s），`exit_code` 0，`status` done，252/252 作业，`failures.json` 为空。10,836 个布局级点：`ok` 10,621，`frozen_infeasible` 199（Cat A μ-law 5/3、BFP3/4/5、μ-law 4、BSC3；共 280 个 PRB），`indep_power_exceed` 16（Cat A 10、Cat B μ-law 9 6；每点 1 个 PRB），无两者同时出现。独立功率最大比 1.0003176（4416/−50 Cat A BFP6 N = 16 PRB 13）。完整序列化 504 个点（每作业 9 bit 或 mod 在 N = 4、64）错误项 0，与 fast64 一致。作业耗时和 52,075 worker·s（Cat A 43,508，Cat B 8,567），与扣除先导专用序列化后的外推（53 分钟，含尾部 55–57 分钟）一致。
- **P64-S1 正式** `results/p64_summary_20261203/`：12:44:18–12:44:44 UTC，`exit_code` 0；图点 1,050 = 期望，不一致 0；产出 10 个图文件对（PDF + PNG）、`points.csv/json`、`layouts.csv`、`prb.csv.gz`、`compensation.csv`、`pairs.csv`、`diagnostics.json`、`tables.md`、`figcheck.json`、`replay.md`。
- **P64-S1 先导重跑** `results/p64_summary_20261203_pilot_r2/`：12:44:18–12:44:30 UTC，`exit_code` 0，图点 1,050、不一致 0；先导诊断数字以此目录为准（原 `p64_summary_20261203_pilot` 保留不动）。
- **P64-V1** `results/p64_replay_20261203/`：12:44:55–12:46:03 UTC，8 进程，`exit_code` 0，`all_ok` = true，38 个点（补偿两端 24、超限 6、各切分最大比 2、`frozen_infeasible` 1、关键点 5）全部与行文件逐位相同，完整序列化错误项 0、与 fast64 一致。8 个超限 PRB 显式重算与行文件相对差 ≤ 1.1e-15（128 slot 独立值与 16 slot 冻结值）。诊断流 1,024 slot：5 个 PRB 低于 1（0.99962–0.99997），超限属 128 slot 抽样；4416/−50 Cat A BFP6 PRB 13 为 1.000167 ± 0.00009（z = 1.8）；4419/−90 Cat B μ-law 9 PRB 14 在 N = 16/24/64 为 1.000110–1.000142 ± 0.00003（z = 3.9–5.0），即冻结 16 slot 估计（0.99928–0.99931）比 1,024 slot 值低约 0.00083，约为 16 slot 真实标准误（1,024 slot 逐 slot 标准差 0.00096/√16 = 0.00024）的 3.5 倍。状态与功率口径不变。
- **结论（受控链上的测量，不是给定 N 的最优激活）**：
  1. 选择链与噪声档无关（掩码三档逐 PRB 相同，线路字节与噪声无关）；理想 ZF 36/36 个状态在 N = 48 达峰、N = 64 略降（最大 0.146 bit/s/Hz）。
  2. 高位宽（≥ 8 bit，Cat B 另含 7 bit 与 mod）在三档噪声下都贴近理想；−90 dBm 下低位宽为量化受限：Cat A 随 N 继续上升，Cat B 在 N ≥ 16 饱和（例 BSC3：Cat A 20.19 → 24.85，Cat B 20.10 → 20.35，N = 4 → 64）。
  3. 同格式 Cat B 线路字节为 Cat A 的 3.58–4.09 倍（K = 1 时每 RU 4 个层 eAxC + SE 11）；Cat B 无损的 mod 在 N = 64 为 1,834 kB/slot，高于 Cat A BFP9 的 1,314 kB。
  4. 同族降位补偿实例 274/9,072，全部在 −70/−50 dBm，−90 dBm 为 0；126 个是 N9 = 4 → N′ = 8（N = K = 4 的方阵 ZF 病态），线路字节节省 0.4%–24.5%（中位 12.2%）。重放核对了 12 个实例的两端；其余实例的线路字节依赖 fast64（全部 1,058 个完整序列化点 0 B 差）。

## DFH-20261203-03 · ZF 下 GNN v0 与 Girycki 等 TWC 算法 2 的逐 PRB 配对比较（任务书 `tasks/brief_DFH-20261203-03.md`，计划 `plan.md` 同名节）

登记时间 2026-12-03 15:01 UTC，全部条目运行前登记。新代码只在 `src/dfh_tradeoff/`：`zfcmp.py`（核心与扫描）、`accept_zfcmp.py`、`verify_zfcmp.py`、`time_zfcmp.py`、`plot_zfcmp.py`；外层包装沿用 `run64.sh`（timeout、`exit_code`、`stdout.txt`）。只读复用：`gnn_compression/m1/{algos10,gnn10,score10,sim10}.py`、`m2/{env2,zf2}.py`，GNN 权重 `gnn_compression/results/m1_train_20261128/zf_gnn_s{17,37,71}/model.pt`（sha256 记入各运行 `metadata.json` 与 `accept.json`），P64 链文件只作参照。

### 共同口径

- **场景**：与 P64 相同，`env2.drop(d, 64, 1, 4, 50, 0)`，完美 CSI，P_max = 10 mW/天线/PRB，各 UE 同噪声 −90/−70/−50 dBm，根种子 20261129。每个 (布局, 噪声, PRB) 是一个独立状态 h = H[b]，[U = 4, 64]。
- **共用打分**：`zf2.eval_masks`（ZF 伪逆、逐天线上限 c² = P_max/max q、秩判据 Gram 特征值比 ≤ 1e-12），理想前传 sum SE。秩判据未通过的前缀记该 PRB 不发射（SE = 0），并单列计数；不参与最佳前缀。
- **方法**（各给 64 个 AP 的有序完整排序；N 根 = 前缀长度 N，N = 4…64 共 61 个，逐 PRB 嵌套）：
  - `alg2`：`algos10.zf_order`（第 i 轮各 UE 自己的第 i 强 AP，轮内按功率降序，已选跳过），与噪声无关。
  - `gnn{17,37,71}`：冻结解码。logit 为 batch = 1 前向（float32），与 `gnn10.decode_zf` 相同地取 s = 1/(1+exp(−logit))（float32），再用 `np.argsort(−s, kind='stable')`。这是主臂，保持方法输出原样。
  - 敏感性 `gnnL{s}`：同一 logit 直接按 float64 降序稳定排序。登记前的只读探针（scratchpad，4400 三档噪声 PRB 0/17/33）发现，64 AP 输入下 logit 最大 60–130，float32 sigmoid 后每个状态有 6–18 个 AP 的 s 恰为 1.0，冻结序在这些 AP 之间退化为按 AP 编号排序。本臂用于量化这一点，不替代主臂。
  - 敏感性 `alg2u`：算法 2 的另一读法，每轮每个 UE 取本轮开始时尚未选中的最强 AP。
- **固定 RAP**：主判定为每档噪声 N = 35 的 GNN（三个种子在布局内等权平均）− alg2。区间下界 > 0 记“GNN 高”，上界 < 0 记“算法 2 高”，否则记“未分辨出方向”。N = 4…64 的曲线以及各种子、敏感性臂的差只作描述。
- **等预算最大 SE**：每个方法在自己的 61 个前缀上取 SE 最大者，即每 PRB 打分 61 次，并列取最小 N。报告最佳前缀均值、N* 分布与全开均值，与固定 RAP 表分开；双方搜索空间同为各自排序的 61 个前缀。
- **统计**：先取每个布局 50 个 PRB 的均值，再对布局等权平均；按布局配对 bootstrap 5,000 次（种子 20261203），取 95% 百分位区间，所有统计量共用同一组重抽样下标。
- **预算**：≤ 8 个单线程 CPU 进程，全部运行墙钟合计 ≤ 20 分钟。

### ZC-A1 · 验收 `results/zfcmp_accept_20261203/`

- **命令**：`src/dfh_tradeoff/run64.sh zfcmp_accept_20261203 1200 accept_zfcmp.py`
- **范围**：布局 4400，三档噪声，50 个 PRB。
- **门槛**（定义见 `accept_zfcmp.py` 文件头），`all_ok` 为真才转先导：
  - Z1：论文叙述的独立算法 2 实现与 `zf_order` 逐项相同，且无精确功率并列；
  - Z2：checkpoint sha256；特征与训练快照逐位相同；新模型实例的 logit 逐位重放；倒序重编号等变 ≤ 1e-4；
  - Z3：最佳前缀与 `gnn10.decode_zf` 的 prefix 相同，阈值支路根数相同；
  - Z4：独立 SVD 右伪逆加显式接收矩阵与循环，在 N = 4/35/64 和最佳前缀上，SE、峰值功率、κ 的相对差 ≤ 1e-8，秩判据一致；
  - Z5：全开掩码为 ffffffffffffffff，各方法 SE 逐位相同；
  - Z6：排序是排列，前缀恰为 N 根、逐级嵌套，hex 可由排序重建；
  - Z7：score10 与 zf2 的相对差 ≤ 1e-8；
  - Z8：新进程重跑，除耗时外 JSON 逐位相同；
  - Z9：全开 SE 与 P64 先导链的 N = 64 理想值相对差 ≤ 1e-12。
- **描述项**：D1 并列与重编号依赖；D2 训练分布差异（m1 训练状态为 sim10 8 AP/3 UE/1 PRB、布局 0–299，与 4400 的特征及 logit 分位）；D3 算法 2 两种读法的差异。
- **说明**：同一脚本此前在 scratchpad 做过代码测试，未登记为结果。

### ZC-P1 · 先导 `results/zfcmp_pilot_20261203/`

- **命令**：`src/dfh_tradeoff/run64.sh zfcmp_pilot_20261203 600 zfcmp.py --phase pilot --workers 8`
- **范围**：布局 4400–4401。
- **产出**：`rows/<布局>.json.gz`，逐 (噪声, PRB) 记录：
  - 各方法的完整排序、61 个前缀的 SE、秩状态、峰值功率比与 κ、最佳前缀 N/SE；
  - N = 35 与最佳前缀的十六进制掩码；
  - GNN 的 logit、饱和数、并列组、阈值支路根数、冻结序与 logit 序前缀集合不同的 N、与 alg2 的 N = 35 重叠数、logit 与最强接收功率的 Spearman。
- **转正式门槛**：验收通过；0 失败、退出码 0；4400 的行与验收行除耗时外逐位相同（在汇总时核对）。

### ZC-F1 · 正式 `results/zfcmp_formal_20261203/`

- **命令**：`src/dfh_tradeoff/run64.sh zfcmp_formal_20261203 900 zfcmp.py --phase formal --workers 8`
- **范围**：布局 4410–4421。

### ZC-V1 · 正式组全量独立核查 `results/zfcmp_verify_20261203/`

- **命令**：`src/dfh_tradeoff/run64.sh zfcmp_verify_20261203 900 verify_zfcmp.py --src zfcmp_formal_20261203 --workers 8`
- **核查内容**（每个 PRB 状态）：
  - 算法 2 与另一读法的独立实现；
  - logit 逐位重放，并重建冻结序与 logit 序；
  - hex 掩码；
  - 8 个方法全部 61 个前缀的 SVD 独立 SE、峰值、κ 与秩，相对差 ≤ 1e-8，并由独立 SE 重取最佳前缀；
  - 全开 SE 相等，且与 P64 正式链的 N = 64 值相对差 ≤ 1e-12。
- **判据**：`verify.json` 的 `all_ok`。

### ZC-T1 · 计时 `results/zfcmp_timing_20261203/`

- **命令**：`src/dfh_tradeoff/run64.sh zfcmp_timing_20261203 900 time_zfcmp.py --src zfcmp_formal_20261203`
- **运行条件**：单进程、单线程，在 ZC-F1 与 ZC-V1 结束后、本人无其它计算进程时运行。
- **样本**：4410–4421 × 三档噪声 × PRB {0, 10, 20, 30, 40}，共 180 个状态，每状态按固定顺序重复 3 次。
- **预热**：4400、−70 dBm、PRB 0–9，每条流水线 3 次，不计时。
- **计时边界**：
  - GNN（每个种子）：feat（特征，含全开 ZF 行功率）、infer（转张量加前向）、rank（float32 sigmoid、排序、取 RAP = 35 前缀）；
  - 算法 2：`zf_order` 加取前缀；
  - SE 验算单列：一个掩码，以及 61 个前缀。
- **报告**：各阶段的 P50/P95（ms）。
- **核对**：计时得到的 N = 35 掩码与正式行 hex35 相同。

### ZC-S1 · 汇总与图 `results/zfcmp_summary_20261203[_tag]/`

- **先导命令**：`src/dfh_tradeoff/run64.sh zfcmp_summary_20261203_pilot 600 plot_zfcmp.py --src zfcmp_pilot_20261203 --p64 p64_pilot_20261203 --tag pilot`
- **正式命令**：`src/dfh_tradeoff/run64.sh zfcmp_summary_20261203 600 plot_zfcmp.py --src zfcmp_formal_20261203 --p64 p64_formal_20261203 --verify zfcmp_verify_20261203 --timing zfcmp_timing_20261203`
- **表格产出**：
  - `points.csv/json`、`pairs.csv`（判定，布局与 PRB 层面胜负计数）、`best.csv`、`layouts.csv`、`prb35.csv.gz`；
  - `diagnostics.json`、`counterexamples.json`（N = 35 差最大的 PRB、冻结并列的 N = 4 例、最低 Spearman、与总体符号相反的布局、N = 35 胜但最佳前缀负的计数、秩错误）；
  - `tables.md`、`figcheck.json`、`replay.md`。
- **图**：
  - `fig_se_vs_N`：每档噪声一个面板，画 alg2、GNN 冻结（三种子均值）的 95% 区间带，GNN logit 序画虚线，P64 后向链为灰色点线参照；
  - `fig_diff_vs_N`：GNN − alg2 的配对差与区间带，另画各种子差和 logit 序差；上排为全范围，下排为 N ≥ 24 放大。
- **核对**：图点不一致数为 0。

### DFH-20261203-03 运行结果（2026-12-03 运行后补记；详见 `tasks/report_DFH-20261203-03.md`）

- **ZC-A1** `results/zfcmp_accept_20261203/`：15:01:11–15:01:32 UTC，`exit_code` 0，`all_ok` = true。
  - Z1：算法 2 的 50 个 PRB 独立实现逐项相同，与噪声无关；每个 UE 内相邻功率的最小相对间隔 3.9e-6，无精确并列。
  - Z2：特征与训练快照、logit 重放最大差均为 0，重编号等变最大差 3.1e-5。
  - Z3：450 个最佳前缀掩码与 `decode_zf` 相同。
  - Z4：3,634 次独立 SVD 重算，SE 相对差 ≤ 3.4e-12，逐天线功率差 ≤ 7.0e-12·P_max，峰值比偏离 ≤ 6.7e-16。
  - Z7：score10 与 zf2 相对差 ≤ 8.3e-14。
  - Z8：新进程重放逐位相同。
  - Z9：与 P64 链差 0。
  - D1：冻结序与 logit 序的前缀集合在 N = 4 有 99–100% 的状态不同，N = 8 为 57–99%，N = 24/35 为 0；AP 倒序重编号后冻结序前缀集合最远到 N = 54 仍会变（种子 37），logit 序不变。
- **ZC-P1** `results/zfcmp_pilot_20261203/`：15:01:36–15:01:46 UTC，墙钟 5.0 s，`exit_code` 0，0 失败。4400 的行与验收行除耗时外逐位相同。
- **ZC-S1 先导** `results/zfcmp_summary_20261203_pilot/`：15:01:53–15:02:01 UTC，`exit_code` 0，图点不一致 0。
- **ZC-F1** `results/zfcmp_formal_20261203/`：15:02:01–15:02:19 UTC，墙钟 12.0 s，`exit_code` 0，12/12 个布局，0 失败。
- **ZC-V1** `results/zfcmp_verify_20261203/`：15:02:23–15:02:49 UTC，`exit_code` 0，`all_ok` = true。
  - 1,800 个状态 × 8 个方法 × 61 个前缀 = 878,400 次独立 SVD 重算，SE 相对差 ≤ 1.2e-11，峰值比偏离 ≤ 1.1e-15，κ ≤ 4.6e-14。
  - 秩失败 0；算法 2、另一读法、冻结序与 logit 序、hex 掩码的不一致数均为 0；logit 重放差 0；独立重取的最佳 N 与记录相同；全开与 P64 正式链差 0。
- **ZC-T1** `results/zfcmp_timing_20261203/`：15:02:53–15:03:05 UTC，`exit_code` 0，计时掩码与正式行一致，期间 1 分钟负载约 2.3。P50/P95（ms）：

  | 阶段 | P50 | P95 |
  |---|---|---|
  | GNN 特征 | 0.51 | 0.55 |
  | GNN 推理 | 1.35 | 1.40 |
  | GNN 排序与取前缀 | 0.023 | 0.029 |
  | GNN 合计 | 1.89 | 1.94 |
  | 算法 2 | 0.24 | 0.28 |
  | 单掩码 SE 验算 | 0.21 | 0.24 |
  | 61 个前缀 SE | 1.47 | 1.53 |

- **ZC-S1 正式** `results/zfcmp_summary_20261203/`：15:03:09–15:03:20 UTC，`exit_code` 0，图点不一致 0。
- **全部运行**：墙钟合计约 2.2 分钟，最多 8 个进程。
- **结论**（理想前传 ZF，同信道、同功率、同噪声的逐 PRB 配对）：
  1. **预登记主判定，N = 35 的 GNN − 算法 2**：三档都记“GNN 高”，但差值都在全开 SE 的 0.6% 以内。

     | 噪声 | 差 [95% 区间] | 相对全开 | 布局 +/− | PRB GNN 高/低 |
     |---|---|---|---|---|
     | −90 dBm | +0.0329 [+0.0150, +0.0550] | 0.07% | 11/1 | 467/133 |
     | −70 dBm | +0.0343 [+0.0165, +0.0563] | 0.16% | 12/0 | 531/69 |
     | −50 dBm | +0.0125 [+0.0056, +0.0209] | 0.5% | 12/0 | 550/50 |

     三个种子的差同号。冻结序与 logit 序在 N = 35 的掩码完全相同；算法 2 另一读法与原读法之差未分辨出方向。
  2. **曲线（描述性）**：
     - 小 N 时算法 2 远高：N = 4 时 −90/−70/−50 dBm 依次差 −32.8/−13.1/−0.72，区间不跨 0 的范围到 N = 13/14/13。
     - 改用 logit 序后，N = 4 时 GNN 仍只有 11.4/3.3/0.19，算法 2 为 37.9/13.5/0.73。
     - 中段 GNN 高：N = 16–43（−90）、18–48（−70）、17–48（−50）。
     - −90 dBm 的 N = 50–63 与 −70 dBm 的 N = 56–60，算法 2 又以约 0.001 的差高出。
  3. **等预算最大 SE（61 个前缀）**：两方的 N* 都接近 64（N* = 64 的比例：算法 2 0.988，GNN 0.95–0.96）。最佳前缀比全开只高 ≤ 0.0009 bit/s/Hz；GNN 对算法 2 区间为正，但差 ≤ 0.0009，约 0.002%。
  4. **参照**：P64 后向链在 N = 35 比两者都高（−90 dBm：48.524，GNN 48.461，算法 2 48.428）。
  5. **冻结解码的并列**：在小 N 下依赖 AP 编号。例：4418 PRB 13，冻结序 N = 4 的 SE 为 0.076，logit 序与算法 2 选出同一集合，SE 52.248。

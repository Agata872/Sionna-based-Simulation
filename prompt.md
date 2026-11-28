启动双 Agent 科研协作模式，严格遵守 AGENTS.md 和 COLLABORATION.md。先用 Herdr 在同一工作空间中找到 Claude Code（Claude Opus 5.5），再开始工作。

我们已经完成前期探索（第 3 节）。现在由你作为主研究员设计方案、监督 Claude 做实验，并根据结果调整方向、持续验证。你负责方案设计、结果审查、交叉审查和报告；Claude 负责实现、实验和独立审查。中间任务的交接不需要我参与，但第 6 节列出的决定要先问我。

## 1. 锚点论文与我们的扩展

- **[10]**：Girycki 等，"Learning-Based Precoding-Aware Radio Resource Scheduling for Cell-Free mMIMO Networks"，IEEE TWC 23(5), 2024（Zotero 条目 7RI5L52H，PDF 附件 77USX8VD）。
  - 场景：单天线 AP，每个 PRB 独立地做预编码感知的服务 AP 选择，预编码为 MRT 或 ZF。
  - 方法：启发式和强化学习。
- **EuCNC**：Girycki, Rahman, Guevara, Pollin，"Beamforming and Functional Split Selection for Scalable Cell-free mMIMO Networks"，EuCNC/6G Summit 2024（Zotero 条目 FPFJRE38）。
  - 选择波束赋形（MRT/ZF）和功能切分（7-1/7-2），在 SE ≥ κ·SE_max（κ = 0.98）的约束下使前传负载最小。
- **我们的扩展稿**：`studies/Dynamic to minimize the fronthaul load/paper/main.tex`。
  - 模型：多天线 O-RU，逐天线激活；O-RAN 压缩同时进入前传负载和 SINR；切分为 7-1 与 7-2x；O-DU 用估计 CSI。
  - 问题是嵌套的：外层选切分和压缩，使前传负载最小；内层在 SE ≥ κ·SE_max 下，使平均激活天线数 M̂ 最小。
- **获取 PDF**：两篇论文的 PDF 不在本地。Zotero Web API 凭据在 `~/.bashrc` 中，只加载使用，不要打印。取不到时把准确标题告诉我，我来下载。

## 2. 研究目标

### 第一步：用 GNN 求解 [10] 的天线分组问题

天线分组指：每个 PRB 上选择哪些天线（AP）参与服务，选择时考虑预编码；MRT 时还包括天线与 UE 的对应。

1. **复现原设定**：先在 [10] 的原设定下比较穷举（小规模）、[10] 的启发式（`studies/dynamic_split/heuristics10.py`）和全开。[10] 的强化学习方法仓库里没有实现，是否复现由你判断。
2. **推广到扩展稿模型**：多天线 O-RU 的逐天线激活，目标为内层问题（最少激活天线数）。
3. **评价指标**：与最优解的差距、达到 κ 目标的比例、对 AP 数、UE 数、每个 RU 天线数和噪声的泛化，以及推理时间。

注意：按最大 SE 的目标，ZF 全开几乎就是最优。据 [10] 的结果，ZF-RL 与全开接近；E8 中最佳子集比全开最多只高 1.2%。所以 ZF 下 GNN 的价值要在内层问题（少开天线）里体现；MRT 下，选择本身就会影响 SE。

### 第二步：逐 PRB 的动态压缩

在扩展稿的框架下（压缩进入模型，切分为 7-1 与 7-2x），对每个 PRB 从已有压缩方法中选择方法和位宽；必要时细到 PRB 内的 RE 组，例如 DMRS 与数据分开。目标是在 SE ≥ κ·SE_max 的约束下进一步降低前传负载。

- **已有方法**：O-RAN CUS 附录 A 的定点、BFP、块缩放、μ-law；只用于 7-2x 层符号的调制压缩；ZF 权值的压缩。实现见 `oran/compression/` 和 `oran/fronthaul.py`。
- **对照**：每个网络状态一组压缩配置（扩展稿现状）和固定 BFP9。
- **开销必须计入**：按 PRB 或 RE 组分别配置，会增加 section 报头和控制面开销，前传负载里必须算上。

### 分步还是联合

两步分开做，还是联合做（例如一个 GNN 同时输出激活和压缩配置），由实验结果决定。请在计划里事先写明判断依据，例如：联合方案在同一 SE 目标下要比分步方案多降多少前传负载，才值得增加的复杂度。

## 3. 已有材料与结论（先读，不要重复已完成的工作）

### 扩展稿的验证实验（E1–E8）

见 `studies/Dynamic to minimize the fronthaul load/Validation/experiments.md`。

- **E6/E7（3 个 AP 的受控场景）**：ZF 下，在同样的激活天线数下，逐天线激活比整 RU 激活的 SE 高 0.26–0.83 bit/s/Hz。简单排序方法（穷举各 RU 的激活数，RU 内按信道强度取天线）就能拿到这部分增益的 84–98%。
- **E8（16 根天线，U = 4）**：
  - 天线总数相同时，单天线分布式 RU 的 SE 高于共址多天线 RU：K = 4 时，多天线 RU 的 SE 上限只有单天线 RU 的 0.61–0.83 倍，差别来自宏分集。
  - 多天线 RU 只有逐天线激活，激活天线数才接近单天线 RU：K = 4 时比整 RU 激活少开 3.9–4.5 根。
- **功率约束问题**：扩展稿式 (poru)/(norm) 规定"每个 RU 共享 K·P_max"，这会让单根天线功率超过 P_max。E8 中 ZF 的解全部如此，最高达 6.6 倍。实验统一用逐天线 P_max。

### 跨 PRB 与压缩的前期验证

- **`Validation/cross_prb_zf/`**：在 PRB 之间交换用户速率，以减少 RU–PRB 数。
- **`Validation/joint_prb_fronthaul/`**：
  - phase1：在 RU 链路容量约束下，跨 PRB 联合选择 RU。
  - phase2：逐 PRB 在 BFP/块缩放、5/7/9 bit 中自适应选择。
  - 工具：`scheduler.py` 提供 MILP 和贪心接口，`verify_transport.py` 用 PDSCH 传输块复核，`payload_tradeoff.py` 在 SE 基准下最小化净荷。
- **phase2 结论**：
  - 在联合选择下，逐 PRB 自适应码法在两种 SE 口径下都有提升：twc_se +1.2 到 +2.3，32 个布局全部胜出。
  - SE 口径必须先统一：按逐 PRB 线性 sum SE 联合优化后，按 [10] 口径计算的 SE 反而下降。joint_fixed − greedy_fixed 的 sum_se 为 +6.1 到 +7.7，twc_se 为 −0.22 到 −0.87。

### 早期动态切分研究

见 `studies/dynamic_split/`（README、experiments.md、propositions.md、theory_notes.md）：

- `cfsim.py`：EuCNC 复现，64 根天线、8 × 8 六角格、ITU-R M.2135 UMi 信道。
- `faithful.py`：[10]/EuCNC 口径开关，包括每 UE 对数正态噪声、ZF 按 [10] 式 (18) 归一化；已对上 EuCNC 图 5。
- `fhload.py`：前传负载。
- `distortion.py`：真实编解码器的失真。
- 逐 RU 位宽的注水分配（命题 3），以及三步闭式方法（`closed_form.py`）。

### 规范

见 `3GPP and ORAN report/`，包括 O-RAN CUS v22、TS 38.214 V19.3、TR 38.816、TR 38.901 等。

## 4. 需要先确定的建模问题

1. **SE 口径**：两种定义不同。[10] 式 (6)–(8) 先按 UE 把各 PRB 的信号、干扰和噪声相加，再取 log；EuCNC 式 (5) 和扩展稿是对各 PRB 的 log2(1+SINR) 取平均。两步必须用同一口径，GNN 的训练目标也要与之一致。
2. **功率模型**：建议用逐天线 P_max。MRT 在 K > 1 时也会让信道强的天线超过 P_max（单根天线功率为 |S|·P_max·|ĥ_k|²/‖ĥ_S‖²），需要一起改。论文模型改不改由我决定。
3. **达标方式**：每个 PRB 各自达标，还是 PRB 平均达标。后者可以用一个拉格朗日乘子拆成逐 PRB 的子问题。
4. **粒度与规范**：以下几点以 O-RAN CUS v22 和 TS 38.214 原文为准，具体字段和开销先核对。
   - 预编码在一个 PRG 内保持不变（TS 38.214 §5.1.2.3）。
   - O-RAN 的压缩参数按 section 配置，section 可细到单个 PRB。
   - PRB 内的 RE 子集用 reMask 选择。
5. **失真模型**：扩展稿用加性失真 ρ_c，但各方法、各位宽的 ρ_c 还没有实测，稿中是 TODO。需要用真实编解码器实测，并检验加性模型在逐 PRB 选择时是否仍然成立。
6. **GNN 设计**：
   - 图的构造：RU/天线–UE 二部图，以及边特征。
   - 输出：激活、MRT 的 UE 分配、压缩配置。
   - 训练方式：用穷举或 MILP 标签做监督学习、用可微 SE 做无监督学习，或用强化学习。
   - 约束如何保证：例如可行化后处理。
7. **基线与公平性**：
   - 基线：穷举（小规模）、[10] 启发式、贪心、候选集 MILP（`scheduler.py`）、全开、固定 BFP9、每状态一组压缩配置。
   - 所有方案必须使用同一信道样本、同一候选集合、同一功率约束、同一 SE 口径和同一前传计费口径。

## 5. 里程碑

每个里程碑事先写定通过/不通过的判据，实验后不改判据。里程碑可以按结果调整或合并，每次调整都记入 decisions.md。

- **M0 计划（本轮）**：
  - 你：读第 3 节的材料，调研 GNN 用于 cell-free AP/天线选择和前传压缩的已有工作，说明我们的新意。然后写出 plan.md（数学模型、假设、实验设计、判据、风险）、decisions.md 和 status.md。
  - Claude：独立审查计划，并核对两三个关键事实，例如 O-RAN 压缩参数能细到什么粒度、哪些现有代码可以直接复用。本轮 Claude 只做审查和环境检查，不写实验代码。
- **M1**：在 [10] 原设定下生成数据（小规模用穷举标签），实现 GNN v0，与穷举和启发式比较，并测试泛化。
- **M2**：推广到多天线 O-RU 的逐天线激活和内层问题。
- **M3**：固定激活，实现逐 PRB（及 RE 组）的动态压缩，与每状态一组配置和固定 BFP9 比较，开销计入负载。
- **M4**：根据 M2、M3 的结果决定分步还是联合，并做相应的实验。

## 6. 需要先问我的决定

- **会改变论文模型的决定**：SE 口径、功率模型、问题形式（例如改变内层目标）、两步是否联合。
- **偏离锚点论文**：偏离锚点论文的场景或决策变量的方向调整。
- **资源**：安装新的软件包；需要数小时以上 GPU 时间的训练。

其余决定按你的推荐默认继续，并记入 decisions.md。

## 7. 工作目录与环境

- **目录**：新工作放在 `studies/Dynamic to minimize the fronthaul load/gnn_compression/`，目录结构见 COLLABORATION.md 第 6 节。
- **已有工作不要改**：不要修改 E1–E8、cross_prb_zf、joint_prb_fronthaul 的已有代码和结果。复用时直接导入，或复制到新目录并注明来源。
- **环境**：
  - Python：项目根目录的 `.venv/bin/python`，包含 numpy、scipy、torch 2.14（CUDA 可用）、sionna 2.2。
  - GPU：两块 Tesla T4，各 15 GB。
  - 没有 torch_geometric 和 DGL，GNN 先用纯 PyTorch 实现消息传递。
- **语言**：与我沟通和写报告都用中文。

本轮先完成 M0，然后向我汇报三件事：计划摘要；Claude 的审查意见以及你们的分歧；需要我确认的决定。我答复之后，再按里程碑自主推进。每完成一个里程碑，更新 status.md，并给我一份简短进展。

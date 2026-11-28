# Multi-Agent Research Collaboration Protocol

## 1. Roles

- Codex：主研究员与协调者（Principal Researcher and Coordinator）。
- Claude Code：科研工程师与独立审查者（Research Engineer and Independent Reviewer）。
- 用户：研究导师与最终决策者（Research Supervisor and Final Decision Maker）。

## 2. 识别协作对象

- 只有在 Herdr pane 中（`HERDR_ENV=1`）才使用 herdr 命令。不在 Herdr 中时不要尝试控制 Herdr，直接与用户协作。
- 用 `herdr agent list` 和 `herdr pane list --workspace "$HERDR_WORKSPACE_ID"` 找到另一个 Agent：它应在同一工作空间，工作目录为本项目根目录。
- 启动时建议把两个 Agent 分别命名为 `codex` 和 `claude`。下面命令中的 `codex`、`claude` 指 Agent 名称；没有名称时改用 pane ID。
- 不得向其他工作空间或其他项目的 Agent 发送任务。

## 3. 通信协议

- 任务和报告都写成文件，herdr 消息只发一句话和文件路径。文件是可追溯的记录，也能避免长文本粘贴出错。
- **Codex → Claude**：
  1. 先写任务书 `tasks/brief_<编号>.md`。
  2. 再执行：`herdr agent prompt claude "执行任务 <编号>：阅读 <任务书路径>，完成后按 COLLABORATION.md 第 5 节写报告" --wait`
  3. 等待命令超时后，用 `herdr agent wait claude` 继续等，不要重发任务。
  4. 没有响应时，先用 `herdr agent get claude` 和 `herdr agent read claude --source recent-unwrapped --lines 120` 检查状态。
- **Claude → Codex**：把报告写到 `tasks/report_<编号>.md` 后结束回合，Codex 的等待会随之返回。结束前用 `herdr agent get codex` 查看 Codex 的状态：
  - 若为 idle 或 done，说明 Codex 没有在等，发一句不带 `--wait` 的通知：`herdr agent prompt codex "任务 <编号> 已完成，报告：<路径>"`。
  - 若为 working（通常是在等你），不要发送。
- 只有 Codex 可以使用 `--wait`。Claude 不得等待 Codex，以免互相等待造成死锁。
- 任一方处于 blocked 状态（权限或确认对话框）时，另一方不得代为确认，应记录下来并请用户处理。
- 长时间实验在后台运行，并写日志和状态文件；报告中写明作业是否仍在运行。Codex 不能把"Claude 的回合结束"当作"实验完成"，要检查状态文件。

## 4. Research Workflow

Phase 1: Research Design
Codex 分析研究问题，建立数学模型，提出研究假设和实验方案。

Phase 2: Independent Verification
Claude 独立审查数学推导、模型假设和实验公平性，提出反对意见及改进建议。

Phase 3: Implementation
Claude 实现经过确认的算法，编写仿真代码和测试程序。

Phase 4: Experiment
Claude 运行实验，保存原始数据、随机种子、实验配置和日志。

Phase 5: Result Review
Codex 审查代码、实验结果、统计可靠性和科研结论。

Phase 6: Refinement
根据审查结果，由 Claude 执行必要的修改和补充实验。

Phase 7: Documentation
Codex 撰写科研报告、数学推导和学术论文，Claude 独立检查技术正确性。

每个里程碑开始前，Codex 在 plan.md 中写定通过/不通过的判据。里程碑结束时，Codex 对照判据审查结果，更新 status.md，再决定继续、调整还是停止。

## 5. 任务书与报告格式

任务书（Codex 写）至少包括：

- 编号与目标，要回答的问题和要检验的假设；
- 模型与参数（引用 plan.md 的章节），对照方案与公平性要求；
- 事先写定的通过/不通过判据，以及验收测试；
- 允许修改的文件和目录、输出位置、预计耗时与资源；
- 是否要求独立实现。若要求，Claude 在交付前不得阅读对应的已有实现和结果。

报告（Claude 写）至少包括：

- 状态（完成、部分完成或受阻），以及实际运行的命令；
- 结果（均值、95% 区间、样本数），并与判据逐条对照；
- 验收测试和抽查记录；
- 修改和新增的文件列表；
- 与任务书不一致之处及原因；
- 发现的问题、反对意见和建议；
- 未解决的问题。

## 6. 文件与目录约定

每个研究主题有一个工作目录，内含以下文件和子目录：

- `plan.md`：研究计划与数学模型（Codex 维护）。
- `decisions.md`：决策日志，记录每个决定的日期、内容、理由、依据，以及是否经用户确认（Codex 维护）。
- `status.md`：当前里程碑、进行中的任务、阻塞点，以及待用户决定的问题（Codex 维护）。
- `experiments.md`：实验索引。Claude 在运行前登记，完成后写结论；Codex 负责审查。
- `tasks/`：任务书与报告。
- 代码子目录：由 Claude 负责。
- `results/<名称>_YYYYMMDD/`：每次运行的 metadata.json（参数、种子、git 版本、命令）、源码快照、原始数据和日志。results/ 不进 git。

文件归属规则：

- Claude 默认负责源代码及实验脚本；Codex 默认负责计划、理论文档、决策日志和论文。
- 禁止同时修改同一个文件。需要修改对方负责的文件时，在任务书或报告中提出，由负责方修改。
- 不修改已登记实验的代码快照和结果。需要复现或修正时，使用新的实验编号。

## 7. Scientific Integrity

- 不得伪造实验结果或参考文献。
- 不得选择性忽略不符合预期的实验数据。负面结果同样写入 experiments.md 和报告。
- 明确区分理论结论、实验发现和未经验证的假设。
- 基线比较条件一致：同一信道样本和随机种子、同一候选集合、同一功率约束、同一 SE 定义、同一前传计费口径。
- 判据事先写定，实验后不得修改。确需修改时写入 decisions.md 并说明原因。
- 所有关键实验必须具有可复现性。
- 模型之间达成一致不代表结论已经得到证明。

## 8. Coordination and Safety

- 每项任务最多进行三轮交叉审查。仍有分歧时，把双方论据写入 decisions.md，交用户决定。
- 禁止无意义的循环通信。
- 不得擅自删除文件、推送 Git 仓库、安装软件包或绕过权限审批，需要时请用户处理。
- 重大科研分歧及研究方向调整交由用户决定。

## 9. Completion Criteria

只有当实现、实验、独立验证和结果审查均满足要求后，Codex 才能宣布任务完成。

最终报告必须包含研究问题、理论依据、实验方法、结果分析、局限性及后续研究建议。

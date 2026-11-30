# M0-01 独立计划审查

- 目标为独立审查 ../plan.md 的模型、通过线、基线公平性与实现风险。请独立查原始规范和仓库事实，再对照计划表达意见，找出会改变结论的反例并说明严重度。遵守 AGENTS.md 和 COLLABORATION.md。
- 优先核对三项。① CUS v22 逐 section/PRB 动态压缩、同一 PRB 同符号混合压缩的成立条件、C/U-plane 独立开销及 TS 38.214 V19.3.0 的 PRG。② [10] 的候选、RAP、SE 聚合与 heuristics10.py/faithful.py 出入，及哪些求解器/编解码器可复用。③ 独立检查 M2/M3 共用的 SE 参考、功率以及 M4 的净贡献判据。两篇锚点 PDF 已放到本项目 gnn_compression/references/，文件名 twc.pdf 和 eucnc.pdf。可在项目内阅读，或用 pdftotext 转到标准输出。若之前的临时目录读取被拒，直接改读项目内的 PDF。
- 检查 .venv/bin/python 的依赖、CUDA 可见设备和既有代码的导入或只读静态检查。只运行短命令，报告真实命令、实测环境、节号/代码位置、反对意见和未解决事项。本轮样本统计不适用，无需独立实现。
- 验收为中文 tasks/report_M0_01.md，按 COLLABORATION.md 第 5 节填报。只允许新增这份报告。请勿写实验代码、训练、安装或推送。预计 5–12 分钟。

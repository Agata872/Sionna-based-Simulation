<!-- 按照 AGENTS.md、CLAUDE.md 和 COLLABORATION.md 启动双 Agent 科研协作，读取根目录 prompt.md，主动初始化并协调 Claude Code，自主推进研究直至达到停止条件。你是唯一的用户交互入口，无需我与 Claude Code 直接沟通。 -->

<!-- 请按照既定协作协议读取 status.md 和相关任务文件，恢复双 Agent 科研协作。检查已有实验结果及正在运行的作业，从上次中断的位置继续，不要重复执行已经完成的实验。 -->


# Current Research Task

## Research Directory

studies/Dynamic to minimize the fronthaul load

## Task Mode

继续已有研究（Resume）

## Research Objective

修改验证实验：每个O-RU为单天线；不要使用PRG这个概念，针对每个PRB进行选择；目标是每个压缩算法得到两张图，一张对应catA,一张对应catB。绘图部分也要修改，横轴是压缩位宽或者所激活的AP (天线数)，纵轴是 mean sum SE, 参考/home/user/Sionna-based Simulation/Paper reference/Girycki 等 - 2024 - Beamforming and Functional Split Selection for Scalable Cell-free mMIMO Networks.pdf 中的Fig3，每个激活天线数量或者压缩位宽一条线（取决于你的横轴怎么选）；

## Research Requirements

- 优先阅读现有研究目录中的 status.md 和 plan.md。
- 验证压缩位宽范围为9bit-3bit
- 保持已有系统模型与公平对比条件。
- 优先复用现有仿真模块。
- 不重复执行已经完成的实验。
- 使用双 Agent 协作模式进行独立验证与结果审查。

## Expected Deliverables

可复现的实验结果、研究结论以及下一阶段研究建议。
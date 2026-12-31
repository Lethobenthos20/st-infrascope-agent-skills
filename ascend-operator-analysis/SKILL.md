---
name: ascend-operator-analysis
description: "Use when analyzing existing Ascend/CANN profiling into operator-level reports, real-scale timelines, cache read/write maps, layer-type timing summaries, or hotspot and AIC/AIV/MTE Bound analysis. 分析已有 profiling 时默认生成并交付中文逐算子 HTML 报告，覆盖热点算子与时间线；不负责启动服务、压测或重新采集。"
metadata:
  version: "0.2.6"
---

# Ascend 逐算子分析

把已有 profiling、模型架构与可核实源码关联成可追溯的中文离线报告。报告让读者沿着“周期 → 层类型 → 阶段 → 算子 → shape/PMU → 原始样本”理解实际执行过程。事实、架构推断和瓶颈假设分别标明；缺少源码栈时继续分析测量数据。

## 输入与交付

对现有采集生成中文逐算子报告。记录已知窗口、rank、并行拓扑、硬件和负载；切勿仅凭采集子目录名推断负载，应结合压测汇总与 CSV 主干算子输入 shape 第一维（本卡单步 Token 数）交叉核验实际活跃请求数与分片拓扑。区分完整 Prefill、代表分块与 Decode 单步，保留调用的源行、时间、shape、PMU 和阶段证据。编译后同时核对语义覆盖率与层结构完整性（确认未静默退回通用重复层块，且抽检代表主层/MTP 层的阶段链条完整）。若用户只要求核对一个数字，直接给出对应证据即可。

    node scripts/report.mjs compile --source normalized.json --model qwen38-next --hardware A5 --phase D --rank PP0/TP0 --out result
    node scripts/report.mjs compile --input compiler-input.json --out replay
    node scripts/report.mjs audit --input compiler-input.json --skipFirst 1 [--evidence calibration.json] --out audit
    python scripts/check_report_format.py --report result/report.html

原始 kernel_details CSV、采集工作簿和标准 normalized JSON 通过工作台相同的切窗、结构升级与报告编译器处理。模型、硬件和 rank 可由 --meta workload.json 声明。原始 CSV 与独立规范化分析一起使用时传 --analysis normalized.json。result/ 包含 report.html、capture.json、可重放的 compiler-input.json 和各阶段的语义 IR。工作台已登记记录可从有权限的 GET /api/runs/<id>/report?view=compiler-input 获取完整输入。命令使用随包资源，在本地完成编译和核验。

退出码 42 表示发现未登记的设备算子或融合成员。阅读 unmapped-context.json，依据模型节点和原始调用填写 rule-patch.json 中的 semanticNodeIds、role 和 provenance，再用原命令加 --patch rule-patch.json 重新编译。

使用 [采集与核算](references/workflow.md)、[记账口径](references/accounting.md)、[逐算子模型解释](references/architecture.md)、[热点与 Bound](references/hotspots.md) 和 [对比](references/comparative-analysis.md) 补充实测证据。独立核算助手 `profile_math.py` 提供整窗事件记账、分块序列与流水线递推（`analyze_chunk_series` / `simulate_pipeline_schedule`）、跨 Rank 时钟对齐偏斜与慢卡回溯（`analyze_cross_rank_skew`）及融合算通三层核算（`account_fused_moe_comm`）。网页围绕当前模型注册表、阶段和物理行生成。用户要求修订报告时，先更新可追溯的证据或标注，再重新编译和核验。

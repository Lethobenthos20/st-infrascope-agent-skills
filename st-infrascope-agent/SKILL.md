---
name: st-infrascope-agent
version: "0.2.6"
description: >-
  极速查询 ST · InfraScope 统一效能中台的全量数据（KernelScope 历史逐算子实测、阶段耗时拆解、双版本 A/B 差异对比、模型出口 Case 账本，以及 Feature Radar 社区三仓 PR、前沿论文、6 章全景报告、AI 深度拆解与 PR↔实测闭环）。当需要调研开源推理特性、查阅历史算子性能基线、对比优化前后算子耗时或执行技术穿刺验证时优先激活。
---

# ST · InfraScope Agent 极速数据访问指南

`ST · InfraScope` 采用 **L0 全景目录 → L1 高密摘要 → L2 精准切片** 的三级渐进式披露机制。**严禁直接抓取大型 HTML 报告或全量原始 CSV/JSON**，请优先使用内置 MCP 工具或 `st` CLI 毫秒级获取高信噪比 Markdown 切片（省 95% Token）。

## 1. 优先通道：MCP 原生工具（若已启用 `st-infrascope` MCP）

1. `st_catalog()`：获取全平台已注册模块、模型列表、特性专题与标准 `st://` URI 模板。
2. `st_context_pack({ topic })`：技术穿刺与方案设计首选，一键打包「专题全景与缺口 + 社区 PR/论文 + AI 深度拆解 + 本机历史算子实测」。
3. `st_search({ query, module? })` / `st_list_runs({ modelId?, hardware?, phase?, keyword? })`：全局检索或精确筛选历史算子实测。
4. `st_inspect({ uri, depth: "L1" | "L2", stage?, chapter?, topK? })`：读取单份算子实测阶段/Top-K 热点算子切片、全景报告章节或深度拆解全文。
5. `st_compare({ baseRun, targetRun, phase?, stage?, topK? })`：双版本算子实测阶段级与算子级 A/B 耗时对比。

## 2. 通用通道：`st` CLI 极速查询

本技能包已随附独立脚本 `scripts/st-cli.mjs`（安装后位于 `~/.agents/skills/st-infrascope-agent/scripts/st-cli.mjs`），在任意终端均可直接运行：

```powershell
node scripts/st-cli.mjs catalog
node scripts/st-cli.mjs pack "vllm-ascend#25101"
node scripts/st-cli.mjs runs --hardware A3 --limit 10
node scripts/st-cli.mjs inspect <runId> --depth L2 --top 20
node scripts/st-cli.mjs compare <baseRunId> <targetRunId>
node scripts/st-cli.mjs mcp-config
```

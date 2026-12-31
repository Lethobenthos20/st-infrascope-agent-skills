---
name: kernelscope-workbench
description: One-stop skill for local AI Agents to analyze any model's Ascend/GPU profiling (single-card, multi-rank/PP directory, or >200MB large CSV), generate interactive operator timeline & hotspot HTML reports, and publish directly to KernelScope with zero manual API token setup.
metadata:
  version: "0.2.6"
---

# KernelScope 本地 Agent 一键分析与上传工作台

用于将任意模型的 Profiling 数据分析结果与逐算子 HTML 报告发布到团队 KernelScope 平台（默认稳定版入口 `http://100.105.32.131:8088/`，支持 `KERNELSCOPE_URL` 或 `--url` 覆盖）。

## 0. 输入数据要求与分级能力（Agent 必读）

- **最推荐输入（直接传 `*_ascend_pt` 目录）**：用户直接给出单卡 `*_ascend_pt` 目录或包含多卡 `*_ascend_pt` 的上层目录 + 基础元信息（**模型、硬件如 `A3/A5/H200`、阶段 `P/D`、版本名**），用 `auto-publish --dir ...` 自动递归发现各 Rank 的 `kernel_details.csv` 与 `profiler_metadata.json`，完成拓扑识别（DP/PP/TP/EP/CP）、跨 Rank 周期对齐、全 PP 联合与慢卡等待回溯。
- **最小输入（单份 `kernel_details.csv` 即可完成单卡完整分析与上传）**：若用户只提供了单个 `kernel_details.csv`（`>200MB` 自动提取稳态窗口），直接运行 `auto-publish --file ...` 即可完成层/MTP 切分、语义映射、多流时间线、热点排行与 HTML 报告编译入库，**切勿因缺少其他辅助文件而拒绝分析**。
- **可选增强项**：
  - 采集时开启 Shape 记录与硬件计数器（`PipeUtilization`，即 CSV 中的 `aic/aiv/mte` 流水线利用率列）→ 自动解锁 Roofline、MFU/MBU 与微架构瓶颈初判（缺列时耗时与时间线仍完整可用）。
  - 压测汇总 / 启动脚本（如 AISBench summary）→ 交叉核验真实负载（序列长度、并发、MTP）与端到端吞吐对账（出口 Case 账本）。
  - 动态稀疏算子防伪口径：如 Prefill 组并集稀疏注意力缺实际 `union_count` 时，MBU 按规范标为 `N/A`，不得凭空估算。

## 1. 认证与技能版本自动同步检查（必做第一步）

每次执行分析或上传前先运行 `whoami`，同时检查登录态与本地技能包是否为平台最新版本：
```bash
node scripts/workbench.mjs whoami
```
1. **自动感知与无感自更新（`skillUpdate`）**：
   - 若返回 JSON 中 `skillUpdate.outdated === true`（无论版本号升级还是内容哈希 `bundleHash` 变更），**立即先执行一次原地自更新**并重新读取更新后的 `SKILL.md` 再继续分析：
     ```bash
     node scripts/workbench.mjs self-update
     ```
   - 无需重新配置账号或密码（`~/.kernelscope/auth.json` 会完整保留）。也可在调用命令时附加 `--auto-update`。
2. **首次免密登录绑定（首次一次授权，后续永久免登）**：
   若 `session.role === "viewer"` 或未登录，支持三种零配置方式：
   - **网页端免输密码绑定口令（最推荐，适合无浏览器的远端 SSH Linux 容器）**：引导用户在已登录的 KernelScope 网页「新建分析 -> 本地 Agent 一键分析与上传」点击「生成终端免密绑定口令」，执行复制的 `node scripts/workbench.mjs login --code <口令>`。
   - **本机浏览器一键确认**：直接运行 `node scripts/workbench.mjs login`，在自动弹出的网页点击确认。
   - **工号密码登录**：`node scripts/workbench.mjs login --account <工号> --password <密码>`。

## 2. 双模式分析与发布流程（按需求自动选择）

### 模式 A：一键全自动分析、生成交互式逐算子 HTML 报告并上传（`auto-publish`，默认快捷路径）
当用户希望快速将本地或远端服务器上的单卡 CSV 或多 Rank 目录（如 `PP4/TP2/PCP2/EP`）分析并上传报告到平台时，直接运行：
```bash
# 多卡目录一键分析 + 跨卡对齐稳态周期 + 生成逐算子时间线 HTML 报告 + 4 路并发上传自动成组
node scripts/workbench.mjs auto-publish \
  --dir /path/to/profiling_dir \
  --model "<模型ID或新模型名称>" \
  --version "<版本名称>" \
  [--phase P|D] [--hardware A3] [--workload "..."] [--dedupe-pp]

# 单文件一键分析生成报告并上传（>200MB 超大 CSV 会自动提取稳态代表窗口）
node scripts/workbench.mjs auto-publish \
  --file /path/to/kernel_details.csv \
  --model "<模型ID或新模型名称>" \
  --version "<版本名称>" \
  --phase D --hardware A3 --rank 0
```
- `auto-publish` 会自动解析 `profiler_metadata.json` 并行组拓扑、跨 Rank 对齐公共稳态微批次、根据锁定窗口为每个 Rank 生成多流时间线、计算层核时和热点算子在内的自包含 `report.html` 并挂接至平台，同时返回**在线评估链接**与**逐算子报告直达链接**。

### 从确定的采集和证据发布

保存负载、模型、硬件、阶段以及 rank 到 workload.json。不要仅凭 `ascend_pt` 目录名或压测名义并发推断负载（采集脚本常复用输出目录前缀）：应结合压测汇总/启动参数与 CSV 主干线性层输入 shape 第一维（本卡单步 Token 数，Decode 下满足 `本卡单步 Token ≈ (runningRequests / dp) × (1 + mtp)`）交叉核验 `inputTokens`、`runningRequests`、`parallel` 与 `mtp`。使用原始 CSV、工作簿或规范化事件 JSON。已有规范化分析可同时通过 --analysis 提交，CSV 记录编号、名称、时间和设备类型须与原文件匹配。设备窗口、每条调用的物理 ID 和执行域从采集结构读取。

    node scripts/workbench.mjs map-capture --meta workload.json --source kernel_details.csv
    node scripts/workbench.mjs publish-capture --meta workload.json --source kernel_details.csv --analysis normalized.json
    node scripts/workbench.mjs attach-report --run RUN_ID --meta workload.json --source kernel_details.csv

工具从有权访问的 run 获取编译输入，在客户端编译 HTML，再提交 HTML 与 capture.json 给服务端复算。`map-capture`、`publish-capture` 与 `auto-publish` 除检查语义覆盖率（`mappedTimePct`）外，还会输出结构切层预检摘要 `structure`（`detectionMode`、`mainLayerCount`、`mtpLayerCount`、`mainLayersByFamily`、`dominantRankTokens`、`warnings`）：
- 若出现 `[WARN_STRUCTURE_FALLBACK]`（退回通用重复块切分，常见于新融合边界算子未被切层锚点识别或周期窗口残缺）、`[WARN_MTP_COUNT]` 或 `[WARN_WORKLOAD_TOKENS]`，不要仅满足于 `mappedTimePct = 100%`，应先核对窗口完整性、边界算子与负载参数（批处理流水线可附加 `--strict-structure` 阻断降级数据入库）。
- 发布完成后抽检 1 个代表主层与（若有）1 个 MTP 层的阶段链条与伴随流算子归属，确认层结构与并行拓扑（均匀/非均匀 PP、TP/DP/EP/CP、MTP）自洽后再交付链接。
--annotations 与 --diagnosis 可在正式编译前分别保存行标注与结构化诊断。若提供已有报告，使用 --report report.html --manifest capture.json 校验原始字节。多 rank 可通过 group-runs --runs id1:rank1,id2:rank2 关联。

### 离线编译和验签

安装包随附 Node 22 编译器及版本化注册表。一次编译写出 report.html、capture.json、compiler-input.json 和各阶段的 semantic-ir-P.json 或 semantic-ir-D.json。

    node scripts/report.mjs compile --source normalized.json --meta workload.json --out result
    node scripts/report.mjs compile --input compiler-input.json --out replay
    node scripts/report.mjs check --input result/compiler-input.json --out result

已有工作台记录可通过已登录会话读取 GET /api/runs/<id>/report?view=compiler-input。重放同一输入使用其原 run ID、版本、阶段快照、证据及标注，得到与工作台相同的 HTML 字节。离线新输入可通过 --run 指定 ID，默认使用源文件 SHA-256。缺少注册条目的模型可提供 --ontology 和 --rules。

遇到未登记算子，CLI 以 42 退出。阅读输出的 unmapped-context.json，优先通过模型方言级动态增量规则推送（一次补充，全站同模型算子明细、报告、仿真/竞品对标与出口台账即时共享生效）：

    node scripts/workbench.mjs patch-rules --model <模型> --hardware <硬件> --rule-delta rule-delta.json
    # 或在 auto-publish / publish-capture 时直接附带 --rule-delta rule-delta.json

也可按实际算子和已有节点的职责修订完整 rule-patch.json 中对应的 semanticNodeIds、role 和 provenance，再运行同一编译命令并加 --patch rule-patch.json。补丁的规则仅匹配该采集确实出现的精确设备算子或融合成员，保留所有既有规则。补丁生效后的规则与 SHA 会写回 compiler-input.json。map-capture 与自动发布会自动拉取服务端当前有效规则包，并可用 --semantic-out 跟踪每份源文件的诊断、编译输入和规则。需要登记新模型节点时应先更新对应本体并重新生成输入。

### 计时与模型架构

无采集的计时轮使用 publish-timing --meta workload.json --run <测量编号> --aisbench-summary <汇总 JSON>。源元数据可从 source_info.json、已执行脚本及实测 AISBench 汇总提取。折算吞吐、质量结论、完整 Prefill 与单分块各自保留证据来源。独立的模型架构资料通过 publish-architecture --model <模型> --report <架构文件> 归档。

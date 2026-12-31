---
name: model-architecture-analysis
description: Use when producing or revising model architecture reports from papers, configs and source code, including full layer diagrams, tensor dimensions, cache lifecycles, parameter and memory accounting, and Ascend adaptation. 适用于模型结构分析与架构 HTML 报告；已有 profiling 的实测逐算子耗时分析交给 ascend-operator-analysis。
metadata:
  version: "0.2.6"
---

# 模型结构分析

将 config、权重头、论文和源码转成可核查的中文架构报告。默认范围是**整个模型：输入入口、全部重复栈与执行变体、特殊层、独立模块、最终输出**；每类展开完整层计算图、逐算子张量表、状态生命周期、参数公式与部署预算。相同执行结构可以复用分析，但必须映射所有层位置。只有用户明确限定局部时才缩小范围；单层格式样稿是中间产物，不能作为整模型任务的最终交付。

## 旗舰质量底线（严禁产出简单版 · 严格格式对齐）

**任何模型的最终交付必须达到站内旗舰版（如 `Qwen3.8-Next` 旗舰报告）同等深度与视觉规范，严禁产出简略版、草稿版或“仅几张粗框图+概述表”的缩水报告：**

1. **严格对齐 11 章旗舰骨架与唯一渲染器**：
   - 必须通过 `scripts/render_qwen_style.py` + `assets/report-template.html` 渲染，0 处内联 `style=` / 自定义 CSS / `<script>`，表格阶段色带严格限定在 `STAGE_COLORS` 冻结色板内。
   - 必须完整交付 11 章目录骨架：`0 · 模型定位与阅读结论`、`1 · 架构概览与模型边界`、`2 · 单层流程与逐算子明细`、`3 · KV Cache、参数量与单卡显存`、`4 · Ascend 现有实现与优化重点`、`4.5 · 同系列结构演进对照`、`5 · 官方部署配置与昇腾对标`、`附录 A · 核心机制数学公式与精确维度代入`、`附录 B · 能力边界与多模态/长上下文预算`、`附录 C · 与参考旗舰模型的结构对照`、`附录 D · 来源、版本与复核方法`。
   - **第 1 章必须包含 Qwen 同款 `1.2 整体数据流与 N 层布局` 交互卡片**：使用 `qwen-report.css` 内置的 `.flow`（横向 5 步彩色数据流条）+ `.layers`（12 列响应式彩色层网格，绿色=线性/常规层，蓝色 `.qsa`=全/稀疏注意力层，橙框 `.ple`=特殊启动/附加层，每格 `.layer-link` 点击直达对应双列层流程图）。
2. **细粒度正交 SVG 图示底线与规整画布规范（默认 ≥ 5 张独立 SVG）**：
   - 至少包含：① 整网宏观拓扑图；② 每类核心重复层（如线性注意力层、稀疏/全注意力层）的**双列逐算子计算图**（左列注意力/状态流、右列 MoE/FFN 流，禁止把整个层压缩成 2–3 个粗框）；③ 特殊模块子图（视觉/音频塔、首层 Dense、MTP 等）；④ **跨调用持久化状态与 Cache 生命周期全景图**（明确区分常数状态、线性增长 KV/Indexer Cache 与单次 Forward 瞬态 Workspace）。
   - **宽松规整布局约束（防紧凑拥挤）**：双列层流程图画布宽度必须 `>= 2200px`（单图/宏观图 `>= 1800px`），左右两列必须配对称虚线分组框（`Diagram.groups`），同行并列节点保持等高对齐，竖向行间距 `>= 65px`、横向列间距 `>= 50px`、单框宽度充裕避免 4 行以上局促折行。
   - **Cache 读写 Badge 严格对齐 Qwen 语法**：同时读且写持久化状态的节点**严禁**合并成一条 `READ/WRITE`，必须按 Qwen 规范叠加双条 Badge：`[("read", "读 CACHE · ..."), ("write", "写 CACHE · ...")]`（上绿下紫）；仅写用 `写 CACHE · ...`，仅读用 `读 CACHE · ...`，单 Forward 瞬态缓冲用 `("scratch", "写工作缓冲 · ...")` / `("scratch", "读工作缓冲 · ...")`，只读大权重用 `("weight", "只读权重 · ...（非历史 Cache）")`。
   - 所有 SVG 必须 100% 通过 `Diagram.validate()` 与 `Diagram.wire_audit()`（每条边必须带 `tensor=` 标签、0 节点重叠、0 对角线穿框、0 穿分组标题、0 文字截断/溢出，含 Badge 的图第一行节点 `y >= 215` 避让顶部图例条）。
3. **数据密度与核算底线**：
   - 每类层必须配套**固定 5 列逐算子明细表**（`ID | 算子/子阶段 | 输入 (Shape·Dtype) | 输出 (Shape·Dtype) | 计算语义/状态读写/昇腾算子`），表内 ID 与图中节点 ID 严格一一对应。
   - 必须包含：官方 `config.json` 全量超参表、完整层号分布表、量化 `ignore` 白名单、4K→最大上下文的 Cache 缩放表、分项参数对账表（公式推导 vs 官方口径）、以及**量化 × 并行拓扑 × 单 Die 显存部署可行性矩阵**。
   - 严禁编造未实测榜单分数或未经源码/config 核实的参数；如报告内同时对接 KernelScope，需同步与对应模型的 `registry/ontologies/<model>.ontology.json` 语义节点对齐。

## 执行路径

1. **固定格式，再确定覆盖与深度。** 先读 [Qwen 固定格式](references/qwen-style.md)、[报告产物契约](references/report-contract.md)、[架构发现](references/architecture-discovery.md) 和 [阅读质量](references/reader-quality.md)。页面格式、流程图视觉语法固定采用 Qwen 参考报告，直接使用附带 CSS、模板与渲染器，不另行设计主题。列出输入资料、版本、模块、全部层位置和变体；同时确定模型机制、数值推导与工程判断的阅读主线。模型数值与计算语义从当前证据重新推导。已有报告先备份。
2. **收集互相约束的证据。** 按 [来源与工作流](references/sources-and-workflow.md) 固定 config、checkpoint header/index、matching modeling/loader 源码和官方资料。只有 config/权重时主动定位匹配实现；安全读取头部而不执行 remote code。遇到冲突形成“配置预期→权重实际→loader 解释”记录，查清后才用于结论。
3. **先建立语义图，再绘图。** 按 [张量与单层分析](references/tensors-and-layers.md) 追踪每种完整层；按 [语义图契约](references/graph-contract.md) 保存 typed inputs/outputs 与连线。残差、Q/K/V、gate、共享专家和 state 都有明确生产者/消费者。复合节点引用展开子图。图与算子表从同一账本生成。
4. **完成状态和数值闭环。** 按 [cache 与内存](references/cache-and-memory.md) 分离可见历史、物理分配、持久状态与 workspace；列 prefill/decode/边界行为。按 [参数与部署核算](references/parameter-and-deployment.md) 从矩阵公式、header 与 loader 三方对账，再建立量化×并行×上下文情景。
5. **解释设计与实现。** 每个关键模块回答“解决什么问题、怎样计算、shape 如何变化、保存什么状态、成本由什么决定、哪些已实现”。把公式、当前维度的代入与工程含义放在对应图旁；从容量情景导出可排除方案与待验证候选。首页呈现模型结论，覆盖数量与工具验收放附录。涉及后端时读 [适配与比较](references/ascend-and-comparison.md)。官方方案、目标实现和实测结果各用自己的证据；无后端输入则交付架构级适配要点与待核验项。
6. **按固定样式生成并验收报告。** 按 [报告与图示规范](references/diagrams-and-report.md)，通过 [Qwen 渲染器](scripts/render_qwen_style.py) 与 [HTML 骨架](assets/report-template.html) 生成可离线 HTML 和同源独立 SVG，保留计算与证据记录。默认完整图→分阶段紧凑五列表→解释/公式，编号行内链接、共同来源表后汇总。先复核封面、完整层双列图、表内间距和窄屏实际效果，再扩展全部章节；对照实际DOM排布与同视口截图，不能仅凭CSS指纹声称格式对齐。执行 [质量闸门](references/report-contract.md#验收闸门)，关键缺口不能以篇幅、图数量或算术测试通过代替。未完成项明确标为 partial / not_run。

## 深度选择

完整报告先建立 [整模型覆盖计划](references/full-model-coverage.md)，再逐项完成。样式确认后沿用模板继续剩余变体和模块，不为每种层重新等待确认。交付前必须将计划、语义账本与最终 HTML 对账；“账本里有”不等于“报告已经交付”。

连线执行 [独立端口、显式分支与旁路规则](references/qwen-style.md#连线约束与生成接口)。先过语义账本，再过 `Diagram.wire_audit()`；实际渲染逐条追踪门控、原值残差与元数据支路，不能只检查穿框和文字溢出。

- **证据齐全：** 默认完整报告，逐一覆盖所有实现变体和特殊层，不等用户再次要求“展开”。主模型、视觉/音频、projector、MTP 等按存在性展开；无相应模块则说明依据。
- **只有 config/部分权重：** 继续做能核实的配置、矩阵及容量分析；主动补源码。未取得执行语义时，明确“结构候选/证据受限”，不画成已验证的完整执行图。未知项列缺什么、影响什么、下一步如何验证。
- **任意架构：** 先分类 decoder、encoder、encoder-decoder、多模态、SSM/混合或其他计算骨架，再套相应分析问题。完整层不等于每个模型必须有 decoder、MoE、KV 或 RoPE。

## 核算工具

在技能目录下可运行：

```text
python -X utf8 scripts/test_architecture_math.py
python -X utf8 scripts/architecture_math.py --input assets/example-ledger.json --output <工作目录>/architecture-audit.json
python -X utf8 scripts/checkpoint_inventory.py --checkpoint <本地权重目录> --index <index.json> --output <工作目录>/checkpoint-inventory.json
python -X utf8 scripts/validate_report.py --input <工作目录>/graph-ledger.json --output <工作目录>/graph-validation.json
python -X utf8 scripts/validate_coverage.py --plan <工作目录>/coverage-plan.json --ledger <工作目录>/graph-ledger.json --report <工作目录>/<model>-analysis-report.html --output <工作目录>/coverage-validation.json
python -X utf8 -m unittest discover -s scripts -p "test_*.py"
```

脚本只依赖 Python 标准库。header 工具只数物理存储；math 工具只核算 [显式张量账本](references/ledger-contract.md)；graph 工具检查端口、连接、DAG、变体与给定 shape 断言。它们不自动证明源码真实、逻辑算子无遗漏、数值精度或视觉质量。输出有 scope；未知用 `null`；已有输出默认拒绝覆盖。合成例不提供待分析模型的默认数值。

## 依赖与维护

版本变更见 [更新记录](references/changelog.md)。

本技能可以独立执行。`model_analysis` / `ascend-model-analysis` 是可选参考；MindIE 和 profiling 工具是可选验证手段，缺少它们不阻塞架构分析。参考仓库版本、许可观察与协作边界见 [依赖说明](references/dependencies.md)。复用流程，不继承参考报告的模型维度、设备容量或性能结论。

新增经验与核验方式见 [维护规范](references/maintenance.md)。

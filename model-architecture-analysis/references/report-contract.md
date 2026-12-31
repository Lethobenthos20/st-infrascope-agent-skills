# 完整架构报告的产物契约

目标是读者能沿“原始资料→模块→算子→张量→状态→参数→部署影响”复核结论。页面格式和图示样式固定采用 [Qwen 呈现契约](qwen-style.md)；内容质量单独按证据链验收，不用 HTML 字数或 SVG 数量代替。

## 必交内容与完成条件

| 内容 | 具体产物 | 完成条件 |
|---|---|---|
| 定位与口径 | 一页结论、分析对象/版本/范围、官方指标与本次核算对照 | 主干、附属塔、MTP、量化辅助项、embedding/head 的纳入范围清楚；冲突有解释或显式保留 |
| 配置与拓扑 | 字段/值/含义/来源表，层位置条带，整体数据流 | 每个主层恰好出现一次；初始化层、周期层、末层和特殊注入位置均覆盖 |
| 设计解释 | 每项关键设计的动机、机制、成本与限制 | 能解释“为什么这样设计”并区分官方解释和自己的推导 |
| 完整层图 | 各执行变体从输入到输出的 SVG，必要时分图续接 | 从 norm/read 到 attention/状态更新、输出投影、残差/write、FFN、最终 residual/write；所有旁路可追踪 |
| 算子表 | 固定五列：ID / 算子或阶段 / 输入(shape、dtype、布局) / 输出(shape、dtype、布局) / 公式、状态与来源实现 | 与图使用相同 ID 和张量；不是复述图的大框标题；融合 kernel 不吞掉可解释语义 |
| 特殊模块 | 存在的 MoE、视觉/音频、projector、位置/词表扩展、MTP 等子图 | 每个模块有输入来源、与主干交点、输出用途；确定不存在的模块用 N/A+依据 |
| 状态生命周期 | 对象表和 prefill→decode/跨块时序 | 逻辑可见量、实际分配、读写节点、dtype、更新/回收条件分别明确 |
| 参数与内存 | 分组件公式、checkpoint 对账、量化×并行情景、context×batch 趋势 | 每个数字可重算；复制/分片/CPU 的范围清楚；未知 workspace 不偷偷当 0 |
| 后端适配 | 已有实现/缺口/待验证，路径+符号+commit，验证条件 | 有调用链证据才称“已适配”；性能收益是实测或明确假设 |
| 来源与验收 | 可点击来源、输入与计算记录、未知项、逐项验证结果 | 不把结构解析通过写成运行正确、视觉通过或可部署 |

默认顺序：0 定位；1 总体拓扑；2 完整层与模块；3 状态、参数与内存；4 实现与部署；附录来源和复核。存在匹配官方资料时补充训练/消融/评测协议、同系列代际变化与官方部署方案；缺资料时说明缺口，不编表凑章节。跨家族比较单列，不能当同系列前代。

## 解释深度的可检查标准

**每种 attention/混合算子：** 展开每条 Q/K/V/gate/index 分支、norm/position、state/cache 更新、核心数学运算、head 重排和 out projection；写出实际宽度与公式。低秩投影、压缩块、latent 变换等不是一个“注意力”框。

**每种 FFN：** dense 至少 gate/up、activation×multiply、down、residual；无 gate 的模型按实际算子。MoE 再加 router、score/top-k、权重归一化、dispatch、专家计算、combine、共享支路及通信证据。专家内部形状与激活/驻留数量分别说明。

**每个残差外壳：** 明确原始 skip 来自哪个节点、什么时候被保存、谁消费；GR/AttnRes 等多分支状态逐对象追踪 read/mix/write，不用一句“残差连接”代替。

**每个数值结论：** 来源值、公式、代入值、单位、适用条件、对工程的含义同时出现。推导出的总参数与官方值不一致时提供分项桥接，不能只写“约等于”。

## 验收闸门

在 `verification.json` 中分别记录以下 gate 的 `status: pass|fail|partial|not_run|not_applicable`、`scope`、`evidence`、`unresolved`。证据必须指向实际文件/输出，不能只有自评句子。

1. **identity_sources：** 版本一致，config/权重/loader 的冲突已列明。每个主结论可定位到来源行、字段或张量。
2. **coverage：** 按 [整模型覆盖](full-model-coverage.md) 建计划并执行 `validate_coverage.py`，核对计划、语义账本和最终 HTML。各独立栈层号完整、各变体有完整图与同源表，composite/scan 子图全部展开；入口、桥接和最终输出单独核对。只有账本、图名或一张代表层样稿不算完成。
3. **semantic_graph：** 执行 `validate_report.py`。同时人工从 matching source 逐段回溯：所有重要分支、residual、gate、state 更新都在图上。脚本不能发现你根本没录入的算子，人工核对不可省略。
4. **tensor_crosscheck：** 各投影/专家/embedding/附属塔至少覆盖代表性权重及所有不同 shape；打包、切片和 padding 均有 loader 解释；错误断言 fail。
5. **parameter_reconciliation：** 物理字节、逻辑参数、激活参数分别对账；唯一存储与别名去重；unexplained 差额不被四舍五入掩盖。
6. **memory_placement：** 每情景给 rank 放置映射、算式、dtype/scale 与状态份数。除不尽或复制规则未知则 partial，不能直接总量除 TP/EP。
7. **visual：** 实际渲染 HTML 与全部 SVG，记录渲染器、viewport/尺寸、截图路径和发现的问题；检查主路径、旁路、箭头、文字、裁切、窄屏及打印。无工具则 not_run，XML 解析不属于视觉验收。
8. **artifact_consistency：** HTML、独立 SVG、算子表、公式和源账本一致；离线可读，来源与下载链接存在，报告无残留模板占位符。
9. **reader_quality：** 按 [阅读质量](reader-quality.md) 实际检查结论、完整主线、公式与图的对应、数值复算和预算决策；记录具体定位与问题。节点覆盖、相同CSS和几何检查不能替代这项人工验收；无评阅则 not_run，不用词数/小节数量自动判 pass。

只有适用 gate 全部 pass 才可称“完整验收”。有 fail 时先修复；实在缺证据仍交付已完成部分并标“证据受限/未完整验收”。用户应从首页直接看见会改变架构或容量结论的缺口。

## 应交付的可复核文件

- `<model>-analysis-report.html` 与 `diagrams/*.svg`：核心正文自包含，不依赖 CDN。
- `evidence.json`：source ID、类型、URL/本地路径、版本/hash、定位；claims 标 source_fact/derived/assumption/official/measured/unknown。
- `architecture-inventory.json`：层位置、变体、模块边界、配置关键值、冲突与未知项。
- `coverage-plan.json`、`coverage-validation.json`：全部独立栈/组件清单与实际 HTML 的交付覆盖；局部请求明确 scope_reason。
- `graph-ledger.json`、`operators.csv`：语义图与同源算子表，schema 见 [graph-contract.md](graph-contract.md)。
- `checkpoint-inventory.json`（有权重头时）、参数公式及 `tensor-ledger.json`、`memory-scenarios.json`：实际输入、算式和放置策略。
- `verification.json` 和计算工具输出：分开记录算术、语义、来源、视觉、后端实测的范围。

文件可按项目惯例合并，但字段与证据链不能丢。仓库里只放合成示例；不把用户模型权重、私有实现或报告拷入技能。

# 功能链、仿真与多 rank 对照

沿用 0.0.2 冻结的版式、核算 helper 与来源约束。用于解释仿真差距、融合前后收益、跨硬件差距或通信长尾。

## 先建立可比性矩阵

对齐模型层型、输入/输出、实际 query 行、有效 token 与 padding 容量、dtype/量化、拓扑、cache、draft/rejection、实现版本、capture/rank、完整周期边界。不同设备 trace 同为81ms，而验证行16/128，不能据此计算硬件倍率；材料不足时并列描述，缺字段显式未知。

## 按功能链对齐

列 producer→布局/量化→通信→算子→输出处理→consumer。融合 GMM/SiTU/量化与分离算子按等价功能范围比较；不能按名字机械配对。buffer容量不是有效FLOPs，动态group_list缺失时保留工作量未知。

沿用 accounting.md：区间跨度、union、Σduration分别统计，图内/图外及主模型/draft使用同组配对周期；累计算子时间可能重叠，不能相加兑现TPOT收益。分支实际命中、整链改善、周期改善、独立客户端改善是不同证据层级。保留变慢项和长尾，变更组合不能自动拆分为单PR贡献。

## 仿真误差分层

输出可比性矩阵→功能链映射→周期预算→分层正负误差→待验证项。示例：主图仿真68.393ms/实测69.920ms，整轮70.465/81.144ms；图外2.072/11.224ms，净差10.679ms的约85.7%来自图外。attention低估16.905ms、FFN高估15.470ms，抵消后总长接近不证明分项准确。用相对仿真或相对实测百分比时注明分母。

未覆盖kernel区间不能全称Host空闲；已有CPU并集可解释其中一部分，剩余等待/调度保留未知。MC2可能含计算通信，HCCL累计包含重叠与到达等待。实际推进未知时不能把周期除以配置接受长度当实测TPOT。

当前输出是差距审计与校准建议。只有完成成本模型修改、重预测、独立场景误差验证，才称校准闭环；不以一条全局效率系数掩盖正负分项误差。

## 多 rank 等待与流水线级间均衡分析

先明确覆盖的是 TP/SP/CP/DCP 域、EP 域还是 PP 流水线级间域，再按同轮/同微批次（chunk ordinal）/同层/collective ordinal 配对。校时不足时比较局部持续时间与微批次序号，不计算跨机未同步时钟的精确到达差。

- **同层并行域（TP / CP / DCP / EP）时钟对齐偏斜与慢卡回溯**：记录上游 ready、collective start/end、专家/注意力核心算子与 Combine，以及可取得的有效 token 分布。具备同一时钟域 `Start Time` 时，可调用 `profile_math.py` 的 `analyze_cross_rank_skew(events, expected_ranks, window_ns)` 按 `(step, sync_id, role)`（其中 `sync_id` 由通信组、层号与同层调用序号唯一组成，不同通信组严禁混池）分组核验：
  1. 显式保留并标记 `matched`、`missing_or_duplicate` 与 `outside_window`，仅对 `matched` 组汇总分位数，异常组优先排查共同 forward 步号对齐或时钟偏移；
  2. 同时审视进入跨度 `start_span = max(start) - min(start)`、退出跨度 `end_span = max(end) - min(end)`、最晚进入卡 `last_enter_rank` 与最短耗时卡 `shortest_duration_rank`：当 **`start_span` 显著大于 `end_span` 且 `last_enter_rank == shortest_duration_rank`**（`upstream_straggler_wait`）时，表明早入卡在集合通信内阻塞等待最晚到达的慢卡，应沿 `last_enter_rank` 前序计算依赖回溯（对比慢组与常规组上游算子的 AIC MAC / AIV 净耗时及有效路由行数），**严禁将 `start_span` 直接从通信 `Duration` 中扣除伪造“纯通信耗时”**；某轮所有 rank 共同变慢亦不能归为单卡故障。
- **跨级流水线域（PP）**：对齐同一组稳态微批次，将每级的耗时拆成 `级内净工作量 = 计算 + 级内集合通信` 与 `级间点对点等待 = Send + Recv`。若某级（常见为承担词表/视觉合并的首级，或在每个微批次上额外执行 LM Head / Draft 层的末级）级内净工作量显著高于其余同构级，且上游级伴随持续的 `Send` 阻塞，则定位为**结构性级间负载不均衡与反压气泡**。评估优化收益时，必须按各级独立优化比例代入流水线递推重算端到端跨度，不能将非瓶颈级的局部节省直接折算为端到端加速。采样本身可能同步设备，新增计数需标开销并由授权采集流程执行。停滞与 worker 失败的等待链问题可转 distributed-inference-hang-diagnosis，本页保持离线性能分析范围。

## Token / `batch_per_dp` 扫描序列规范

跨新增 Token 档位（Prefill）或跨每 DP 活跃请求数 `batch_per_dp`（Decode）绘制算子效率扫描曲线时：
1. **显式横轴与协议隔离**：横轴必须使用显式 `tokens` 或 `batch_per_dp` 标签，严禁从静态图预分配容量 Shape 反推 Batch；不同硬件、图模式、路由分布、索引共享策略或缓存协议必须拆为独立 `series`，严禁静默拼成同一条曲线。
2. **锚点角色集冻结与 `N/A` 缺口保留**：多档位热点对比应先冻结指定锚点档位的角色集合，注明分母为入选设备核时之和（含多流重叠，不等同端到端加速比）；缺失峰值或缺失运行时计数的指标保持 `N/A` 断点并说明原因，**严禁补 `0`**；合成算术回归用例必须在图表与表头显式标注 `SYNTHETIC`，不得充当任何设备的实测性能基线。

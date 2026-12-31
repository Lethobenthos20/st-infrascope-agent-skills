# 时间口径与守恒

所有区间为同一时钟域的 `[start,end)`，内部时间为整数 ns。用 Decimal/整数解析，禁止用浮点解析 epoch 后再乘 1000。窗口两端裁剪越界任务；部分任务可计入窗口核时，但不能把完整任务的 PMU 按裁剪比例伪装成窗口 PMU。

| 量 | 算法 | 含义与限制 |
|---|---|---|
| 完整周期/窗口跨度 | end − start | 周期占比的固定分母 |
| 有效算子 Σduration | 有语义归属的任务裁剪时长之和 | 可因多流重叠大于窗口；热点核时占比的分母 |
| 有效算子 union | 所有有效区间合并后的长度 | 观测到的任务覆盖，不是硬件利用率 |
| 单层跨度 | 本层末个任务 end − 首个任务 start | 包括层内间隙和重叠；边界依赖所有权映射 |
| 类型累计层跨度 | 同类型完整层的单层跨度求和 | 不能用该类型首末事件包络或 union 代替 |
| 类型周期占比 | 类型累计层跨度 / 完整周期跨度 | 不同层跨流重叠时各类型之和可能大于 100% |
| 平均每层时长 | 类型累计层跨度 / 完整层数 | 仅完整层；部分层单列 |
| 类型核时/覆盖 | 类型内 Σduration / union | 辅助指标，与层跨度分列 |

例：两层各占 `[0,500)`、`[800,900)`，首层仅两个任务 `[0,100)`、`[400,500)`。累计层跨度为 600 ns，平均 300 ns；核时/union 为 300 ns；两层总体包络为 900 ns。三种数字不可互换。

## 所有权与上下文

- 算子按当前 rank 的本地层实例归属；通常每个有效事件只归属一个层和一个语义阶段。共享/跨层融合算子单列共享范围，不能重复计入多个层。
- 已证实的长生命周期 scheduler/AICPU helper（例如集合通信与点对点通信的 `allgather/reduce_scatter/allreduce/alltoallv/broadcast/send/receive` 对应的 `*AicpuKernel` 控制辅助核及 `HcclLaunchAicpuKernel`）单独账本，保留在时间线上但排除有效算子核时和层界定。仅凭子串 `AicpuKernel` 仍不足以无条件认定 scheduler：例如 **CANN 9.3.0 / Ascend 950 开启 `HCCL_OP_EXPANSION_MODE=AIV` 时**，`kernel_details.csv` 中 `Stream ID == "N/A"` 的 `hcom_*`（含 `hcom_allGather_AicpuKernel` 等命名）与 SQLite `COMMUNICATION_OP` 呈 `1:1` 严格双射，属于真实逻辑通信（`comm`）；而同一次通信在 `Stream ID != "N/A"`（如 `Stream 50` `AI_VECTOR_CORE`）上导出的 `hcom_*` 展开副本及 `Stream 25` `HcclLaunchAicpuKernel` 属于设备执行展开任务，若与 `Stream N/A` 逻辑行同时计入会导致通信核时 `2×` 双计，必须归为 `scheduler (semantic:false)` 并用 `CSV comm == SQLite COMMUNICATION_OP` 校验闭环。未知任务单列未知并报告计入口径。
- `semantic:false` 为时间线上下文，排除语义统计。不要靠与层区间相交把 helper 分配给每层。
- 层子类如“含额外模块”与“不含”分开；父类型总计是子类之和。父行和子行不能重复相加。
- 主模型、MTP、准备/收尾按 scope 区分。未采集到某模块不证明模型架构没有该模块。

## 占比、重叠与推断

每张表写明分母。搜索/排序只改变显示，不悄悄更换完整周期或核时分母；改变 capture/scope 时显示新口径。有效核时类别应互斥且总和一致。Cache 是独立标签，可覆盖计算或融合算子，不能与计算/通信相加成饼图。

通信与计算区间交集只证明时间重叠；没有依赖关系和关键路径证据，不能称通信完全被隐藏。窗口未覆盖部分不等于 NPU 空闲或 Host-bound。算子下降 10% 不直接等于端到端加速 10%。跨 rank 只在时钟对齐及迭代匹配后谈重叠与等待。

## 分块序列与多级流水线核算（工作稿）

当一次请求或批次被切分为 $M$ 个微批次/分块（chunk $i = 0 \dots M-1$），或跨 $S$ 个流水线级（stage $s = 0 \dots S-1$）执行时，单窗口核时不能直接乘以 $M$ 充当端到端耗时（如 TTFT）：

1. **分块分类与去编译基线**：先统计各分块处理 token 数，确定众数分块长度（modal chunk）、末尾短尾块（tail chunk）及显著偏离稳态中位数的编译/预热离群块（warmup outlier）。原始硬件墙钟（含首次编译与冷启动）与稳态去编译耗时必须分列，不可混为一谈。
2. **上下文爬升分离**：将分块内有效核时拆分为**历史长度无关项**（逐 token 投影、FFN/MoE、局部固定窗口状态等）与**历史长度依赖项**（稠密/稀疏注意力、历史索引扫描等），报告首稳态块、中位块、末稳态块的分项变化，避免用单一分块均值掩盖长序列后半程的注意力膨胀。
3. **多级流水线递推公式**：设第 $s$ 级在第 $i$ 个分块上的级内净执行时长为 $d_{s,i}$（含本级计算与级内 TP/SP/CP/EP 通信，排除级间点对点等待 `send/recv`），则理想无额外调度气泡的流水线完成时刻满足标准递推：
   $$F_{s,i} = \max(F_{s,i-1},\; F_{s-1,i}) + d_{s,i}$$
   端到端流水线跨度为 $F_{S-1, M-1}$。级间上游饥饿等待为 $\max(0, F_{s-1,i} - F_{s,i-1})$，下游反压阻塞（常表现为上游 `send` 拉长）由慢级决定。各级对比时需标注非对称边界职责（如首级词表/预处理、末级输出头/采样/投机草稿层），只有消除瓶颈级（bottleneck stage）的耗时才能按递推兑现端到端收益。
   可调用 `scripts/profile_math.py` 中的通用纯函数 `analyze_chunk_series` 与 `simulate_pipeline_schedule` 复核。

## 单算子物理原语、全签名反池化与 Roofline 校准审计

离线核算算子 `Cube MFU`、逻辑 `HBM MBU` 与通信远端有效带宽时，调用与报告编译器同源的 `node scripts/report.mjs audit` 引擎，并严格遵守以下物理契约：

1. **全签名反池化分位数统计（Anti-Pooling Full Signature）**：
   - 设备 `Duration(us)` 必须按 `(Name, Type, Rank, Input/Output Shapes, Input/Output Dtypes, Input/Output Formats, Core, Block, MixBlock)` 完整签名分组，输出样本数 $n$ 及 `P10 / P50 / P90 / Max`；严禁将不同 Shape、不同量化位宽、不同执行核类型或不同 Rank 的同名算子混池求均值。
   - 窗口首调编译/缓存瞬态与预先定义的稳态分段（如 `--skipFirst 1`）并列保存，严禁事后按耗时主观剔除慢样本；被采集窗口两端裁剪的残缺任务（`partial: true`）不得参与单算子分位数与 PMU/带宽折算。
2. **严格 `N/A` 与 `0%` 边界（执行核与通信正交律）**：
   - **纯 Vector / 搬运核（`AI_VECTOR_CORE`）**：归一化、逐元素激活、Top-K、状态递推与深度卷积等无 Cube 矩阵乘指令的算子，`Cube MFU` 必须记为 **`N/A`**（严禁记为 `0%` 或混入整网 Cube MFU 加权分母；向量等效算术量单独列示）。
   - **集合通信与算通分发/回收核**：`AllGather / ReduceScatter / AllReduce / AllToAll / Dispatch / Combine` 的 `Cube MFU` 与 **`HBM MBU` 均为 `N/A`**，严禁将跨卡载荷除以片外 HBM 峰值带宽伪造 HBM MBU。按并行度 $P$ 的远端发送比例 $\frac{P-1}{P}$（Ring AllReduce 为 $2\frac{P-1}{P}$，或按实测非对角 `routeSlots` 路由矩阵）单独核算 `remoteTxBytes` 与有效远端发送带宽 `GB/s`；仅当匹配通信组、方向与拓扑的单向出口峰值 $C_{\text{out}}$ 已确认时才输出 `commUtilizationPct`。
3. **跨模型通用算子物理原语四定律**：
   - **多权重融合低秩残差（`low_rank_residual`）**：对含多个 2D 投影权重的融合残差/超连接算子，遍历全部非池化 2D 权重矩阵求和 $\sum_i 2 M \prod W_i$ 并计入全部写出分支张量，禁止漏计门控投影 GEMM 或第二输出。
   - **状态递推（`state_recurrence`）**：在投机解码/多候选验证（$T \ge B_{\text{req}}$）下，每活跃请求读取 $1$ 份初始状态（$B_{\text{req}}$），每候选 Token（或按 `state_indices` 实测槽位数）写出 $1$ 份状态快照以支持拒绝回滚，逻辑状态流量为 $(B_{\text{req}} + T) \cdot S_{\text{state}}$，叠加非池化 QKV、门控与衰减偏置。
   - **共享前缀索引扫描 vs 逐 Query 动态块稀疏注意力二分法**：前缀索引器（`prefix_scan_indexer`）仅执行 `QK` 点积（算术系数 $2$）且同请求多候选共享读取前缀逻辑 K（$B_{\text{req}} \cdot L$）加权重与索引输出；动态块稀疏注意力（`block_sparse_attn`）执行 `QK + PV`（$2 H_q S_{\text{sel}}(D_k + D_v)$）且每候选 Query 独立读取各自选中的 Top-K KV 块（$S_{\text{sel}} = \sum_{t=1}^{T} K_{\text{sel}, t}$），必要时并列标注按请求完全共享下界与逐 Query 独立上界。
   - **动态激活张量 `Tier-3 → Tier-1` 校准升级**：静态图预分配容量下默认由同层 `Layer-Context` 与泊松期望激活专家 $E_{\text{local}}(1 - (1 - K/E)^T)$ 给出 `Tier-3 (Conditional)` 估算；若通过 `--evidence calibration.json` 提供实测 `counts / cumsum (GLIST)`、`selectedLengths`、`requestKLengths / visibleLengths` 或 `routeSlots`，自动升级为 `Tier-1 (Exact)` 精确值。
   - **融合算通 MoE（`fused_moe_comm`）三层解耦律**：当单设备内核同时融合 `Dispatch + GMM1 + 激活/重排 + GMM2 + Combine` 时，统一以完整设备操作 `Duration` 为唯一时间分母（**严禁将内存、计算、通信三项理论耗时相加充当预期下界**），并在 `audit` 中分层输出：
     1. **主逻辑 IO 与双段有效 Cube FLOPs**：按有效路由专家行 $M_{\text{eff}}$（严禁用预分配容量代替）与激活本地专家 $E_{\text{active}}$ 计输入输出激活、路由表、权重及块级 `E8M0` Scale（$F = 2 M_{\text{eff}}(H N_1 + K_2 H)$），维持主逻辑 `logicalMbuPct` 口径纯净；
     2. **内部 GM 中间态读写情景（`gmScenarioBytes` / `gmScenarioPct`）**：单独核算融合中间工作区（量化 GMM1 输入+Scale、BF16 中间激活、量化 GMM2 输入+Scale、Combine 前 BF16 结果各一写一读）情景带宽，不混改主逻辑 IO，无硬件计数器时亦不声称必定驻留片上 L2；
     3. **运行时 Tiling 去重模式驱动的单向远端载荷（`dispatchBytes` + `combineBytes` = `remoteTxBytes`）**：仅当核实运行时 Tiling 开关（如 `dedupMode 0..3`：均关/仅 Combine 去重/仅 Dispatch 去重/双向去重，`returnMode` 及 `weightsPrefetch`）或实测 `routeSlots` 时才计算跨卡远端流量，未知开关严格保留 `N/A`，且不可将源码支持视为运行时已启用。
   - **Prefill 组并集、前缀因果块三角与参数化分块原语**：
     - **查询块组并集稀疏注意力（Union Block-Sparse Attention）**：Prefill 按查询瓦片（如 8 行一组）求 KV 块并集时，Cube FLOPs 按逐 Query 满选历史块加块内下三角因果尾对数精确计量；若未获取实测组并集计数 `union_groups_mean`（`union_count`），逻辑字节与 `logicalMbuPct` 必须严格留 **`N/A`**（禁止臆测共享率，可单列高复用/满槽情景对照）。
     - **带对齐长前缀的块压缩索引器（Quantized Prefix Indexer）**：长前缀 $L$ 拼接分块 $T$（块压缩步长 $W_k$）时，有效因果扫描块数按精确块三角和 $\sum_{j=1}^{T} \lfloor(L+j)/W_k\rfloor$ 计量，压缩前缀 K（含块内 Scale）按 $\lfloor(L+T)/W_k\rfloor$ 单次逻辑读取，Top-K 输出槽数不代表扫描长度。
     - **参数化分块线性注意力（Chunked Linear Attention）**：显式区分 `chunkSize`（如 `32` vs `64`）以及分离核（`ChunkFwdH` / `ChunkFwdO`）与单核融合实现（同时含块间状态矩阵乘与块内注意力矩阵乘，不含矩阵求逆/重算非矩阵项），块宽或辅助输出变化时必须重建契约。
4. **`逻辑 MBU > 100%` 标准四步排查顺序**：
   - `1. 工作量/十进制单位(10^9 B/s)/单 Rank HBM 峰值核对` → `2. 片上 L2/UB 容量驻留与跨算子热复用判定` → `3. 完整设备 Duration 计时范围与采样核查` → `4. 内核实现边界（保留 >100% 原值并注明逻辑 IO 口径，无硬件 DRAM 计数器时不反推精确缓存命中率）`。

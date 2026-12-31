# 张量、公式与完整层路径

## 结构账本

层类型表记录：数量、位置（说明从 0 还是 1 编号）、attention 类型、MLP/MoE、额外模块及共享关系。层数求和与 config 对齐，额外 MTP 不暗加到主模型层数中。

逐逻辑算子记录 `节点 ID / 阶段 / 操作与公式 / 输入输出 shape / dtype / cache R/W / 来源 / 实现状态`，结构化格式见 [graph-contract.md](graph-contract.md)。每个输入都是有名称的端口，shape、dtype、layout 与 tensor identity 完整。算子数量表示当前拆解粒度；一行逻辑操作可能对应多个 kernel，多行也可能融合为一个 kernel。

默认记号 B=批大小、T=本次 token 数、L=总可见长度。先声明布局与 head 语义，再代入维度；全局逻辑维度、TP 本地维度、packed kernel 布局分列。transpose、reshape、contiguous 是否实际搬运需看实现，不能仅凭数学记号断言开销。

完整 decoder 至少追到 attention 输出投影、残差/GR write、MoE/MLP 和最终残差/GR write。norm 的位置与参数是否共享、read/write gate 的来源、残差原始值都要跟踪。相同 MoE 结构不代表各层权重共享，也不保证 GDN/QSA 层最终执行相同的 kernel 图。

先给公共外壳，再给每种完整变体。公共外壳不能取代完整图中的残差旁路。对于 AttnRes/GR，prefix、current block、candidate deltas 和读写门的每个对象都写生产者/消费者、生命周期与shape；只写“残差聚合”不能解释依赖。输出投影后得到的hidden与旁路融合后输入FFN的hidden应使用不同tensor identity。

### 单层追踪工作表

逐段对照 forward，记录下面各项的实际节点ID或有依据的N/A：输入/残差保存 → norm/read → 各投影分支 → 位置/局部变换 → 状态读写 → 核心算子 → 输出门/投影 → 第一次残差/write → 第二次norm/read → FFN/MoE完整支路 → 第二次残差/write → 层输出。源码中的并行执行仍以数据依赖说明，不能画成不具备的串行依赖。

每个投影都核对 `[out,in]` 或实现布局，既写单分支宽度，也写packed总宽与split sizes。注意 head_dim 与 hidden/heads 并非必然相等；low-rank、padding、tensor parallel loader 都可能改变存储形状。

## Gated Delta / 矩阵状态

按 `S_t:[B,Hv,Dk,Dv]`、`Q:[B,T,Hq,Dk]` 的布局，若 Q 头均匀映射到 V 头，记映射为 `g(hv)`：

`y[b,t,hv,dv] = Σ_dk q[b,t,g(hv),dk] · S_t[b,hv,dk,dv]`

输出为 `[B,T,Hv,Dv]`，按相同 head 顺序拼接才是 `[B,T,Hv*Dv]`。用 Dk≠Dv 的小例子检查转置，例如状态 `[2,6,96,128]`、Q `[2,3,2,96]` → y `[2,3,6,128]`。状态容量按 Hv 计，不按 Q/K 头数计。

明确实现是更新后读出还是其他约定；写出状态更新顺序及 gate/beta/缩放来源。逐 token 输出用对应 `S_t`，不能整段 Q 都乘调用末尾的最终 S。chunk 算法可能代数等价但没有逐 token kernel，不要把数学递推当成执行时间线。FP32 状态不随权重量化自动改成 BF16/INT8。

## 注意力与门控

拆开投影的 Q/K/V/gate 分支、Q/K norm、RoPE、cache 写入、选择/读取、attention、门控、flatten 和输出投影。V 和 gate 是否绕过 RoPE、索引 K 是否来自独立投影都按源码确认。

逐元素 gate 与 attention 输出需同 shape 或显式广播。例如 `[B,T,H,Dv]` 的门控可以在相同元素顺序下与 `[B,T,H*Dv]` 的门控等价；真正 flatten 的位置、激活函数和非连续布局由代码决定。拼接宽度不必等于 hidden size，中间常有输出投影，不能将不匹配的张量直接接到 MoE。

索引评分中的 h 是哪组 query 头需要单独确定，不从 attention 头数或 gate 头数猜。公式若为 `Σ_h ReLU(q_h·k_j)/sqrt(D)` 就是求和；若源码另外除 H 才是均值。Q scale 可在投影后、打分前或 kernel 中执行，核对避免重复计入。

## MoE 与额外模块

按实际顺序拆 router、score/top-k、权重归一化、dispatch、专家 gate/up/activation/down、combine、共享专家/共享 gate、输出。top-k 是激活数量，不是驻留专家数；共享专家支路绕过 routed top-k。TP/EP 通信位置需目标代码证据，未知时标待确认。

PLE/Ngram 图独立显示 token ID/history、哈希或查表、门控、局部卷积与注入位置；区分表权重和 token/conv 状态。普通层与含额外模块的层共用主骨架但标出差异。视觉与 MTP 只展开确认存在且在分析范围内的模块；无法取得配置时记未知，不填成零，也不照搬其他模型。

## 递推、元数据与精度边界

- N个packed token与B个请求的持久状态不能直接广播连接。SSM/线性注意力须显式给出request-segmented scan：序列边界/offset、单步循环体、S[b,t-1]→S[b,t]反馈、N个输出以及B个末态。chunk并行实现与单步数学等价关系单列；DAG端口检查不能证明时间递推正确。
- 状态矩阵使用真实轴顺序（如V×K或K×V），单步形状与整段形状分开。FP32归一化/递推中间值不能沿用默认BF16；记录实际cast位置。router logits、norm内部和最终logits的dtype分别查证，缺实现时保留unknown。
- 必需的元数据也是输入：视觉grid/位置频率/cu_seqlens、文本request offsets/positions、cache slot和logits选择索引。Token数变化要有显式selection/merge生产者，不能从[N,H]无解释跳到[N_logits,V]。
- 重复层使用明确repeat或层索引范围，子图有真实接口；final vision norm、最终残差和head不可埋在大框说明里。配置开关通常只改变一个行为，不能把关闭位置旋转推断为删除相应权重维度；必须核对header和loader。

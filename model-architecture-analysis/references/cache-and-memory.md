# Cache 生命周期与参数、内存账本

## Cache 对象表

每个对象记录：名字、用途、逻辑 shape、物理布局/容量、dtype、生命周期、读节点、写节点、prefill/decode 行为、来源及未知项。主图节点显示 `R/W/RW + 对象名`；读箭头从对象到计算节点，写箭头从节点到对象。权重读取、临时缓冲和跨调用状态用文字标签区分，不能只靠颜色。

按实际存在性检查：attention K/V、压缩索引 K、raw 索引历史/尾块、卷积历史、矩阵状态 S、token ID/位置/块表、TopK 临时索引、GR 当前激活、PLE 表权重、encoder输出/静态cross-KV。有证据才确认它们是否持久，不能把所有被读写的内存都称为 KVCache。

每种状态至少用一个跨调用实例说明：prefill后保存什么 → 单token decode读什么/写什么 → chunk、window或压缩块边界如何变化 → reset/请求结束如何释放。没有相关边界时标N/A。图中prior/next分成不同边界节点；同刻计算图不能以一条自循环含糊表达更新先后。

逻辑可见历史与物理保存量分列。sliding_window/mask字段不能证明cache只保留窗口；append-all实现仍按总历史增长。用有限ring公式必须给allocator或eviction证据。

卷积历史通常需要卷积前输入，不能误画为卷积输出；逻辑 K−1 与实际分配槽数可能不同。GR 残差是当前计算激活，PLE 表是权重，TopK 输出通常是本次调用临时量。prefix snapshot、投机 accept/reject/rollback、多请求复用需要额外说明状态复制、版本与重置机制，未知成本单列。

## 压缩索引的边界案例

先确认是否为从 token 1 起、长度 r 的不重叠完整块压缩；滑窗/重叠/partial pooling 要另写规则。

对于 r=4、已处理 1..6、本次到达 7..10：

| 查询位置 | 可见完整块 | 尾块 |
|---|---|---|
| 7 | 1..4 | 5..7 |
| 8 | 1..4、5..8 | 无 |
| 9 | 1..4、5..8 | 9 |
| 10 | 1..4、5..8 | 9..10 |

当前 raw K 是本次投影结果；为了跨调用补齐 5..8，需要保留之前的尾块信息。全量 raw K 不是逻辑必需：参考实现可能追加所有 raw K；目标实现可能只留有限 raw 历史和已经完成的压缩 K。尾块可保存 raw K 或足够的累加状态，具体形式看实现。不能仅按 r−1 推定物理环形容量，chunk 索引/对齐可能要求更多。

完整块池化后是否 norm/RoPE、位置取块首/末或其他规则由源码确定。未完成尾块通常不进入“完整压缩块”的 norm/RoPE，不能因此断言尾部 token 不参与 attention：它们可能通过 tail 的单 token 索引读取完整 K/V。核对实际 tail inclusion、mask 和位置约定；query 7 不能读到含 token 8 的摘要，不能用调用结束状态替代逐查询可见性。

索引 K 与 attention K/V 是两条通路。稀疏选择减少本次读取/计算量，不自动缩短完整 KV 的驻留历史。参考全量 raw 方案与目标有限历史方案分开计费，不相加成同一部署缓存。

## 内存核算

详细参数桥接、量化组件和rank放置情景按 [parameter-and-deployment.md](parameter-and-deployment.md) 执行。

先按形状逐项计算，再汇总。分开：每请求固定状态、随 token 增长的 cache、按页/块向上取整的物理分配、权重、临时激活/workspace、通信缓冲、图捕获、allocator 预留和安全余量。

常用逻辑公式（仅在布局符合时）：

- GQA K+V：`B × L × n_layers × Hkv_local × (Dk + Dv) × bytes`。
- 矩阵状态：`B × n_layers × Hv_local × Dk × Dv × state_bytes`，与历史 L 无关。
- 完整块索引：`B × n_layers × floor(L/r) × index_heads_local × index_dim × bytes`，尾块/环形另列；分配若按最大块数预留，用容量另算。

层数与主模型/MTP 范围写在公式旁。TP 小于、等于或大于 KV 头数时的切分/复制要从后端确认，不能一律把总缓存除以 TP。混合精度状态按各自 dtype 计算。

参数按实际矩阵 shape、bias、norm、router、共享专家、embedding/LM head、可选模块拆分。tied weight 只统计一次唯一参数，重复副本计入物理存储。非训练 buffer 不计参数但仍可能占内存。checkpoint index 无 shape/dtype 时，只提供条件公式或可证实的小计。

MoE 居留量包含全部 routed 专家，top-k 只用于另行定义的激活参数量。每 token 激活参数的口径需说明 embedding、共享专家、LM head、MTP 是否包含，不能拿其直接估权重内存。

量化按组件指定 bits、scale/zero point、packing/padding、未量化矩阵。EP 只切被分配的专家；attention、router、共享专家、PLE 或其他表是否复制不能统一除 EP。TP/PP/DP 同样逐组件说明切分轴、层归属及副本。CPU 表占 host RAM；设备拷贝、预取窗口和进程间共享未知就单列，不推定免费或已解决带宽问题。

结果同时提供 bytes、GB=10^9 bytes、GiB=2^30 bytes。1M tokens 写出明确整数（1,000,000 或 1,048,576），不要静默转换。权重内存矩阵只是部署预算的一部分；只有加上所有已知开销并列出未知项，才可讨论候选配置，不能把“权重装得下”写为“服务可运行”。

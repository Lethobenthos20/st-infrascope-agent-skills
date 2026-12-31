# 参数对账与部署预算

## 参数需要四种口径

1. **逻辑参数：** 模型实际数学矩阵和向量的元素数；tied权重按唯一存储/逻辑定义说明，不能含糊相加。
2. **Checkpoint物理载荷：** 实际dtype、打包权重、scale/zero-point、padding、冗余/未加载slice；header的U8数量不能直接当INT4逻辑参数。
3. **运行驻留：** loader分片/复制、解包/转换后dtype、设备/CPU放置、保留的量化辅助项。
4. **每token激活参数代理：** 实际调用的dense/routed/shared及头部口径。它不是FLOPs、访存量或延迟；embedding整表与LM head如何计数必须声明。

分组件表至少含 `component / layer count / per-layer formula / substitution / logical params / physical bytes / placement / source / residual discrepancy`。

普通矩阵 `P=in*out`；bias按真实存在性；norm按真实向量数。标准gated FFN若gate/up均H→I、down I→H，则 `3HI`；有latent入口出口时单独加矩阵。MoE驻留用全部E，激活代理用top-k，共享专家另加。所有公式适用条件都来自实现。

对账顺序：代表性层手算→每种不同shape与header比→按实际层位置求和→加非重复模块→tie/alias/loader裁切→scale/padding/重复差额→总表。官方“约X B”只在口径桥接后比较；不靠四舍五入消除无法解释的差额。

`checkpoint_inventory.py` 可读取本地目录或重复 `--header shard.safetensors.header.json`，按文件名恢复index中的shard名。它校验shape×dtype字节、offset重叠、index名称/分片一致性，不推测量化packing和逻辑参数。对于支持集以外的dtype保留partial，不按默认BF16计算。

## Cache与状态：公式、情景、物理实现分开

列清 batch B、当前T、历史L、层数、cache dtype、是否按session/rank复制。常规未压缩KV逻辑载荷 `2*B*L*Nlayers*Hkv*D*bytes` 仅适用于K/V同维同dtype。latent、compressed、index、linear state、conv、static cross-KV分别算，不能塞入同一个KV公式。

至少选择短/中/长上下文和多batch情景，覆盖固定项主导与线性项主导两端。长度从模型支持范围和用户目标选择；不要把别的报告的16K/128K变成固定要求。说明 `1K=1024` 或其它口径，GB/GiB分列。

滑窗mask只限制可见性。源码若append全部历史，物理KV仍按总L增长；只有ring/eviction或paged allocator证据才能按窗口封顶。页对齐、预分配、block metadata、碎片与最大容量单列。

## 按组件建立 rank 预算

每个情景写 `precision / TP / EP / PP / DP / world-size关系 / rank-index / layer assignment / expert assignment / state policy / capacity source`。先明确组的嵌套/重叠，不能假定 TP×EP 总是独立相乘。

每rank：

`M = W_sharded + W_replicated + quant_metadata + persistent_cache + recurrent_state + peak_activations + workspace + communication_buffers + runtime_reserve`

未知项写unknown/range，已知项只能称下界。CPU-offload表独立，不当作免费设备容量；prefill和decode不同峰值单列。

- Attention/dense按实际TP切轴；KV头不能整除TP时查复制/不均匀分片策略，无证据不给唯一数值。
- Routed专家按EP分配，shared专家、router、非MoE层可能复制；专家TP继续按代码处理。不能全部权重除EP。
- PP按实际层表，首尾embedding/head与特殊层不均匀；展示max rank，均值不能判断容量。
- FP8/INT8/INT4分别列适用组件、group/block size、scale/zero-point dtype与padding。只有权重降位宽不能顺带降低FP32状态或未量化vision。
- 给出组件堆叠表与至少一种趋势图（上下文或rank数量）。解释复制项下界、主要增长项、容量是否仅理论可放下，以及限制结论的缺口。

设备型号/容量未指定时提供符号容量C与可容纳条件，不凭空选择卡型。明确目标设备时才基于可靠资料计算卡数；运行吞吐、TTFT、TPOT必须实测或保持未测。

## 逐rank组合容量

权重表与全模型cache表分别正确仍不足以判断容量。对每个placement×batch×context，将该rank实际层型的cache/state与权重相加，列各stage/rank分项并重新取最大值；最大权重stage可能不是最大总占用stage。未验证的workspace、allocator、通信和spec快照继续保留unknown，不因下界能放下就称可部署。

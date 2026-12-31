# AscendC 自定义核与域级 Mega 融合算子实战指南

本文档提炼自 `Qwen-4`（Wave 1~13 全栈域级 Mega 算子与 `CATLASS-MSD` 双引擎）与 `Qwen-3.8-Next`（RecoverSSM / QSA）真机上板经验，聚焦 Atlas A2 / A3 (`dav-c220`, 单 Die 24 AIC / 48 AIV, `192 KiB` UB, `512 KiB` L1, `192 MiB` L2) 与 A5 (`950DT`, `216 KiB` UB) 的高收益核实现模式。

---

## 1. 域级 Mega 算子边界划分原则（为何不搞“1 层 1 核一锅炖”）

整网推理常存在每步数百至上千个 `<10 µs` 碎核（每次 Host/Stars 算子边界固定调度与栅栏底噪约 `8.5~10 µs`）。融合边界必须遵循**「保高 MFU 大投影与跨卡通信并发面，吞并其间一切胶水与状态链」**：
- **严禁将整层塞进单核**：① 会打断跨 Die/跨卡 EP 集合通信切点；② 会串行化原本与主路重叠率达 `80%~93%` 的共享专家异步副流；③ 会挤爆 `512 KiB L1 / 192 KiB UB` 被迫回退多遍 GM 搬运。
- **黄金切分法**：保留已达 `80%~98.9%` MFU 的大宽度合并 W8A8/NZ 矩阵乘，将整网其余碎核收敛为**域级 Mega 算子**（如：① 残差门控通道混合 `Mega-HC`；② GDN/SSM 前向分块 `Mega-GDN-Prefill` 与解码 `Mega-GDN-Verify(含 Lazy Commit)`；③ 稀疏索引准备 `Mega-QLI-PrePrep`；④ 注意力归一化+MRoPE+量化写页 `Mega-QSA-PreWrite-NZ`；⑤ 稀疏页并集与解码注意力 `Mega-Decode-QSA`；⑥ 同卡双 Die `Lite-EP2` 与分块词表采样预筛）。

---

## 2. `dav-c220` 编译架构与跨核同步两条生死红线

1. **纯 Vector 算子强制 `--cce-aicore-arch=dav-c220-vec`（严禁误用默认 `dav-c220`）**：
   - **机理**：在 910B/910C 上默认 `--cce-aicore-arch=dav-c220` 为 `1:2` MIX 模式，`<<<48>>>` 实际在硬件上拉起 **96 个 AIV 子核**（`GetBlockIdx() = 0..95`），但内核 `GetBlockNum()` 仍返回 `48`！
   - **后果**：out-of-place 核白跑双倍时间；in-place 状态核（如 `for (int t = GetBlockIdx(); t < total; t += GetBlockNum())`）在 `total > 48` 时，`48..95` 号核会与 `0..47` 号核**并发重复执行 `t >= 48` 的任务**（曾导致大批次后半段请求状态被二次乘以衰减系数，或数组越界/barrier 永久挂死）。
   - **铁律**：`KERNEL_TYPE_AIV_ONLY` 纯向量核编译脚本必须显式传 `--cce-aicore-arch=dav-c220-vec`，且 L0 单测必覆盖 `total_tasks > 48`（如 `B=64`）的原地幂等校验。

2. **裸 MIX 核（`KERNEL_TYPE_MIX_AIC_1_2`）必设 `SetSyncBaseAddr(ffts_addr)`**：
   - **机理**：独立 `.so` 通过 `<<<blockDim, nullptr, stream>>>` 裸调自定义 MIX 核时，设备复位后默认 `ffts_base_addr == 0`，直接调 `CrossCoreSetFlag / CrossCoreWaitFlag / SyncAll<false>()` 会触发 `errcode:(0, 0x8000, 0)` 非法 GM 访问崩溃。
   - **铁律**：Host 端首次启动时调用 `rtGetC2cCtrlAddr(&ffts_addr, &ffts_len)` 缓存 FFTS+ 控制基址并作为 kernel 参数传入，核函数入口第一行执行 `AscendC::SetSyncBaseAddr(ffts_addr)`；且**严禁在非对称条件分支（如 `if (pid < 16)`）内执行跨核同步**。

---

## 3. `MIX_AIC_1_2` 单次 Launch 跨阶段异构权重预取（隐藏冷 HBM 读取）

适用于 Decode 阶段“Vector 合并/归一化 → 窄矩阵乘 → Vector 门控激活 → 宽矩阵乘”（如 `Mega-HC`，传统 5 核链含 4 次算子边界）：
- **架构协同**：以 `KERNEL_TYPE_MIX_AIC_1_2`（`24 AIC + 48 AIV`）单次 Launch 入图，用片上 `AscendC::SyncAll<false>()`（仅 `~0.25 µs`）替代 Host/Stars 算子边界。
- **异构阴影预取**：当 Phase 1 的 **48 AIV** 正在执行 `Combine + RMSNorm` 时，**24 AIC 并行发起 `192 KiB/核` 连续 DMA，将离线预排好的 `4.50 MiB` `nZ` 权重提前搬入各自 `B1 (L1)` 驻留**！Phase 2/4 直接执行 `B1 → L0B` `LoadData2D(ifTranspose=false)` 零 `Nd2Nz` 直通 `Mmad`。
- **D1 小 Batch 满核技巧**：`M=1` 时强制 `M_pad16=16` 走 Cube `Mmad` 避开低效 GEMV；双 AIV 按 `32` 列（`64B/128B` 对齐 UB）二维切分，使 `D1` 单行也能唤醒全部 `48/48` AIV；阶段切换调用 `pipe.Destroy()` 100% 回收复用全量 UB/L1。

---

## 4. 48-AIV 极致吞吐四板斧（消灭尾波、Scalar 停顿与中间落盘）

1. **多维不整除任务 1D 展平均分**：
   - 当头数（如 `hv=24` 或 `32`）与 `48 AIV` 不整除时，按层或按头分核会产生严重尾波空核。改为 `total = num_active * layers * (num_v_heads * 2)` 一维展平，每核连续领取 `[total * idx / 48, total * (idx + 1) / 48)`，核内整数除模还原 `(active, layer, lane)`（配合 30 层单次 Launch 将状态提交提速 **`19.7×~21.1×`**，实测达 `899 GB/s`）。
2. **元数据一次性 UB / DCache 预载（主循环 0 `GetValue`）**：
   - 严禁在 tile 循环内调 `gm_ptr.GetValue(i)` 逐个读页表/有效长度（曾令 AIV `Scalar` 占比飙至 `40.4%`）。在 `Process()` 开头一次性用 `DataCopy` 将紧凑元数据表（`<= 5 KB`）搬入 UB（AIC 侧用 `DataCachePreload` + `uint64` 合并加载页号与偏移并预留下一波寄存器），主循环 **0 次标量 GM 访问**（Scalar 占比立降至 `12%`）。
3. **`Axpy` 原地融合与读写双缓冲解耦（省 32KB UB 过 192KB 红线）**：
   - 读写同一块 `half[8192]` 会串行锁死 `MTE3 → MTE2`；拆为 `half_in` / `half_out` 双缓冲，取消独立 `initial[8192]` 缓冲——先在 `acc` 累加外积，再用 `Axpy(acc, Cast(half_in), decay, 8192)` 一步替代 `Duplicate(0) + Muls + PipeBarrier + Add + PipeBarrier`，立省 `32 KB` UB 将峰值压在 `156~188 KB < 192 KB`。
4. **硬件步进 `DataCopyParams` 直拆交错投影 + 寄存器内一气呵成 + 16KB UB 位掩码去重**：
   - 从 `[T, 9856]` 合并投影拆交错 `Q/Gate` 时，直接用单条硬件步进 DMA `DataCopyParams{blockCount, blockLen, srcStride, dstStride}` 零拷贝拆入 UB，寄存器内连续完成 `RMSNorm(24-bit Newton-Raphson rstd) + Interleaved MRoPE + INT8 Quant` 直写物理页（`Mega-QSA-PreWrite-NZ` 真冷 L2 **`5,284.6 → 390.0 µs`，`13.55×`**）；
   - 大规模稀疏页表并集去重（原 18 个排序/unique 核耗 `77.1 ms`）改为每核 `16 KB` UB 位掩码 + 向量 `BitwiseOr` 规约压缩 + UB 常驻 `page_map`（`fast_prepare_union_pages V2` 压至 **`3.29 ms`，`23.45×`**）。

---

## 5. 分块线性注意力 `ChunkWY`：纯 `PIPE_V` FP32 前代求逆 + Cube Schur 补 + 两段式满核并行

针对 GDN / DeltaNet Prefill 中的 $(I + L)^{-1}$（$64 \times 64$ 严格下三角求逆）与块间状态递推：
- **代数与算力双破局**：弃用高相关长文本下会灾难性抵消发散的 BF16 4 阶 Euler 级数展开 $(I-L)(I+L^2)(I+L^4)(I+L^8)(I+L^{16})$，改用 **100% 纯 `PIPE_V` 向量化 FP32 `32×32` 逐行前向回代（Forward Substitution）+ `2×(32×32)` Cube Schur 补**，条件数 $O(1)$ 有界（极端共线 $K_i == K_j, \beta \to 1$ 反例 `cos_out = 0.999985`）；注意从模型配置动态读取末尾 `RMSNormGated` 激活函数（如 Qwen4 为 `sigmoid(Z)` 而非 `silu(Z)`）。
- **两段式 Launch 平衡波次与 HBM 流量**：
  - 若 11 核强塞 1 次 Launch 按 `B × Hv = 32` 分核，整网 `P128` 主力 `B=1` 在 24 AIC 上跑 `24 + 8` 两波（第二波 16 核空转浪费 33% 算力）；若拆 3 次 Launch 独立写出 `O_intra` 又多出 `128 MB` HBM 往返。
  - **最优解（`V6.2` 2-Launch）**：Stage 1 按 `(chunk × head)` 100% 铺满 24 AIC；Stage 2 合并 `[W; Q] @ H` 单次 `Mmad` + 双缓冲重叠 `A_mask @ V_new` 与 `RMSNormGated`（零 `H` 状态落盘），`T=8192 B=1` 冷 L2 从 `~5,040 µs` 压至 **`2,955 µs`（`1.71×`）**。

---

## 6. 延迟融合状态提交（Lazy Commit-in-Verify）与混合池 `data_ptr()` 物理归口

在 MTP 投机解码中，每轮 Verify 后独立启动 `Commit` 核更新 30 层状态需读写 `2.0~2.9 GiB` HBM（约 `3.59 ms/cyc`），且放异步副流会与 `Draft 0` 抢爆 HBM 反慢 3 倍：
- **序言融合消除独立 Commit**：将上一轮确定采信长度 `pending_acc` 后的状态提交**延迟融合进下一轮 `Mega-GDN-Verify V3` 的序言（Prologue）**——读取旧 `S_0` 入片上后，立即按 `pending_acc` 回放 `replay_cache` 得到新起点，无缝衔接本轮 Verify 递推并一次性写回新 `S_0`。独立 `Commit` 核耗时直接归零（**`3.588 → 0.000 ms`**，整步净省 `1.64~2.03 ms/cyc`）！
- **【P0 安全护栏】按物理池 `data_ptr()` 统一建表**：vLLM 混合 KV 池中多个 GDN Attention Group 共享同一底层物理张量 `kv_cache[1].data_ptr()` 并互斥分配 `block_id`。Lazy 状态跟踪表**严禁按逻辑组名分别建表**（否则跨组释放重分配 `block_id` 时旧组残留 `pending_acc > 0` 会把未初始化 `replay_cache` 提交成 `'!!!!'` NaN），必须以 `(device, kv_cache[1].data_ptr())` 为唯一主键统一维护 `_PoolLazyState` 并在 `prepare` 同步清理重分配槽位。

---

## 7. 长上下文稀疏注意力 P/D 异构双引擎分治与满载余数拆尾 (`SK3`)

- **存储耦合、计算解耦**：Prefill QSA（连续 token、L2 可容纳、瓶颈在 Union 掩码死算力膨胀）与 Decode QSA（多请求 0% 页重叠、1KB 随机 HBM Gather + MTP `G=4` 同请求共享）处于相反 Roofline 象限，**严禁强套同一计算核**。
- **Drop-In HND 外部契约优先**：跨 P→D Mooncake 传输保持标准 `HND/BLHNC` 外部页布局（零侵入兼容现网 Prefill `GBSA`），Decode 核内由 AIC `MTE2` 加载 L1 并对同请求 `G=4` Query 做位图 Union 共享 KV 页读取。
- **高并发非整波余数拆尾（`Split-K=3`）**：当每 Die 并发请求数 `B`（如 `38` 或 `40`）除以 `24 AIC` 产生不满波余数（`14` 或 `16` 个核忙、`10` 或 `8` 个核闲）时，对余数请求开启 `Split-K=3` 拆尾填满空闲 AIC（实测 `C80` 满载 `dqa_attn` 净省 **`-1.037 ms/cyc`**）。

---

## 8. AscendC 硬件开方 `Sqrt/Rsqrt` 精确牛顿残差一步补偿

当用 AscendC 重写含 `RMSNorm + INT8/BF16 量化` 的融合核并对标 CPU `FP64 → FP32 → BF16/INT8` 真值时，AIV 硬件 `Sqrt` 存在 1-ULP 偏差（65,536 行中约 5,001 行差 1 个 FP32 ULP，落在量化 `63.5` 或 BF16 中点处会翻转码字）：
- **零成本精确补偿式**：对硬件初值 $\hat{s} = \text{Sqrt}(x)$，利用高位偏置拆分乘积求精确平方残差 $r = x - \hat{s}^2$，再执行一步补偿 $s = \hat{s} + r / (2\hat{s})$，即可在 65,536 行上与 IEEE-754 单精度精确开方达到 **`0` 差异**。
- **`float → bf16/half` 精确 RNE 舍入模式**：在昇腾 ISA / AscendC 中，`RoundMode::CAST_ROUND` 为四舍五入远离零（Round-Half-Away-From-Zero，会导致 `0.16%` 元素出现 1-ULP 偏差）；凡需与 PyTorch / IEEE-754 标准最近偶数舍入（RNE）达到 **`100% 0-ULP` 逐位对齐**，必须使用 **`AscendC::RoundMode::CAST_RINT`**。

---

## 9. `CATLASS-MSD` 零拷贝四位直读（调原生 `W4A4` Cube）与 P/D `MSD-MegaMoE` 终极架构

在 W4A8 / W4A16 MoE 路由专家优化中，若让 AIV 先把 INT4 权重解包为 INT8 落 L2 再喂 AIC，会卡在 **`~669 GB/s` L2 二级中转带宽天花板**（反输给 CANN 硬件 NZ INT4 直进 L0B）；若按 `1-AIC = 1-Expert` 分派 `125` 个活跃专家到 `24 AIC`，又会在第 6 波产生 19 核空转（反慢 `+20.5%`）。终极破壁三件套：
1. **`alias_nz_storage` 零拷贝直读 Format 29 `int4b_t` + `MSD` 高低 4-bit 拆位**：
   - 通过 `torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata` 零拷贝别名引用原生加载器的 `FRACTAL_NZ` (Format 29) `int4b_t` 权重直搬 `GM → L1B → L0B`（注意修补 CATLASS `v2.3.0` `sizeof(ElementB)` 把 `int4b_t` 误算 1B 的缺陷为 `SizeOfBits / 8`）；
   - AIV 在聚行时将小体积 INT8 激活拆为 `16×hi + lo + 8` 两行 `int4b_t`，调用 A3 原生 **`W4A4` Cube（`1,189.6 TOPS`）**，再由 AIV FP32 `Axpy` 加 `8 × sum(W) × scale` 零误差还原 `W4A8`（对 FP64 相对 L2 误差仅 `0.166%`，反超 CANN 双 GMM 的 `0.40%~0.45%`）。
2. **Prefill `12→1` 单核全融合（`t=0` 零等待并发 + `CrossCoreFlag` 热 L2 接力）**：
   - 旁路首 Norm，使 AIC 在 `t=0` 无需等 `normReady` 立即并发发射 `Router + SharedGateUp` 投影（与 AIV 动态量化 + MSD 拆位 100% 重叠）；加载期将极小的 `W8A8` 共享专家（每层仅 `6 MiB`）无损反量化为 BF16，并将 `pipelineShared` 双波流水阈值下调至 `4096`（`T=8064` 真冷 `3,551 → 2,152 µs`，**`1.64×`**，整网纯 P 吞吐 **`+11.3%~+16.7%`**）。
3. **Decode 多核协同切 N (`S1=2, S2=4`) + `128 KiB` 线性突发 + 编译期 `.ascend.meta` 激活 `+8 TiB L2_CACHE_HINT`**：
   - 2 或 4 个 AIC 协同切分同一专家的 `Gate/Up` 与 `Down` 列块，铺平 `(expert, N_tile)` 队列彻底消除 125 专家尾波；废除 `16×2 KiB` 跨步碎读，改为 `128 KiB` 1D 全 K 连续突发 DMA（单核 `PIPE_MTE2` 达物理极限的 `97.7%`）；
   - **破解 `SetL2CacheHint` 静默空操作暗坑**：`dav-c220` `tikcfw` 默认未定义 `L2_CACHE_HINT` 宏会导致 `SetL2CacheHint` 退化为空操作（在脏 L2 下触发 `187.5 MiB` 脏行回写）；须在编译期注入 `.ascend.meta` 显式启用 **`+8 TiB` 双页表偏移 (`CACHE_MODE_DISABLE`)** 绕过 L2 读取一次性专家权重，同时保护 KV Cache 的 L2 驻留（真冷 160/160 全胜 CANN 双 GMM，缩时 `11.4%~19.8%`，逻辑 MBU 达 `58.9% / 942 GB/s`）。

---

## 10. MoE 路由代数消元全向量 `Sort32` 与单次预量化 `DataCopyPad` 散写

1. **分母恒等消去 + 三级 `PIPE_V Sort32`（`6.59×`）**：
   - `Softmax + Top-K renorm` 中全局配分函数分母 $Z = \sum_j e^{x_j}$ 在重归一化时数学恒等消去！彻底砍掉 256 维 `Exp` 与标量归并（原核 `AIV Scalar=55%, MBU=3.4%`），直接对原始 FP32 logits（禁先转 BF16，否则引发 `3.73%` 并列选集翻转）做三级 `PIPE_V Sort32`（`256→64→16→8`），仅对胜出 Top-8 求 `Exp/Sum`（`T=8064` 冷 L2 **`198.6 → 30.1 µs`**）。
2. **单次预量化反冗余重排 + MTE3 `DataCopyPad` 4B 散写（`2.41×`）**：
   - 每 token 仅在 UB 内做 **1 次** INT8 动态量化（消除 Top-8 下 `8×` 重复量化与 `16.8 MB` 中间落盘），并用 MTE3 byte-masked `DataCopyPad` 4B 散写 `dynamic_scale` 规避 48 核标量写 DCache 行冲突（逻辑 MBU 从 `32.5%` 跃升至 **`78.6%`**）；同时将 `N=1` 窄共享专家门控（原 MatMul Cube MFU 仅 `0.02%` 却抢主流 AIC）迁至 48-AIV 融合点积+门控+残差。

---

## 11. `MIX_AIC_1_2` 纯 AIV 序言解绑（`SyncAll<true>`）、单缓冲生产/消费同域门控与 `PIPE_ALL` 禁区

1. **序言仅 Vector 干活时严禁用 `SyncAll<false>()` 绑架 AIC**：
   - 在 `Mega-GDN-Verify V4b`（内吸跨步 `CausalConv1d` `3→1` 核，单步砍 60 核）中，初版用全核 `SyncAll<false>()` 令 24 AIC 干等 48 AIV 序言卷积白亏 `28 µs`，且按 64 步长 `DataCopyPad` 读 `a/b` 门控再亏 `45 µs`（反慢 `+1.25 ms/步`）；
   - **正解**：将 `[b|a]` 写成连续平面单次 64 列读入，序言改用 **AIV-only `SyncAll<true>()`**（AIC 不进该屏障，提前并发预取 `S0` 状态），真冷耗时直接从 **`308.7 → 155.1 µs/层（1.99×）`**！
2. **【P0 防同址 WAW 漂移】偏斜空子核（`my_rows == 0`）生产/消费同域门控，忌靠 `PipeBarrier<PIPE_ALL>()` 硬刹全流水兜底**：
   - `1 AIC : 2 AIV` 按行切分遇单行专家 tile（`m=1`）时，`sub_aiv 1` 分到 `my_rows == 0`（仍须陪跑 `CrossCoreWaitFlag / CrossCoreSetFlag` 凑齐组内握手计数）。若在 `if (my_rows > 0)` **外面**无条件向单缓冲 UB（如 `sc/sb`）发 `DataCopy`，而消费侧 `WaitFlag<V_MTE2>` 在分支**里面**，`my_rows == 0` 跳过消费锁直发下一拍同址 `DataCopy` 会触发多通道 `PIPE_MTE2` 乱序落盘 WAW 覆盖（慢 HBM Miss 晚于快 L2 Hit 覆写局部 128 列，固定输入 `179/180` 拍漂移）！
   - **工程正解优先级**：① **首选同域门控（零 Barrier + 省带宽）**：将单缓冲 `DataCopy` 一并收进 `if (my_rows > 0)` 内，确保异步发射与 `SetFlag/WaitFlag` 严格成对，杜绝空核发废 DMA 争抢兄弟核带宽；② **次选定向单管线栅栏**：确需跨分支同址覆写时仅用 `PipeBarrier<PIPE_MTE2>()`；③ **`PipeBarrier<PIPE_ALL>()` 严格禁区**：`PIPE_ALL` 会冻结标量前端并拍平多级异构重叠流水，**仅限排障期作为“核内同步漏配二分探针”**（定位后必须换回精确同步）或核退出边界，严禁留作热循环常规手段。此外，图内原地更新的动态 GM scale 禁标量直读，须经 `MTE2 DataCopyPad` 入 UB 配对 `MTE2_S / S_MTE2`。

---

## 12. 稀疏注意力四大微架构进阶（滑窗续载 / `Fixpipe INT32→FP32` / 位图页段 / 冷页均分）

1. **4-tok 碎页 `AIV 1D DataCopy` + 2048 块分段滑窗破 `192 KB` UB 墙（`Mega-P-QSA G=8`）**：
   - `nValue=4` 碎块下 `AIV 1D DataCopy` 比 `AIC Nd2Nz` 快 **`4×`**（`3.57 vs 14.56 ms`）；拆出独立 `16 KB softAuxBuf` 消除 `bufB` 假别名；
   - 注意 A3 显式 `TBuf` 安全水位为 **`<= 176~180 KB`**（编译器顶部需预留 `8~16 KB` 寄存器溢出栈，手算 `180.75 KB < 192 KB` 仍会爆栈越界！）：当 `G=8` 极限互斥并集扩至 `UB_MAX_U = 4160` 块时，采用 **2,048 块滑动窗口在第 32 个 tile 流式续载后半段元数据**，总 UB 反压至 `160 KB`，`0` 漏块且较原库省时 **`80%`**。
2. **`Fixpipe` 无量化直出 `INT32 → AIV FP32` 全精度打分（`Mega-P-QLI V7d`）**：
   - 弃用会损召回率的 `Fixpipe FP16` 分段量化，令 Cube `Fixpipe` 直出无损 `INT32` 累加值由 AIV 转 `FP32` 缩放、4 头加权与 Top-512 排序（注意乱序页 `ksUb` 复用必加 `HardEvent::V_MTE2` WAR 屏障），128K 严格 `Recall@512` 达 **`100.0000%`**（反超原版 `99.955%`）且冷 L2 提速 **`2.05×`**。
3. **形状门控位图页段向量化（`dqa_vector_spans`，仅 `G==4 && width==515` 放行）**：
   - 对 `G=4` 4 行投机 Query 排序后做向量按位或 + 位图标记页段起点（每 32 块断段）+ 向量压缩，`AIV Scalar` 从 `89.4%` 骤降至 `29.6%`，实网核时 **`200.7 → 43.0 µs（4.6×，整步省 1.75 ms）`**；但 `G=1`（草稿层单行天然唯一）走位图会反慢至 `0.65×`，必须在 Python 与 C++ 四处锁死静态形状守卫零成本回退原核。
4. **`Host-UVA` 冷页前缀和均分（`107 GB/s`）与尾页 `0` 号页同址 DMA 截断**：
   - 将全批冷页 miss 计数搬入 UB 按前缀和均摊给 `24 AIV`，使跨 PCIe UVA 有效载荷带宽从 **`46.9` 翻倍至 `107.0 GB/s（2.28×）`**，未隐藏暴露压至 `0.066 ms/步`；
   - 页表尾页未满 32 槽的无效槽常填 `0` 号物理页（在 `4096 → 4097` 压缩块边界触发 31 路同址 HBM Bank 冲突，核时暴涨 `2.4×`）：必须在 **`MTE2` 阶段跳过无效槽 DMA**，但 **100% 保持 Cube `Mmad / Fixpipe` 满块矩阵形状不变**（盲缩 `Mmad` 会破坏 NZ 对齐漏选数千索引）。

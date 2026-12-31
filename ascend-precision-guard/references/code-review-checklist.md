# 代码开发与 PR 检视：7 大高危精度代码红线清单

在编写或检视 `vllm-ascend`、AscendC、TileLang、Triton-Ascend / TLA、ACLNN C++ 代码时，逐域核查以下高频致障模式。

---

## 域 1：算子核内流水同步、尾块与寻址安全（AscendC / TileLang / Triton / TLA）

1. **【P0】循环出口、空波分支与双缓冲尾槽漏加 `PipeBarrier`**
   - **反例**：① `BS=1/2` 或 `active_jobs==0` 不进主循环直接退出内核，未加 `PipeBarrier<PIPE_ALL>()`；② ping-pong 双缓冲退出循环只等最后槽位，漏等 `prev_buf`；③ `inactive/padding` 分支 `Duplicate(out, 0)`（Pipe V）后未发 `PipeBarrier<PIPE_V>()` 直接进入公共 `Cast(norm_x, out)`；④ 栈上同一块 UB 连续 `Duplicate` + 异步 `DataCopy(MTE3)` 写 `output/SUM/MAX` 未做同步，后一次填充直接踩坏前一次尚未搬完的数据；⑤ 融合 GMM 后处理（如 `a8w4_msd_post.h`）局部 UB 复用边界缺少 `MTE2/V/MTE3` 同步（引发 `99/150` 随机分叉）。
   - **红线**：核函数所有返回路径补齐出口屏障；凡复用同一片 UB 的相邻流水（`MTE2↔V`、`V↔V`、`V↔MTE3`）必须配平 `SetFlag/WaitFlag` 或 `PipeBarrier`；严禁留存 `if (false)` 屏蔽 `WaitFlag` 或 `if (!eligible) return;` 静默吐未初始化 GM（不满足条件必须显式报错或走完整 fallback）。

2. **【P0】无符号 DMA 行步长下溢、`int32` 字节偏移溢出与写工作区跨度错配**
   - **反例**：① Cube `G2U` 计算 `uint32_t((stride - width) * sizeof(Tp))`，遇到广播视图（`stride=0`）或窄步长切片（`stride < width`）直接无符号下溢越界；② 从 `QKVZ` 切出的非连续门控视图 `z`（宽 `3072`, `stride=8192`）直传未支持非连续行距的融合核；③ 大页池 `page_id * page_rows * stride` 用 `int32` 乘法溢出（`>= 2^31`）；④ 融合 MoE `dispatch_ffn_combine` 按 `K = hidden_size` 硬编码 workspace 行跨度，当 `N = 2 * intermediate_size > K` 时第 `r+1` 行踩坏第 `r` 行尾部（软乱码）。
   - **红线**：Python/C++ 准入层显式校验 `stride >= width`（非连续切片在融合核入口按需 `.contiguous()`），大页偏移强制 `int64_t`，共享 workspace 行跨度取 `max(N, K)`。

3. **【P0】Triton-Ascend / BiShengIR 编译与流水高危禁区**
   - **反例**：① 同一 `@triton.jit` 内混编 AIC `tl.dot` 与 AIV Softmax 循环，在 `NPUGraph.replay()` 下跨核缓冲区半块污染（50% 元素错）；② 在 A3（`910_93`）开启仅 A5（`91095`）支持的 `enable_dynamic_cv_pipeline=True`；③ 对 1 字节 `int8 [32, 256]` 做 `tl.trans` 直送 `tl.dot`（L0B `zN` 分形错位，余弦跌至 `0.24`）；④ 空块/掩码外 `tl.exp(scores - shift)` 未包 `tl.where(keep, ..., 0.0)` 或强衰减 `exp` 前未做上限 clip，炸出 `NaN` 污染整行；⑤ 用倒数近似代替精确除法/平方根（如近似 `SiLU` 致首步 `KL=0.429`）；⑥ 随意把二维单行归约改成一维分段 `tl.sum` 标量累加（128K 下产生 4~8 ULP 漂移）；⑦ A3 单 AIV UB 超 `192 KiB (1,572,864 bits)` 或 `BV>=64` 同步死锁。
   - **红线**：A3 复杂 CV 混核优先拆核或走 AscendC/CANN C++；所有 `exp` 必带掩码清零与上界截断；保持与基线一致的归约树阶数与精确除法；TLA 多波标量读只读页表显式设 `bypass_dcache=False`，`set/wait` 置于 SIMD 域外并在全分支配平。

4. **【P1】稀疏注意力候选裁剪破坏双核切分与 Causal 统计量契约**
   - **反例**：仅按尾部 `id < 0` 缩减 S2 长度，忽略了：① 中间存在 `-1` 空洞时缩短总长会改变双 AIV `mid = len / 2` 分界，使 AIV1 踩到空洞提前 `break` 漏算有效候选；② 非负但 `id >= causal_threshold` 的全掩码行缩短长度会改变 legacy `SUM = originalCapacity` 统计量，破坏跨卡 DCP LSE 归并。
   - **红线**：裁剪快路径必须严格校验「紧凑有效前缀 + 负值后缀 + 无越过 `causal_threshold` 的全掩码变化」，否则完整回退原容量路径。

5. **【P0】AscendC 编译架构标志错配（`dav-c220` vs `dav-c220-vec`）、裸 MIX 核缺 `SetSyncBaseAddr` 与硬件 `Sqrt` 双重舍入翻转**
   - **反例**：① 910B/C 纯 Vector 算子（`KERNEL_TYPE_AIV_ONLY`）误传 `--cce-aicore-arch=dav-c220`（MIX 模式），`<<<48>>>` 实际拉起 **96 个 AIV 子核**而 `GetBlockNum()` 仍返 `48`，导致 `task >= 48` 被双核并发重复执行（in-place 状态二次衰减或越界，`C31`）；② 裸 MIX 核未传 `rtGetC2cCtrlAddr` + `AscendC::SetSyncBaseAddr(ffts_addr)` 调跨核同步即崩 `0x8000`；③ AIV 硬件近似 `Sqrt/Rsqrt` 与 IEEE-754 FP32 存在 1-ULP 偏差，叠加 `FP64 → FP32 → BF16/INT8` 双重舍入（Double Rounding）在 `63.5` 或 BF16 中点处翻转量化码（`C46`）。
   - **红线**：纯 AIV 核强制 `--cce-aicore-arch=dav-c220-vec` 并测 `total_tasks > 48` 原地幂等；裸 MIX 核入口首句必设 `SetSyncBaseAddr`；对标严格 0/1-ULP 真值时用拆分平方残差一步牛顿补偿 $s = \hat{s} + (x - \hat{s}^2)/(2\hat{s})$ 并对齐目标两级舍入链。

6. **【P0】Triton 显式 `scope(core_mode="cube")` 混入切片拼接被 `SplitMixKernel` 静默删写（0 写 3 读）与 2D 动态 `insert_slice` 脏片**
   - **反例**：① 手动 `scope(core_mode="cube")` 内用 `insert_slice` 或 `tl.join` 拼接 token 送 `tl.dot`，编译运行 **0 报错**，但 `SplitMixKernel` Pass 静默裁掉全部 3 次跨核 workspace `hivm.hir.store`（变成 `0 写 3 读`），输出全为 `0` 或 `10^-37` 垃圾值（`C32`）；② AIV 循环 16 片用二维动态偏移 `insert_slice` 拼回行缓冲时第 `4..14` 片写出重复数据（若只验量化 `scale` 不验码字即漏检，`C34`）；③ 从 GM `tl.load(ONE)` 做除法锁死 `vrec` 优化。
   - **红线**：显式 `cube` scope 严禁含任何产生 Vector IR 的切片/拼接/重排（离线用 `bishengir-compile` 核对 `before/after.mlir` 的 workspace `store == load`）；动态分片写回必在 `M=192` 非对称输入下同时逐字节校验量化码与 `scale`。

7. **【P0】`MIX_AIC_1_2` 分支外发射单缓冲 `DataCopy` 致空子核（`my_rows == 0`）同址 WAW 漂移、乱序页缺 `V_MTE2` WAR 屏障、`CAST_ROUND` 误用与显式 UB 踩爆顶部保留栈**
   - **反例**：① `1 AIC : 2 AIV` 按行切分时，在 `if (my_rows > 0)` 分支**外**无条件向单缓冲 UB（`sc/sb`）发 `DataCopy`，而消费侧 `MTE2_V / V_MTE2` 在分支**内**——遇单行专家 tile（`m=1`，第 2 个 AIV `my_rows == 0`）跳过消费锁直进下一拍同址 `DataCopy`，触发多通道 `PIPE_MTE2` 乱序落盘 WAW 覆盖（局部 128 列持续漂移，`C51`）；② 乱序页表下 `ksUb` 循环复用漏加 `HardEvent::V_MTE2` WAR 屏障引发 `5%` 尾行漂移（`C52`）；③ `float → bf16` 误用 `RoundMode::CAST_ROUND`（四舍五入远离零）而非 RNE `CAST_RINT`（`C55`）；④ A3 显式 `TBuf` 分配 `180.75 KiB < 192 KiB` 仍踩入编译器顶部保留栈（`8~16 KiB`）越界崩溃（`C55`）；⑤ Triton 核内有符号负槽 `slot=-1` 未先钳位安全地址 `0` 直接乘大步长越界（`C54`）。
   - **红线**：**生产/消费同域门控**——单缓冲异步 `DataCopy` 与其消费 `SetFlag/WaitFlag` 必须在同一 `if (my_rows > 0)` 条件域内严格成对（零 Barrier 且省空核废 DMA；若确需跨分支同管线同址覆写仅用定向 `PipeBarrier<PIPE_MTE2>()`，**严禁在热循环用 `PipeBarrier<PIPE_ALL>()` 停全流水替代精确同步**，`PIPE_ALL` 仅限排障期核内同步二分探针或核退出边界）；动态 GM scale 经 `MTE2 DataCopyPad` 入 UB 配 `MTE2_S/S_MTE2`；对齐 PyTorch RNE 统一用 `CAST_RINT`；A3 显式 UB 严控 `<= 176~180 KiB`；负槽先钳位 `0` 且写回用标量 `if` 整块跳过。

---

## 域 2：图模式（ACLGraph / Dynamo FX）、多流重叠与主机发射序

1. **【P0】Python 层读动态 Metadata 被 Dynamo 预热固化为常量 `0`**
   - **反例**：在被 `torch.compile` / Dynamo 追踪的 `forward` 中写 `n = attn_metadata.num_actual_tokens if attn_metadata else 0` 传给算子；预热期 `attn_metadata=None` 将字面量 `0` 焊死进 FX 图，线上真实 Decode 把整层输出全清零（`125/128` 题 `!!!!`）。
   - **红线**：动态 token 数、slot 计数必须在 **opaque custom op 内部**通过运行时 `forward_context` 动态读取；新自定义核心算子必须同步注册进 `compilation_config.splitting_ops`。

2. **【P0】混用 `torch_npu` 异步 `TaskQueue` 与外部 `ctypes` / 裸流直调**
   - **反例**：前序 PyTorch/Triton 算子走 `torch_npu` `TaskQueue` 异步入队，后序自定义 C/TileLang 算子拿 stream 指针经 `ctypes` 裸调下发——ACLGraph 录图时主机线程竞态导致后序算子先于前序算子被录进图（首 token 吐 `!` / `NaN`）。
   - **红线**：任何绕过 `torch_npu` 算子分发器的外部 C/TileLang 发射入口，下发前必须调用 `_npu_getCurrentRawStream` 排空（drain）当前流 `TaskQueue`。

3. **【P0】ACLGraph 静态地址失绑、缩桶尾行残留 `NaN` 与 Padding 哑行越界**
   - **反例**：① 有效行数变小时重新 `torch.empty` 分配新缓冲，录好的图仍读捕获期旧地址；② `at::empty` 分配输出或跳过无效 tile，大桶（128）切小桶（64）时 `[actual, capacity)` 残留旧值或 `NaN`（尤其下游接 flatten + GEMM / AllGather，或接 bool 掩码 `FIA` 时被屏蔽槽位的 `NaN` 仍会击穿掩码污染整行！）；③ 图填充虚拟行（`block_rows < padded_rows` 或 `0` 行）直接进入 HC 融合 Norm、PLE/GDN Commit 更新状态，或不等行时退回算术顺序不同的双遍路径。
   - **红线**：图持久缓冲按最大捕获容量一次分配、原地复用；TND/变长输出及 bool 掩码 FIA 输入的无效尾块/空行必须显式清零（或填 `-1`）；状态写回核必须用 `n_live_rows` 严格屏蔽虚拟填充行；图路径严禁出现 `.item()`、`.cpu()` 或向 `SymInt[]` 传 Device Tensor。

4. **【P0】多流重叠（`multistream_overlap`）跨流竞争与 P/D 阈值漏判**
   - **反例**：① 辅流提前调用 `self.layer.expert_gate(...)` 与主流并发争用；且开关仅拦截了 D 侧 `M <= 512`，漏掉 P 侧 chunked prefill `M = 4096 > 512` 仍落入辅流把首 token 搞成 `!!!!`；② 异步跨流 Commit 未在采样返回或下步 Layer 0 前 `wait_event`；③ 盲删副流等待栅栏致双流争抢 AIC Cube 核劣化。
   - **红线**：辅流严禁触碰主流共享可变模块/缓冲；所有 `M` 行数分流必须同时核对 P（chunked prefill 大 M）与 D（小 M）双侧行为。

5. **【P1】动态批次行数编入 JIT 编译 Key 引发线上秒级卡顿**
   - **反例**：把动态 unpadded `rows / num_tokens` 或浮点 `scale` 放进 `@lru_cache` 键或 `tl.constexpr`。
   - **红线**：动态行/列改做 kernel 运行时标量参数，编译 key 仅保留静态块尺寸、dtype 与架构常量，并在 `kernel_warmup` 预热。

6. **【P0】ACLGraph 首次 `forward` 惰性初始化全局 `_WORKSPACE` 导致其余 37 个图桶读脏显存**
   - **反例**：在算子包装器中写 `if _WORKSPACE is None: _WORKSPACE = torch.empty(...)` 或首次 `forward` 才缓存派生常量；录图时初始化仅被录进第 1 个触发的图桶，线上跨桶回放（`T=256 ↔ T=4`）直接读未初始化内存或扩容后悬空旧指针（`C43`）。
   - **红线**：凡被 ACLGraph 消费的持久 Workspace、派生权重、`arange` 基址必须在模型加载期 `process_weights_after_loading` 按最大捕获容量**一次性 eager 预分配并填好初值**。

7. **【P0】分块 Prefill `1-token` 尾段单发/混批量化分裂、C8 Union 当前页 BF16 覆盖断层与 QLI 行数敏感**
   - **反例**：① 切块后剩 `1-token` prompt 尾段被标 `is_prefilling=False`，单发落入 Decode INT8 `p_scale=127` 概率量化路径，与 `>1` token 请求混批却走 `NO_QUANT` BF16 Union 路径，同输入误差相差 **4.3 倍**（`C35`）；② C8 Union 用原始 BF16 `_scatter_current` 覆盖当前页，造成同 chunk 内无损 BF16 vs 跨 chunk/Prefix Cache/D 端有损 C8 的表示断层（`C36`）；③ INT8 `QuantLightningIndexer` 受输入批行数影响翻转第 512 名临界候选，且误把 `MRV2 max_seq_len`（静态总容量）当活跃长度导致短请求误入重排核（`C37`）。
   - **红线**：`kv_producer` 中 `query_len==1` 的 prompt 尾段局部归入 BF16 Union（排除 `skip_topk=True` 草稿层）；C8 Union 统一先写 C8 页再全量从 C8 反量化；长序列 QLI 多取候选（如 `Top-528`）对边界 32 候选做 Triton FP32 精确重排 + 最小组号平局决胜，分派条件读活跃请求 CPU 长度上界。

8. **【P0】PyTorch-NPU (`PTA`) C++ `OpCommand` 捕获 `Tensor` 死锁、`ACLGraph` 捕图直发未排空插队乱序与 `dlsym` 递归符号劫持**
   - **反例**：① `OpCommand::SetCustomHandler` lambda 按值捕获 `at::Tensor`，工作线程析构抢 Python `GIL` 与主线程 `OpCommand::Run` 等 `TaskQueue` 锁形成 **AB-BA 永久死锁**（`C49`）；② `currentStreamCaptureStatus() != None` 捕图直发分支未先排空 PTA 主机队列，导致前序 `scatter/ReverseV2` 晚于直发核入图，直发核“插队”读旧权重而事后查返回张量看似全对（`C50`）；③ Workspace 未按 `(dev, stream)` 隔离或扩容释放旧 Buffer 致旧图 Use-After-Free；④ `ASCEND_CUSTOM_OPP_PATH` 第三方 `libcust_opapi.so` 链接基础 `libopapi.so`，被 `dlsym` 顺 `DT_NEEDED` 递归提前劫持原生 `GBSA` 符号致整网吐 `!!!!`（`C53`），或多模板核漏改 `3/5` 门控分支被内置同名 `SiLU` vendor 遮蔽（`C53`）。
   - **红线**：C++ 发射必用纯裸指针 **POD + `static_assert(is_trivially_copyable_v)`** + 主线程 `recordStream`；Eager 主线程取 `stream(false)` 进 `OpCommand`，**捕图直发 `fn()` 前必加 `(void)c10_npu::getCurrentNPUStream().stream(true);` 排空队列**；扩容旧 Buffer 入 `_RETIRED_WORKSPACES` 保活；启动前用私有 overlay 隔离污染 vendor 并执行 `dlsym` 提供者核验与 **`Z=0` 零门控非零范数探针自检**。

---

## 域 3：权重生命周期、`FRACTAL_NZ` 布局与原地污染

1. **【P0】Pad / Slice / Transpose 降维 `.view()` 未 `.clone()` 直接转 `FRACTAL_NZ`**
   - **反例**：TP16 下 `96/16 = 6` local heads pad 到 `8` 后 `F.pad(w_3d, ...).view(M, N)`（哪怕带 `.contiguous()`），底层 3D padded base 元数据仍干扰 `npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)` 物理分块，导致投影错乱、MTP 采信率跌至 `1.5%~3%`；或先转 NZ 再按 ND 切片。
   - **红线**：**先完成全部切片/拼接 → 降维 `.view()` 后显式 `.clone()` 物化独立 2D 连续存储 → 最后一步再转 `FRACTAL_NZ`**；对齐补齐的末尾 `pad_size` 行必须显式 `.zero_()`。

2. **【P0】`__init__` 预计算派生权重未挂接层级别加载与热重载原地刷新**
   - **反例**：① `__init__` 对空 `A_log` 预计算 `_recoverssm_exp_A_log_fp32`，加载真权重后未刷新（误差 `99%`，GPQA `33/198`）；② KDA `_pack_conv_weights` 挂在子模块 quant hook 上，Level-2 Sleep `reload_weights` 后未重跑产出 `NaN`；③ 刷新时重新绑定新 Tensor 破坏 ACLGraph 捕获的 `data_ptr`。
   - **红线**：派生权重统一在**当前层 `process_weights_after_loading`** 计算，首次分配后所有 reload/update 一律用 **`.copy_()` 原地覆盖**保持 `data_ptr` 恒定；不可逆释放原 ND 权重（置 `shape=(0,)`）前必须 fail-closed 确认当前 SoC 已编译对应算子且处于预期图模式。

3. **【P0】算子原地改写输入（In-place Input Mutation）、批量 NZ 静默降级 `out_dtype` 与窄门控合并/按请求循环死锁**
   - **反例**：① CANN W4A8 `npu_grouped_matmul` 原地改写 >99% INT8 激活输入；② 加载期将 `w13_weight_scale` squeeze 为 2D 后直传要求 3D scale 的非融合 GMM；③ 批量 `FRACTAL_NZ` 矩阵乘请求 `out_dtype=float32` 时底层**静默返回 `BF16`**，或权重 16-align 填充为 `(272, 8192)` 导致写死 `shape[0]==260` 的融合核在 **83/84 层静默漏开**（`C33`）；④ 极窄单列 `shared_expert_gate [M, 2048]@[2048, 1]` 在 `M=8192` 触发 Split-K 归约失真，或把低维 BF16 控制门（`B/A`、`shared_gate`）混入大宽量化/合并投影（`C38/C48`）；⑤ 为抹平混批 1-ULP 差异用 Python `for` 循环按请求拆分含 EP 通信的 `layer.mlp`，在 `DP>1 + EP` 各卡请求数不等时立即引发 **HCCL `507014` 集合通信次数失配死锁**（`C38`）！
   - **红线**：W4A8 GMM 输入单次消费即销毁；底层包装必加 `assert out.dtype == expected_dtype`，融合核准入兼容 16-align 物理填充并核验 `msprof` 命中数；`N=1` BF16 门控用行独立 FP32 点积核且不与宽量化投影强拼；**严禁用按请求 Python 循环包裹含跨卡通信或大 GEMM 的模块**。

---

## 域 4：投机解码（MTP / DSpark）与混合状态契约（GDN / KDA / Mamba / QSA / PLE）

1. **【P0】Target 与 Draft 共享可变全局/模块级缓冲或相互覆盖配置**
   - **反例**：① NoPE 主模型（`mla_use_nope=True`）未跳过旋转，读取被同进程 RoPE Draft 原地改写的模块级 `_cos_mla`/`_sin_mla`，C4 批次切换下陷入 `"Fargo"` 死循环（注意：**跳过旋转绝不等于裁掉或清零 NoPE 模型学到的 64 维尾部投影！**）；② Draft 复用 Target `WeightsMapper` 误丢自带 `lm_head`；③ 未量化 BF16 Draft 继承主模型 `int8` `CacheConfig` 写崩 `161002`（被重试钩子伪装成 `Graph already captured`）；④ 复制独立草稿 `CacheConfig` 后，主模型上调 `block_size=1024/2048` 未同步给 MTP QSA 压缩索引层。
   - **红线**：画出 Target/Draft 所有共享 buffer 的读写者；嵌套 Config 保留顶层模型标记；Draft 独立管理 `lm_head`、`cache_dtype` 并在混合注意力 `block_size` 放大后同步主/压缩层规格。

2. **【P0】投机拒绝（`num_rejected > 0`）后 CPU `seq_lens_cpu` 与 GPU 有效长度失步**
   - **反例**：GPU kernel 已扣减拒绝数 `H = T - r` 并将新草稿 KV 写入 `[H, H+Q)`，但主机 `propose()` / `DCPManager` 读取尚未刷新的 `target_input_buffers.seq_lens_cpu`（仍为 `T`），算出 `history = T` 喂给**无掩码（`sparse_mode=0`）的 history FIA**，导致 Query 0 提前偷看到未来 Query 1 的 KV 且双重计入！
   - **红线**：投机草稿 metadata 必须使用扣减 `r` 后的真实有效长度，严禁在 `prepare_inputs` 刷新前读取陈旧 `seq_lens_cpu`；Ascend QSA 等需逐草稿步重建稀疏计划的层必须显式固定 `supports_draft_decode_metadata_update = False` 与 `supports_update_block_table = False`。

3. **【P0】跨层物理页槽位串用、共享池 `data_ptr()` 别名残留、高相关 Euler 求逆相消与非 64 对齐检查点失锁**
   - **反例**：① `StepMeta` 全局跨层共享串页（`C06`）；② vLLM 混合 KV 池中多个 GDN Attention Group **共享同一物理基址 `kv_cache[1].data_ptr()`**，Lazy Commit-in-Verify 按逻辑组名分建 `pending_acc` 表，导致物理 `block_id` 跨组释放重分配后残留 `pending_acc > 0` 把未初始化 `replay_cache` 提交为 `'!!!!'` NaN（`C40`）；③ GDN `ChunkWY` 用 BF16 4 阶 Euler 级数求 $(I+L)^{-1}$ 在真实长文共线 Key（$K_i == K_j, \beta \to 1$）下灾难性相消发散，或把 `activation='sigmoid'` 误写死为 `'silu'`（`C39`）；④ 混批（1 Decode + Chunked Prefill = `4095`）非 64 对齐终点致下一步检查点校验失败，或切 `--mamba-ssm-cache-dtype float32` 被框架静默将 `block_size` 翻倍（`C41`）；⑤ Hybrid 模型 Decode MTP Step 0 提前将激活从 `4B` 裁至 `B` 破坏跨步状态（`C48`）。
   - **红线**：混合池状态跟踪表**必须以物理 `(device, kv_cache[1].data_ptr())` 为唯一主键**并在 `prepare` 统一清零复槽；三角求逆采用纯 `PIPE_V` FP32 `32×32` 前代 + Cube Schur 补并动态读 `activation`；开启内部检查点时中间 chunk 跨度向下取整对齐 `64` 倍数。

---

## 域 5：昇腾特殊内存（Host UVA）、并行通信与 CUDA 迁移契约陷阱

1. **【P0】映射 Host 内存（UVA `aclrtHostRegisterV2`）使用多维广播高级索引**
   - **反例**：对 PLE `all_token_ids.gpu` 等 UVA 张量执行 `buf[row_idx, col_idx]`（如 `[B,1]` 与 `[B,2]` 隐式广播）。昇腾 A3 上 **AI CPU 硬件无法解引用映射 Host 内存**，多维广播使 `aclnnIndex` 静默回退 `IndexAiCpu`，返回 `ACL_SUCCESS` 却把结果全填成 `0xffffffff`（INT32 为 `-1`，FP32 为 `NaN`）！
   - **红线**：**凡涉及 Host UVA 映射张量，绝对禁止多维高级索引！**必须手动展平为一维线性偏移调用 `index_select`（强制走 `GatherV3AiCore`）；同时对 `aclrtHostRegisterV2` 的 `rc==107000` 仅在局部模块做 `MAPPED` 降级。

2. **【P0】对 Strided 量化 KV/Scale 页面视图用 Python 高级索引赋值**
   - **反例**：`cache_view[slots] = src` 在 NPU 上触发 `IndexPutV2` / `ViewCopy` **整页读-改-写**，并发 SDMA KV 传输时直接踩坏同页相邻槽位的 E8M0 K-scale，引发 `NaN` 与 `!!!!` 复读；或非满页 Mooncake Pull 后 Mamba 状态拷贝踩坏同块尾部 V-scale。
   - **红线**：带跨度的量化 KV/Scale 写入必须用 **stride-aware Triton kernel** 精确写目标字节，严禁用 Python 切片高级索引写并发缓存页。

3. **【P0】PP 跨步延迟引用可变缓冲 & `DP=1, TP>1` 漏判 Token 切分**
   - **反例**：① 非末级 PP Stage 延迟 `pp_size` 步执行 Mamba `align` 后处理时直接读全局 `input_block_tables`（早已被新批次覆写），把状态拷进错误请求块；② 写 `if dp_metadata is None: rows = topk_ids.shape[0]`，忽略了 `DP=1, TP>1` 下 `MC2/AllToAll` 已将 token 按 `1/tp_size` 切分，多读的行全是旧批次残留专家 ID。
   - **红线**：延迟后处理必须按退休批次快照映射重新 gather 块表；MoE token 行数必须按实际通信切分域（含 TP 内切分）计算。

4. **【P0】HiSparse 冷热分层块生命周期耦合、侧池硬编码槽上限截断与双 Die P2P `512B` 伪共享**
   - **反例**：① HiSparse 卸载主 KV 后立即回收共享 `1280`-token 调度块，原 QLI 仍按旧页表读压缩键导致 11/11 块串台；② 侧池尾页更新核留有 `if ((unsigned)slot > 32u) slot = 0;` 硬编码护栏，并发扩至 `C72/C80` 时第 `33..42` 槽索引被静默写进 `0` 号废槽（`C42`）；③ 同卡双 Die VMM P2P (`Lite-EP2`) 多同步标志共处同一 `512B` L2 Cacheline 引发跨 Die `dcci` 互相驱逐失锁，或空侧（`T0=0, T1=64`）提前退出释放图缓冲引发 `507011` 访存故障（`C44`）。
   - **红线**：压缩索引建常驻 `QLISidePool` 并凭全层镜像事件 + 带代次 ACK 整块回收调度块，`HOT_SLOTS / LIMIT / state_stride` 抽单一编译宏全栈联编；双 Die P2P 轮询标志强制 **`512B` L2 Cacheline 对齐隔离**并覆盖非对称 `T0=0` 双侧同步销毁。

5. **【P0】CUDA 迁移静默丢语义五连坑**
   - ① **丢弃非原地返回值**：Ascend `rotary_emb` 返回新 `(q, k)` 而非像 CUDA 原地改写，不接返回值等于没做 RoPE（`#20002`）；
   - ② **忽略构造标志**：`AscendApplyRotaryEmb` 接收 `is_neox_style=False`（ViT 交错旋转）却一律跑 `half` 模式（`#17825`）；
   - ③ **元组解包 `None` 覆盖独立 Gate**：先算好 `gate = g_proj(x)`，随后 `q, k, gate = preprocess(...)` 被未融合路径返回的 `None` 静默覆盖，整层丢失门控使 GPQA 暴跌至 `53%`（`#20104`），或量化共享专家快路径提前 `return` 漏乘 `expert_gate`（`#18894`）/ 融合 `o_proj` 后重复 `ReduceScatter`（`#19870`）；
   - ④ **`inplace=False` 未拷贝初态**：wrapper 分配 `scratch = torch.empty_like(initial_state)` 未 `.copy_()` 就传给底层 `inplace=True` 算子（`FLA recurrent_kda`）；
   - ⑤ **多后端 Fallback 静默吞数学参数**：不满足 V2 条件时静默回落 V1 并丢弃 `use_beta_sigmoid` / `use_qk_l2norm` / `epsilon` 而不报错。

---

## 域 6：采样归约（分片 ArgMax）与前端解析 / 分词协议

1. **【P1】自定义 / 分片采样平局决胜（Tie-breaking）、非贪心 `K'+1` 边界探针与 `int32 argsort` 回退 `AI_CPU`**
   - **红线**：① 贪心分片归约严格对齐 `NaN`、`+0.0 > -0.0` 与最小全局 `token_id` 决胜；② 非贪心（`Top-K/Top-P`）跨卡词表分片采样每卡必须传 **`K' + 1`（额外 1 个并列边界探针）**——一旦检出末位与第 `K'+1` 名同分并列可能漏词，双 rank 同步回退稠密路径；③ 局部候选按全局词表 ID 重排**严禁调 `torch.argsort(int32_ids)`**（静默回退 `AI_CPU`），利用 `vocab_size < 2^24` 改用 **FP32 承载精确整数词表 ID 排序**，且采样守卫白名单放行 `kv_transfer_params`（`C47`）。

2. **【P1】工具语法接管滞后、`ignore_eos` 流式死锁与定长 `preempt==0` 隐蔽回 P 重算截断**
   - **红线**：① 结构化语法约束必须在首个 `<tool_call>` 即刻接管；② 流式解析器在 `ignore_eos=True` 下不可一面剥离终止符字面量一面挂起 `TokenIDScanner`；③ PD 分离定长 `out=L` 压测逼近 KV 满载时，跨角色 **回 P 重算（`Recompute triggered`）** 不会计入常规 `preempt` 却会提前截断生成——门禁必须强制校验 `sum(tokens) == N * L` 且日志 `Recompute triggered == 0`（`C45`）。

---

## 域 7：硬件画像、异构混卡与 CI 门禁防呆

- **禁止硬编码单一 SKU 或混组异构核数卡**：严禁写 `soc == "Ascend910_9382"`（漏其余 A3 SKU）或 `not is_950()`，统一走 `HardwareCapability` 且与 `build_aclnn.sh` 编译目标对齐；严禁将 `9362`（20 核）与 `9382`（24 核）混组 EP/DP 或给硬编码 48 核分块的算子强传局部 40 核限制（漏算尾块致 `16.5%` 零值损坏）。
- **禁止隐式状态推断与 CI 假绿**：严禁用 `_exp_A_log is not None` 间接推断是否已执行融合 RMSNorm（必须保证每条路径每个输出**恰好归一化一次**）；严禁在 CI YAML 留存 `baseline: 0, threshold: 100`。

# ACLNN / TileLang 调优与算子↔引擎系统级协同加速指南

单算子提速只有在消除框架层调度气泡、布局转换风暴、多流碰撞与显存容量墙后，才能 100% 兑现为端到端 TTFT / TPOT 与并发上限收益。

---

## 1. 动手前必拦：三类“0.00% 收益”框架层伪优化

1. **图内 Python 逻辑缓存（ACLGraph / CUDAGraph Python Illusion）**：
   - 在已开启 `FULL_DECODE_ONLY` / 静态图捕获的 `nn.Module.forward` 内缓存 Python 属性、消除 `os.environ.get` 或简化 Python 分支，**仅在录图期执行 1 次，稳态回放执行 0 次（端到端收益恒为 `0.00%`）**。
   - **真正有效的系统切点**：① 图内减少设备 HBM 读写字节、消除 `Transpose/Pad/AsStrided` 胶水核、降低 Kernel Launch 数；② **图外每步必跑的 CPU 路径**（`model_runner`、`prepare_*_step`、元数据构造、`sampler`、detokenizer IPC）。
2. **已连续切片外包 `.contiguous()` 条件判断**：
   - 当 `x` 已连续时 PyTorch C++ `x.contiguous()` 直接 `return *this`，外包 `if not x.is_contiguous():` 不省任何设备耗时。
3. **未核实实际生效后端的死分支修改**：
   - 修改前必查运行态配置与 `msprof` `kernel_details.csv` 确认实际命中的算子后端（严防 84 层中 83 层因 16-align 权重 padding `272 != 260` 静默回退老路径）。

---

## 2. ACLNN / TileLang 布局连续性与分档调优技巧

### 2.1 `aclnnMatmulWeightNz` 非 16 对齐行数（如 `M=40`）补零消除 86.9% Scalar 停顿
- **触发条件**：Decode 图桶行数经 `SP/TP` 切分后落入 `16 < M < 256` 且 `M % 16 != 0`（典型如 `80 / SP2 = 40`，`40 % 16 == 8`），配大内积维 `K = 8192 / 10240`。
- **PMU 根因**：`aclnnMatmulWeightNz` 在 `M=40` 落入重型标量残尾循环，`aic_scalar_time` 高达 **`30.31 µs`**（占算子总耗时 `37.18 µs` 的 **`86.9%`**，而对齐的 `M=64` 仅 `20.90 µs`、`Scalar < 2.5 µs`）。
- **零拷贝修复**：令前置 RMSNorm/预处理核直接分配并输出 `[round_up(M, 16), K]`（尾部 `M..M_pad-1` 行置零），`MatMulWeightNz` 按 `M_pad=48` 满对齐执行，下游激活核仅消费前 `M` 行（全网 ~100 处调用每步追回 **`1.8~2.0 ms`**）。

### 2.2 保护 `BNSD` 头间连续性消灭 `AsStrided + 20×TransposeAiCore` 雪崩 + 满 `4096` 检查点
- **反例**：为导出 Prefix Cache 中间块状态，对 `[H, T, D]` 做时间切片 `t[:, start:end]` 分两次调 `aclnnChunkGatedDeltaRuleFwd`，并开启 `disable_recompute=True`。时间维切片直接破坏 `BNSD` 连续性，每层触发 3 次 `AsStrided` + **20 次 `TransposeAiCore`**（全窗高达 1,800 次转置！），且调度层把非末跳 chunk 强裁为 `3840` 使 `L=8000` 从 2 步裂变为 3 步前向。
- **最佳实践**：
  1. 保持单 Pass 原生 `layout="BNSD", disable_recompute=False, return_intermediate_states=True`，直接从 `h[:, offset // 64]` 提取检查点（`Transpose` 立降 `-80%`，`AsStrided/ConcatD` 归零，GDN 核时 **`-42.2%`**）；
  2. 非末跳 chunk 吃满 `4096 (64×64)` 导出 `3840` 检查点并保留 `4096` 末态续算；若混批混入 Decode 请求使 `num_new_tokens` 非 64 整数倍（如 `4095`），调度器将中间 chunk 向下取整至 `64` 倍数（`4032`）防止下一步检查点失锁（`L=8000` TTFT **`-19.5%~-30.1%`**）。

### 2.3 静态形状分档选路（小 Batch 多核 vs 大 Batch MIX）与连续分段门限
- **机理**：小 Batch（任务数远小于 24 AIC）下，单 MIX 核的跨核同步握手固定底噪（`~3.4 µs`）反超省下的 GM 读写；大 Batch 铺满核后 MIX 才显著胜出。
- **做法**：仅依据捕图期静态形状 `(HK_per_rank, B_rows)` 分档（严禁读设备标量破图）：如 A3 GDN Verify 在 `TP1 (HK=16)` `B<=8` 走三核（快 `21.6%~33.9%`）、`B>=9` 走 MIX（B64 快 `26.9%~28.3%`）；且所有行数快路径上限必须用**连续分段函数**并随并发扩容同步上调（防高并发 `T=208 > 192` 静默跌落慢核多耗 `2.45 ms/cyc`）。

### 2.4 TileLang 融合核非连续切片 `.contiguous()` 护栏与表驱动特化
- 从打包投影 `QKVZ`（步长 `8192`）切出尾部视图 `z`（宽 `3072`, stride `8192`）喂给 TileLang 融合核前，必须在 wrapper 入口执行 `if not z.is_contiguous(): z = z.contiguous()`（已连续输入零拷贝，彻底根治 `128K C128` 图回放跨行错读复读），并按 `(device, head_ratio, state_dtype, stride)` 显式表驱动绑定特化核（Compact 连续块严守 `<= 1024` 保 UB 预算）。

### 2.5 同源量化 `9856` 零拷贝联合投影跨步视图与精确形状门控 `FRACTAL_NZ`
- **同源输入并投 + 零拷贝跨步视图**：在纯 HBM Decode（`S42 == 0`）下，同层 `QKV+Gate (N=9216)` 与 `QLI (N=640)` 消费同一份 `(x_int8, x_scale)`。加载期合并权重与 scale 转 `FRACTAL_NZ`，运行期 **1 次 `QuantBatchMatmulV3` 直出 `[T, 9856]` BF16**，直接切出 `stride=9856` 的两个零拷贝跨步视图喂给支持跨距读取的下游核（投影缩时 **`23.5%~35.1%`**，`0 ULP`）。**硬边界**：`S42 == 1`（Host-UVA 冷热分层）**严禁合并**，必须保留 `N=640` 独立前置以驱动副流 `s38_resolve` 与主流 `N=9216` 重叠！
- **`FRACTAL_NZ` 精确 `T % 16 == 0` 形状门控**：将 BF16 ND 权重（如 `GDN out_proj [2048, 4096]`）转 Format 29 时，必须对原 ND 矩阵直接 `npu_format_cast(..., 29)`（先转置再转 NZ 会引入中点舍入差）；且当 `T % 16 == 8`（如 `T=56, 152`）时 `MatmulWeightNz` 会比 ND 稳定退化 `-3.3%~-3.7%`，**必须按 `T % 16 == 0` 精确门控选路**，对负边界零开销回退 ND。

---

## 3. 图内外引擎系统级协同四大杀手锏

### 3.1 步进热路径零同步气泡法则（消 `+5.04 ms/cyc` 设备空泡 & 清零 `AI_CPU`）
- **致命陷阱**：在 Decode 每步 Hook（如 `prepare_*_step`）中调用一次 `torch.tensor(cpu_list, device='npu')`，会在 Host 与 NPU 主流间插入隐式同步，满载下直接把整步 `idle_bubble` 从 `1.67 ms` 炸到 **`7.12 ms/cyc`（白丢 `+5.04 ms`）**！
- **标准范式**：
  1. **稳态 `0-op / 0-H2D` 快路径**：无状态跨代切换的常规 Verify 步不发任何 H2D；过渡步使用预分配 **16 槽 Pinned CPU/NPU Ring Buffer + `.copy_(non_blocking=True)`**；
  2. **跨层共享元数据步首单次构造**：在 `ForwardContext` 缓存首层 `F.pad(block_table)`、RoPE 索引与稀疏计划供全网 36~64 层复用（`PadV3 + MemSet` 减少 `90%`）；
  3. **采样与词表头清零 `AI_CPU`**：① Greedy 且无需 logprob 时绕过全词表 FP32 `softmax` 直调 `argmax`；`0 < max_k <= 1024` 时先 `topk` 再在 `[B, max_k]` 内算 `softmax+cumsum`（`4.51×`）；② 在昇腾上对词表候选 ID 重排**严禁调 `torch.argsort(int32_ids)`**（静默回退 `AI_CPU`），利用 `vocab_size < 2^24` 改用 **FP32 承载精确整数 ID 排序** + AscendC 16K 分块局部预筛，100% 留驻 AI Core。

### 3.2 `torch_npu` 32 槽流池模回绕防护与异构双流 AIV 配额解耦
- **32 槽回绕机理**：`c10_npu` 每设备流池固定 **`kStreamsPerPool = 32` 原子轮转**！若按层新建 `torch.npu.Stream()`（如 80 处模块），第 32 次分配必精确模回绕至主流槽 0（`side.npu_stream == main.npu_stream`）退化为单流串行，或撞上框架共享专家副流！
- **工程铁律**：
  1. 采用**每设备单例流管理器**维护 `main_stream_handle -> side_stream`，显式校验 `side.npu_stream != main.npu_stream`（冲突则继续从池中取异句柄流），仅分配单份乒乓暂存池；
  2. **主流 GEMM 优先连续入队**：先在主流连续下发 `GEMM_down → Act → GEMM_up`，趁 AIC 执行 `~95 µs` GEMM 窗口切副流下发带核内行偏移 `lo` 的下一块 `Norm(j+1)`；
  3. **主副流 AIV 配额解耦**：副流 `Norm` 限核 `WORKERS=36`（留 12 AIV 给主流），主流短核 `Act` 用细粒度非持久网格（副流未完先填 12 核，副流一完自动铺满 48 AIV，重叠率 **`99.7%`**）。

### 3.3 同物理卡双 Die Fabric VMM `Lite-EP2` 直通（释放 `+3.4 GiB/Die` HBM）
- 在 910C 单物理卡双硅片（2 Dies 片间高带宽 Fabric）部署 `EP=2` Decode 时，用纯 AIV（`dav-c220-vec`）基于跨 Die VMM 共享虚拟内存实现 `Lite-EP2`（量化推送→直方图→前缀和→分派→归约→残差）：
  - 跨 Die `dcci_line` 轮询同步标志用 `64-bit` 打包 `(seq << 16) | T_local`，**每个标志独占 `512B` L2 Cacheline 对齐隔离**（防缓存行伪共享颠簸），并支持非对称 `T0=0, T1=64` 空侧安全握手；
  - 绕开通用 `MC2` 后单层算通从 `84~135 µs` 压至 **`26~53 µs`（`2.5×~3.2×`）**，并解除 `HCCL_BUFFSIZE >= 592 MiB` 限制压至 **`64 MiB`**（配合 `HCCL_OP_EXPANSION_MODE=AIV`），每 Die 净释 **`+3.42 GiB`** HBM 转化为 128K KV 容量！

### 3.4 A3 设备直驱 Host-UVA (`MappedHostTensor`) + `QLI-before-QKV` 99.78% 双流隐藏
- 针对 128K 长文 Decode 算力富余但 HBM KV 撞墙场景（C8-HiSparse）：
  1. **冷热物理分层**：`QLI` 压缩索引（`128 B/tok`）100% 常驻独立 HBM `QLISidePool`（按代次 ACK 安全回收 `1280`-token 调度块）；主 C8 KV 冷页放 Host DRAM，启动期一次性调 `aclrtHostRegister(..., MAPPED)`（`_ACL_HAC_AIV=3`，HDK `>=26.1`）映射为 AIV 可直接 `DataCopy / tl.load` 的常驻 `host_device_ptr`（**0 CPU 参与、0 动态 `pin_memory`、100% 入 `NPUGraph`**）；
  2. **`QLI-before-QKV` 调序与 `24-AIV` 并发甜点**：将 `index_qk_proj → PrePrep → QLI → UVA Gather` 提前至异步副流与主流 `qkv_proj → PreWrite` 并行；跨 PCIe 离散 Gather 核保持 **`24 AIV`**（吃满 PCIe `24~32 GB/s` 延迟带宽积，切勿过度缩至 `16 AIV` 致耗时翻倍溢出窗口），实测 10 层冷块搬运隐藏率达 **`99.78%`**（`2,294 µs` 仅暴露 `5.1 µs`），2-Die `D128` 并发翻倍打穿 `C76~C80`。

### 3.5 MTP Prefill `8192→1` 末行瘦身与 RedRSI-Serve 三级免冷启热替换
- **MTP Prefill 瘦身**：分块 Prefill 非末块在 MTP 层写完缓存即早退；末块 MTP 注意力输出与 MoE FFN 仅切片每请求最后 1 个 token（`8192 → 1` 行）预测草稿，MTP Prefill 耗时立降 **`-75%`**（`35.2 → 8.0 ms`）。
- **免冷启极速迭代**：大权重服务（冷启 `>200s`）接入常驻控制面分级验证：① `operator_probe` 真权重驻留单核探针（`0.25s`）→ ② `hot_code` 图外 Python 热切（`0.013~0.055s`，注意类内用 `super(type(self), self)` 防 `exec` 闭包失效）与**同目录唯一版本化 `.so`** 跨进程原子换绑（`6.7~8.8ms`，防 `dlopen` 复用同名 SONAME 旧指针）→ ③ `gc.unfreeze()` 重绑 `speculator` 原地重捕 `ACLGraph`（`10.2s`，二次冷启注意隔离 `torch_compile_cache` 防主干与 MTP AOT 键冲突）。

### 3.6 昇腾 PyTorch-NPU (`PTA`) C++ 自定义核异步发射黄金三定律（防死锁与捕图插队）
在 `TASK_QUEUE_ENABLE=1` 默认开启下，编写接入 `torch_npu` 与 `ACLGraph` 的 C++ 自定义算子包装层必须同时遵守以下三条铁律（缺一不可）：
1. **纯裸指针 POD 闭包（根除 `GIL ↔ TaskQueue Mutex` AB-BA 死锁）**：
   - **严禁**在 `at_npu::native::OpCommand::SetCustomHandler` 的 lambda 中按值捕获 `at::Tensor`！否则后台队列线程执行完毕析构 `Tensor` 调 `THPVariable_clear` 会申请 Python `GIL`，而主线程持 `GIL` 进 `OpCommand::Run` 等待队列锁，高并发洪峰下直接永久挂死！
   - **规范写法**：在主线程提前提取裸指针/标量封装为 `PodArgs`（强制加 `static_assert(std::is_trivially_copyable_v<PodArgs>)`），并在主线程对所有张量调用 `c10_npu::NPUCachingAllocator::recordStream`。
2. **Eager 分支主线程取 `stream(false)` 入 `OpCommand`（保双流重叠与同流顺序）**：
   - 在调用主线程执行 `pod.stream = c10_npu::getCurrentNPUStream().stream(false)` 存入 POD（**严禁**在后台回调线程内取流，也**严禁**在 Eager 双流中调默认 `stream(true)` 同步刷空队列打断 `main || side` 双流重叠，曾白丢 `74 µs/处`），经 `OpCommand::SetCustomHandler([pod]() { ... })` 入队。
3. **`ACLGraph` 捕图分支直发前必调一次 `stream(true)` 排空主机队列（防“插队”读旧值）**：
   - 当 `c10_npu::currentStreamCaptureStatus() != CaptureStatus::None` 时绕过 `OpCommand` 直发捕获流，**在 `fn()` 发射前必须先调一行 `(void)c10_npu::getCurrentNPUStream().stream(true);`**！否则滞留在 PTA 主机队列的前序算子（如 `scatter / ReverseV2`）会晚于直发核入图，导致直发核“插队”读到尚未改写的旧权重（事后在 Python 侧查返回张量还看似全对，极具迷惑性！）；
   - 同时持久 Workspace 必须按 `(device_idx, stream_ptr)` 隔离，动态扩容淘汰的旧 Buffer 推入 `_RETIRED_WORKSPACES` 保活（防已捕获的旧小桶图回放时 Use-After-Free 写悬空地址），严禁在捕图块内惰性初始化缓存。

### 3.7 显式“禁止合并护栏”、`Lite-EP2` 发送侧前移直方图与汇合点尾部融合
- **先立“禁合护栏”**：动手融合前必须在实网时间线上标出已 `90%~100%` 异构跨流隐藏的算子对（如 MoE 副流 `SharedDown (AIC) || k_comb_reduce_push (AIV)`、`S42=1` 前置 `N=640` 索引投影驱动 `s38_resolve || N=9216`），**严禁跨流硬揉单核破坏并行度**，仅在双流汇合点之后单核吞并串行尾巴（如 `k_comb_sync_shared_gate_add` 吞并 `18 µs × 43 = 0.78 ms/步` 串行共享门控残差）。
- **`Lite-EP2` 发送侧前移直方图消屏障**：`dav-c220` 纯 AIV 核调硬件 `SyncAll<true>()` 易挂起，接收端无屏障扫全量 ID 又反慢 `+43%`；破局之道是在 `16-AIV` 发送核推送量化行的同时，直接把**本地与远端直方图前移写入跨 Die VMM 环槽末尾 `8 KiB`**，使 `32-AIV` 接收核在各自 UB 内独立算 128 元前缀，彻底消灭单核 `prefix<<<1>>>` 与设备内跨核屏障（整层 MoE `11 → 6` 核）。

### 3.8 全层 1-Launch `MegaGDN` + `86.2×` 按槽零拷贝桥接与 `PP1 MTP` 不对称末行旋转
- **交错大池按槽步长直读直写替代 `index_select`**：全层 `MegaGDN`（384 行滑窗 `CrossCoreFlag` 热 L2 流水，`7→1` 核省 `192 MiB/层` 落盘，核时 `-31%~-33%`）要求紧凑 `FP32` 状态，而生产常开交错大步长（如 `573,824` 元素/槽）`BF16 SSM-Cache`。**严禁**用 PyTorch `index_select / index_copy_` 桥接（会隐式物化跨步视图炸出 `14 核 / 1,787 µs/层` 吃光收益！），改用 2 颗按物理槽号与真实步长直读直写的轻量 Triton 核（非法负槽钳位安全地址 `0` + 写回用标量 `if` 整块跳过），耗时骤降至 **`22.4 µs/层`（提速 `86.2×`）**！
- **`PP1 MTP` 不对称末行裁剪与融合旋转**：针对 Prefill MTP 注意力 `T_kv=8064, T_q=1` 不对称形状漏走融合核退化为 71~84 颗碎核的问题，仅提取每请求采样末行计算 `Q / Gate / Indexer-Q`（Norm 提速 `9×`），并用 2 颗融合位置旋转核替代 18 颗逐元素 RoPE（单块净省 `-1.98 ms`）。

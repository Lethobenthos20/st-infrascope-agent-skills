---
name: ascend-operator-tuning
description: >-
  昇腾 NPU 大模型推理算子调优总纲、AscendC / TileLang / ACLNN 自定义与融合算子实现、以及算子↔引擎系统级协同加速技能。
  覆盖：(1) 调优前算法最小信息量审计、真冷 L2 (>=1.28GiB) 微基准与多核链路拆解；
  (2) AscendC 域级 Mega 算子架构、CATLASS-MSD 零拷贝四位直读 W4A4 Cube (P/D MSD-MegaMoE + 多核切 N 128KiB 突发 + +8TiB L2_CACHE_HINT)、MIX_AIC_1_2 单 Launch 异构预取与纯 AIV 序言 SyncAll<true>、dav-c220 SetSyncBaseAddr 与 dav-c220-vec 编译铁律、48-AIV 展平/步进 DMA/位掩码去重/代数消元 Sort32、ChunkWY 纯 PIPE_V 前代+Schur 补、全层 1-Launch MegaGDN + 按槽桥接、Lazy Commit-in-Verify、P/D 异构分治与余数拆尾；
  (3) TileLang / ACLNN 连续性保护（消除 MatMulWeightNz 非 16 对齐 Scalar 停顿、同源 9856 零拷贝并投与 BNSD 20×Transpose 雪崩）与静态形状门控选路；
  (4) 图内外系统协同（PTA C++ 异步发射黄金三定律、步进 0-op + Pinned Ring、32 槽流池防回绕、双 Die Lite-EP2 发送侧前移直方图消屏障、A3 设备直驱 Host-UVA 前缀和均分 107GB/s 双流隐藏、显式禁合护栏与 RedRSI 免冷启热替换）及 26 类真机负优化反例。
  纯 @triton.jit / @tla.jit 核内语法与 BiShengIR 调优联动 triton-ascend-optimize；已有 profiling 报告展示用 ascend-operator-analysis；精度门禁与排障用 ascend-precision-guard。
metadata:
  version: "0.2.1"
---

# 昇腾算子调优、AscendC/融合核实现与系统协同加速 (`ascend-operator-tuning`)

本技能浓缩自 `Qwen-4`（Wave 1~13 全栈域级 Mega 算子、`CATLASS-MSD` 四位直读双引擎与 HiSparse 百并发冲顶）、`Qwen-3.8-Next`（RecoverSSM MIX 单核收敛 / QSA / GBSA）、`Kimi-K3 / K3.1`（MLA / MoE / DCP）及 `RedRSI-Serve` 550+ 轮实测迭代经验，将**「算子瓶颈定性 → 核实现与融合边界设计 → 图内外系统协同 → 真机防伪验收」**固化为可执行规约。

## 场景路由（按需选读，避免一次性全量加载）

| 优化场景与当前诉求 | 必读参考页 | 辅助预检 / 协同工具 |
|---|---|---|
| **1. AscendC 自定义核 / 域级 Mega 融合算子开发与调优**<br>（`MIX_AIC_1_2`、`dav-c220-vec`、状态递推/提交、稀疏准备核、ChunkWY、P/D 稀疏注意力） | [AscendC 与域级 Mega 核实战指南](references/ascendc-and-mega-kernels.md) | `python <skill>/scripts/check_tiling_cliff.py --help`（分核波次悬崖 / UB 双缓冲 / L2 驱逐预检） |
| **2. ACLNN / TileLang / PyTorch 融合与引擎↔算子协同加速**<br>（`MatMulWeightNz` Scalar 停顿、`BNSD` 零转置、步进 `0-op` 消空泡、32 槽流池、双 Die `Lite-EP2`、Host-UVA 双流隐藏、免冷启热切） | [ACLNN/TileLang 与引擎系统协同指南](references/aclnn-tilelang-and-engine-codesign.md) | 联动 `ascend-operator-efficiency-analysis` 核算 MFU/MBU |
| **3. 方案评审防坑 / 算子改完不快反慢诊断**<br>（核查波次悬崖、跨 `Split-K` 硬揉单核、大 UB 机械拼核、同资源双流撞车、热 L2 幻觉、强行 Cube 化） | [26 类真机负优化与受阻反例集](references/anti-patterns-and-counterexamples.md) | 同上 `check_tiling_cliff.py` |
| **4. Triton-Ascend (`@triton.jit`) / TLA (`@tla.jit`) 专项实现** | 转交 / 联合 `triton-ascend-optimize`（含 BiShengIR `vrec`、无掩码 2D DMA、`bypass_dcache=False`） | `triton-ascend-optimize/scripts/compare.py` |

---

## 算子调优五条前置铁律（动手改代码前必查）

1. **先审计“算法不可约最小工作量”，不把高 MFU/MBU 当终点**：
   - 单核 `MBU = 75%` 或 `Cube MFU = 75%` 仅说明硬件在高效执行当前指令，**绝不代表没有 `2×~4×` 优化空间**（典型如：4 次 LM Head 重读 `1.02 GB` 词表 → 词表分片+W8 草稿头；MTP 独立 Commit 每步读写 `2.5 GiB` 状态 → Lazy Commit-in-Verify 直接归零 `0.000 ms`；Prefill MTP 算满 8192 行 → 非末块早退 + 末块 `8192→1` 行切片省 `75%`）。
2. **先拦截三类“0.00% 零收益幻觉”**：
   - **图内 Python 缓存幻觉**：在被 `ACLGraph / CUDAGraph` 捕获的 `forward` 内缓存 Python 属性、去 `os.environ` 或省 Python `if`，仅在捕获期跑 1 次，稳态回放收益恒为 **`0.00%`**；图外步进准备（`model_runner` / `prepare_*` / `sampler`）消灭 `.item()/.cpu()` 与 `torch.tensor(..., device='npu')` 才能真省 `1.8~5.0 ms/step`。
   - **已连续切片 `.contiguous()` 守卫幻觉**：当张量本身已连续时 C++ `contiguous()` 是 `O(1)` 零拷贝空操作，外包 `if` 不省任何设备周期（反之非连续切片直传未支持跨距的融合核会引发跨行错读）。
   - **次要环节盲目重写幻觉**：动手写大核前必须在**同卡真冷 L2**下拆出既有链路每一段的真实微秒数（曾因误以为 `materialize_prepared_pages` 是大头重写 `P-QSA V15`，实测其仅 `256~643 µs` 而前端碎核链占 `5,285 µs`，新核反慢于原生 `GBSA`）。
3. **微基准必须冲刷 `192 MiB L2` 并模拟多层排队，拒绝孤立热 L2 定胜负**：
   - 原地循环 20 次会让权重/KV 热驻 `192 MiB L2`（曾造成 BF16 快于 INT8-C8、`CONTIG`/FIFO 快于 `ORD0`/LIFO 的反向误判）；
   - 必须在计时窗外用 **`>= 1.28 GiB` 缓冲池轮换冲刷 L2**，分列 `first_call_us`（冷 HBM）与 `p50_us`（热片上），工作集 `> L2` 的多核流水必须跑 **8 层连续排队基准**，稀疏注意力必须回放**真实模型选集轨迹**（真实 8 行并集 `U=1587~2173` vs 合成 `514`）。
4. **分核对齐真实主力 Batch 与硬件物理核数，严防“波次悬崖”与“异构同抢”**：
   - 提交前用 `check_tiling_cliff.py` 核算任务块数 `blocks` 与物理核数（如 A3 单 Die **24 AIC / 48 AIV**）：当基线恰为 `24` 整数倍（如 `N=3072=24×128`）时，严禁拼入小尾巴（如 `+16→3088`）跌入第 25 块“1 核干活 23 核空等”的波次悬崖；
   - **双流重叠仅用于异构互补资源**（如 `AIC GEMM || AIV Norm/PCIe Host-UVA Gather`），严禁让两个同吃满 HBM 带宽或同抢 48 AIV 的重算子（如 `gdn_mega_commit` 与 `Draft 0`）异步并发撞车。
5. **先过 `ascend-precision-guard` L0/L1 门禁，再采信 `timing_only` + `ServerSteady` 双口径收益**：
   - 每次改动必过独立真值（对齐真实两级舍入 `FP64→FP32→BF16/INT8`）与 **30 轮 `NaN` 投毒 `NPUGraph` 跨桶 `A→B→A` 回放**，并核验 `msprof` 真实命中次数 `> 0` 与 `Stream ID`；
   - 正式性能严禁读取开了 `msprof` 轮的客户端 TTFT/吞吐（同步落盘冻结进程 `5.6~8s` 会污染 TTFT `8.8×`），必须分列 **`timing_only` 客户端 `stable_stage`** 与**服务端 Prometheus `generation_tokens_total` 稳态斜率（`ServerSteady`）**。

---

## 快速症状 → 优化处方速查表

| 观测到的硬件 / 时间线症状 | 首选高收益处方 | 详见章节 |
|---|---|---|
| 每步数百个 `<10 µs` 碎核（Split/Norm/RoPE/Quant/Pack/Union）导致发射税高达数毫秒 | 按大 GEMM/通信自然边界收敛 **48-AIV / `MIX_AIC_1_2` 域级 Mega 算子**（寄存器直通 + 步进 DMA + UB 位掩码去重，实测 `13×~25×`） | `ascendc-and-mega-kernels.md` §1, §4 |
| `aclnnMatmulWeightNz` 在 `M=40` (`SP2/TP`) 等非 16 倍数行下 `aic_scalar_time` 占 **86%+** | 前置归一化核零拷贝直接写出 `round_up(M, 16)` 补零行，下游激活核只读前 `M` 行（单核 `37→20 µs`） | `aclnn-tilelang-and-engine-codesign.md` §2.1 |
| 线性注意力 / Mamba / GDN Prefill 冒出成百上千次 `AsStrided + TransposeAiCore` | 禁止对 `[H, T, D]` 做时间切片 `t[:, s:e]` 破坏 `BNSD` 连续性；改单 Pass 原生 `BNSD + return_intermediate_states`（省 `42%`） | `aclnn-tilelang-and-engine-codesign.md` §2.2 |
| `PMU MTE2%` 骤降但算子总 `Duration` 翻倍，`Scalar` 飙升至百微秒 | 循环内存在 GM 标量取址（`gm.GetValue` 或 TLA `bypass_dcache=True` `LD_DEV`）→ 一次性 `DataCopy` 元数据入 UB / `bypass_dcache=False` | `ascendc-and-mega-kernels.md` §3 |
| MTP Decode 状态 `Commit` 每步搬运数 GiB HBM，放异步副流反把 `Draft 0` 撞慢 `3×` | 先回主默认流同步执行止损，终极方案实施 **Lazy Commit-in-Verify** 序言融合（独立 Commit 彻底归 `0.000 ms`，注意混合池按 `data_ptr()` 建表） | `ascendc-and-mega-kernels.md` §6 |
| `FULL_DECODE_ONLY` 图模式下 `idle_bubble` 高达 `5~7 ms/cyc` 或偶现 `AicpuKernel` | 清零步进 Hook 内 `torch.tensor(..., device='npu')`（稳态 `0-op` + 16 槽 Pinned Ring `non_blocking`），词表采样用 FP32 精确整数排序/局部预筛清零 `AI_CPU` | `aclnn-tilelang-and-engine-codesign.md` §3.1 |
| 多层双流优化到第 32 层/第 32 次分配突然失效退化为单流串行 | `c10_npu` 流池固定 `32` 槽轮转模回绕（`side == main`）→ 改每设备单例流映射并显式校验 `side.npu_stream != main.npu_stream` | `aclnn-tilelang-and-engine-codesign.md` §3.2 |
| 单物理卡双 Die `EP=2` Decode 被 `MC2` 延迟与 `592 MiB+` `HCCL_BUFFSIZE` 卡死并发 | 自研纯 AIV 跨 Die Fabric VMM **`Lite-EP2`**（512B L2 Cacheline 标志隔离），`HCCL_BUFFSIZE` 压至 `64 MiB` 释放 `+3.4 GiB/Die` KV | `aclnn-tilelang-and-engine-codesign.md` §3.3 |
| 128K 长文 Decode 算力富余（`<16ms`）但 HBM KV 撞墙卡死并发 | QLI 压缩键常驻 HBM + 冷 KV 放 `aclrtHostRegister(MAPPED)` **A3 设备直驱 Host-UVA** + `QLI-before-QKV` `24-AIV` 前缀和均分（`107 GB/s`，重叠率 `92%~99.78%`） | `aclnn-tilelang-and-engine-codesign.md` §3.4 |
| W4A8 / INT4 MoE 路由专家被 AIV 二级解包 L2 中转墙 (`669 GB/s`) 或 125 专家尾波卡死 | `alias_nz_storage` 零拷贝直读 Format 29 `int4b_t` + `CATLASS-MSD` `16×hi+lo+8` 调原生 **`W4A4` Cube**；D 侧多核切 N (`S1=2,S2=4`) + `128KiB` 突发 + `.ascend.meta` `+8TiB L2_CACHE_HINT` | `ascendc-and-mega-kernels.md` §9 |
| 自定义 C++ 核在高并发下偶发 `GIL ↔ TaskQueue` 死锁，或 `ACLGraph` 捕图期直发核插队读旧权重 | 遵循 **PTA 异步发射黄金三定律**：纯裸指针 POD `is_trivially_copyable` + Eager 主线程 `stream(false)` 进 `OpCommand` + 捕图分支 `fn()` 前必调 `stream(true)` 排空主机队列 | `aclnn-tilelang-and-engine-codesign.md` §3.6 |

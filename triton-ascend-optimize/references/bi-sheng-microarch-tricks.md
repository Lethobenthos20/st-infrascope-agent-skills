# BiShengIR 微架构破壁技巧与 Triton-Ascend / TLA 编译高危禁区

本页汇总 `Qwen-4`（Wave 1~13）与 `Qwen-3.8-Next`（S12 TA/TLA 双轨与 PR #25282 单核收敛）在 Atlas A3 (`910_93`, 单 Die 24 AIC / 48 AIV, `192 KiB` UB, `192 MiB` L2) 与 A5 (`950DT`, `216 KiB` UB) 上验证的高杠杆微架构技巧及静默错算/暴退禁区。

---

## 一、10 大高收益 TA / TLA 微架构实现技巧

### 1. 移除黑盒标量 `tl.load(ONE)`，字面量 `1.0` 解锁硬件 `vrec / hfusion.sigmoid` 破 `PIPE_V` 墙
- **痛点**：为凑旧 C++ 算子逐 bit 一致而从 GM `one = tl.load(ONE)` 计算 `one / (1.0 + tl.exp(-w))`，`tl.load` 对 BiShengIR 是不透明运行期值，阻断代数匹配，被迫降级为慢速多拍迭代除法 `vdiv`（每 `64-FP32` tile 约 `18.5` 拍）卡死 `PIPE_V`。
- **写法**：直接写字面量 `1.0 / (1.0 + tl.exp(-w.to(tl.float32)))` 或 `tl.sigmoid(w.to(tl.float32))`（配合 `--enable-optimized-metaop=True`），解锁单/双拍硬件倒数 `vrec`（对拍 FP64 `99.995%` 0-ULP、`100% <= 1 BF16 ULP`，实测 HC `M=8192` 单核 **`-12.4%`**，整网 P16K **`+13.08%`**）。
- **反例警示**：严禁为省除法手写 4 通道 Montgomery 批量通分求逆（驻留 4 路 FP32 挤爆 UB 反慢 `+35%~+38%`）或高阶 Padé 连分式（串行 `vfma` 过载反慢 `+173.5%`）。

### 2. 剥离满块无掩码（`0-mask / 0-tl.where`）主循环，解锁 `1.25 TB/s` 硬件 2D 宽突发 DMA
- **痛点**：在二维块循环中全程携带行谓词 `mask=rmask`，常使 BiShengIR 将块搬运降级为逐行谓词标量循环，实测带宽卡在 `~640 GB/s`（约 51% 屋顶）。
- **写法**：将循环拆为 `for mb in range(M // BM):` **满块无 `mask` 主循环**（`tl.load / tl.store` 不传 `mask`，算术中不包越界 `tl.where`，列块 `BN>=128` 保 `256B` 突发）+ 末尾 `if M % BM != 0:` 独立带 `mask` 尾块分支（尾块 `tl.exp` 仍须包 `tl.where(valid, ..., 0.0)` 防 NaN）。
- **收益**：直接生成硬件 2D DMA `copy_gm_to_ubuf`，带宽跃升至 **`1.18~1.25 TB/s`（95%+ 屋顶）**，`reduce8` 提速 `1.36×~2.49×`，`act21` 从 `41.5 → <15 µs`。

### 3. 单步存活 UB 压入 `<= 50% UB_MAX`（A3 `<= 96 KiB`）激活硬件 `multibuffer=True` + `tl.static_range` 跨 TP 防爆
- **机理**：BiShengIR 只有在**单步存活 UB 严格 `<= 96 KiB`**（A3 物理 `192 KiB` 的一半；A5 为 `<= 108 KiB`）时才能分配物理 ping-pong 双缓冲地址重叠 `MTE2 || PIPE_V || MTE3`。
- **写法**：① 缩窄单步驻留通道（如 `4×2048 → 2×2048` 保 `8 KiB` 满突发，单步 UB 从 `168 → 64 KiB`），把清零常驻 `zeros` 移出热循环；② 面对 `TP=4 (WIDTH=2048)` 切 `TP=1 (WIDTH=8192)` 的变宽核，严禁写死 `tl.arange(0, WIDTH)`，统一用 `tl.static_range(0, WIDTH, BLOCK_W=2048)` 静态分块根除跨 TP UB 溢出。

### 4. 非对称单 K 块 CV-MIX 融合 + L1 权重外提常驻 + `sync_block_wait` 前背靠背预取与早释槽位
- **架构**：前序大 `K=8192` GEMM 保持原生高 MFU `FRACTAL_NZ` 矩阵乘（避免手写 64 步 K 循环关双缓冲失速），仅对后序窄 `K=256, N=8192` + 多通道门控实施 `cann.extension` CV-MIX 融合，直接省去 `268 MB` 中间张量 HBM 往返：
  1. 离线交错预排权重，将 `256 KiB` 窄投影权重外提常驻 `L1`；
  2. AIC 单次 `tl.dot`（零 K 循环）经 Fixpipe 写 `6 MiB` L2 双槽环；
  3. 配对 AIV 在 `sync_block_wait("vector", "cube", flag)` **之前**背靠背发起全部输入通道的 `MTE2` 预取与 Cube 并行，读完共享槽立即在 `PIPE_MTE2 → PIPE_FIX` 发回执早释槽位，逐通道转 FP32 控 UB。

### 5. 多层排队 L2 防自驱逐（`CHUNK=1024` 2 槽紧退休 + 交错 `ORD0` / LIFO 逆序消费）
- **痛点**：当多层/双流总活跃集（如 `288~394 MiB`）大于 A3 `192 MiB` L2 时，单核热 L2 微基准胜出的连续条带 `CONTIG` 或正序 FIFO 在 8 层排队中反慢 `+25~39 µs`（先读冷头把刚写完的热尾冲出 L2）。
- **写法**：双流分块用 `CHUNK=1024`（2 槽 `retire=j-1` 紧退休，驻留 `<50 MiB` 锁死 L2），`N > 8192` 外层按 `8192` 宏窗口原地复用同一 L2 Arena；条带分配采用交错 `ORD0` 或单链逆序 LIFO 优先消费热尾（`P16K` 耗时 **`-42.9%`**）。

### 6. MTE3 `32B` Cacheline 对齐消伪共享 + 1D Gather 替代 3D `reshape+sum` 归约
- 窄列写出（如 `[M, 4]` BF16 每行仅 `8B`）跨核写同一 `32B` Cacheline 会触发 MTE3 伪共享冲突，按 `BM=4` 行（`4×8B=32B` 精确对齐）+ 列维 `2×128` 2D 网格即可唤醒满 48 AIV；
- 中小维度归约用 **1D 偏移直接 Gather 相加**替代 `(BM, 4, 4)` `reshape + tl.sum`（规避 TA 高开销 UB 归约序列，激活核从 `52.8 → 11 µs`）。

### 7. `tl.extra.cann.extension.sort` 稀疏块升序重排恢复顺序预取
- 在块稀疏注意力（GBSA / QSA）索引准备核中，将 Top-K 稀疏块 ID 编码为单调正 FP32 bit pattern，调 `tl.extra.cann.extension.sort`（仅耗 `~0.5 µs`）升序重排，使主核从 128K 随机跳读变为相邻页顺序读取（单核 `aic_mte2` `426 → 278 µs`，15 层每步净省 **`1.95 ms`**）。

### 8. TLA 三板斧：`bypass_dcache=False` 标量缓存 + A3 `InsertFixpipe` 绕行 + 双 `nd2nz` 直拼 L1
1. **必设 `bypass_dcache=False`**：TLA `tla.load_scalar(view)` 默认 `bypass_dcache=True` 生成 `LD_DEV.b32` 绕过标量 DCache 直访 GM，令 `Scalar` 从 `5.9` 暴涨至 `113.2 µs`（同时造成 PMU `MTE2%` 从 `97%` 假性跌至 `39.6%`！）；显式传 `bypass_dcache=False` 生成 `LD.b32`，B64 10 层立省 **`523.4 µs`（消除 82.9% 退化）**！
2. **A3 编译崩溃绕行**：A3 上显式 memref 输出的 TLA Cube 核若遇 `InsertFixpipe` `SIGSEGV`，传入 `npuir_extra_options=["--disable-hivm-tensor-compile=true"]`（源码编 wheel 用 `ld.bfd` 替代极慢的 `ld.lld`）。
3. **双 `nd2nz` 直装同一 L1 NZ 缓冲**：从大步长 QKV 用两次 `nd2nz` 将 K(`0..3` 行)、Q(`4..7` 行) 直接拼入同一 L1 NZ 块同时喂给两次 `mmadL1`，并用 8 行有效 Fixpipe 写回省去 `40 MiB` Pack 工作区往返。

### 9. 超大跨步交错状态池“按槽步长直读直写” + 非法负槽标量 `if` 整块跳过（提速 `86.2×`）
- **痛点**：对生产交错大步长（如 `573,824` 元素/槽）`BF16 SSM-Cache` 调用 PyTorch `index_select / index_copy_` 做紧凑 FP32 桥接，会隐式物化整池跨步视图，每层炸出 `14` 颗碎核（`1,786.7 µs/层`）吃光大核融合收益！
- **写法**：用 2 颗极轻 Triton 核直接按 `slot_id * pool_stride` 寻址只搬有效历史行与活跃状态（骤降至 **`22.4 µs/层`，提速 `86.2×`**）；**安全护栏**：读取前必须先判 `valid = (slot >= 0) & (slot < num_slots)` 并将地址槽号钳位 `safe_slot = tl.where(valid, slot, 0)`（防有符号 64 位负槽越界寻址），**写回侧用标量 `if valid:` 整块跳过非法槽**（实测标量分支 `22.39 µs` 比向量掩码 `25.54 µs` 更快且零越界）。

### 10. 跨步词表卷积半行连续突发重构（`4.13×`）与波次缩减网格单 MIX 核收敛
- **消除跨步碎读**：当词表/PLE 卷积出现 `PMU AIV MTE2 = 96.6%` 但逻辑 MBU 仅 `12.8%` 时，改为按 `4096` 通道半行连续突发读取、仅边界行单独查历史状态并预转置权重，实测 `T=8064` 核时 **`4,760.7 → 1,153.0 µs（4.13×，MBU 升至 52.6%）`**。
- **波次缩减网格与无 Triton CPU 导入保护**：在 `RecoverSSM / GDN Verify` 融合 MIX 单核中，采用波次缩减网格 **`grid = ceil(J / ceil(J / 24))`** 均衡覆盖 `B=1..32+`（净删 388 行冗余三核分支，冷启 JIT 变体减半 `6→3`）；注意在纯 Python/CPU UT 无 Triton 环境下读取 `tl.constexpr` 默认值须加 `getattr(c, "value", c)` 兼容保护防 `AttributeError`。

---

## 二、六大编译 / 运行高危禁区与无卡 MLIR 离线审计法

1. **【P0 静默全错】显式 `scope(core_mode="cube")` 内严禁混入 `insert_slice / tl.join`**
   - **现象**：编译与上卡运行 **0 报错**，无残留 `NaN`，但 `tl.dot` 输出全为 `0` 或 `10^-37` 垃圾值（`49,152/49,152` 全错）！
   - **机理**：`insert_slice / join` 依赖 Vector IR；`SplitMixKernel` Pass 拆分前 MLIR 有 `3 写 3 读` workspace 依赖，拆分后 **AIV/AIC 两侧全部 `hivm.hir.store` 被编译器静默丢弃（变成 `0 写 3 读`）**！
   - **铁律**：显式 `cube` scope 内只许固定步长直读与 `tl.dot`（拼接交由上游/独立 AIV 核或 TLA 双 `nd2nz`）；遇到诡异零值时，在无卡环境导出 `.ttadapter` 用 `bishengir-compile` 审计 `SplitMixKernel` 前后 `before.mlir` / `after.mlir` 的 workspace `store == load` 守恒。
2. **【P0 静默脏片】Triton AIV 2D 动态循环偏移 `insert_slice` 重复片污染**
   - 按行循环 16 片用二维动态 `insert_slice` 拼回行缓冲时，第 `4..14` 片曾静默写出重复切片数据（且因量化 `scale` 相等险些漏检！）。**动态分片写回必须同时逐字节核对量化码与 scale，并覆盖多片非对称输入**。
3. **【P0 34.9× 雪崩】严禁用 `tl.split` 拆解多步打包向量**
   - 四步打包向量化后用 `tl.split` 取单步向量会使 B64 耗时从 `1,607 µs` 雪崩至 **`56,048 µs`（退化 `34.9×`）**；TLA `scope.vector()` 内亦不可混写普通 Triton 广播（触发 `tt.splat` 编译失败）。
4. **【P0 图回放半块污染与 A3 动态流水禁区】**
   - 禁止在 A3 单核混编 `tl.dot(int8)`（含 1 字节 `tl.trans` L0B `zN` 分形错位）与 AIV Softmax（`NPUGraph.replay()` 50% 元素不一致），且严禁在 A3 (`910_93`) 开启仅 A5 (`91095`) 支持的 `enable_dynamic_cv_pipeline=True`。
5. **【P1 轻量任务跨核握手税】**
   - 单任务仅数步向量递推（如 4 步 GDN Verify）时，严禁在 TA 中模仿细粒度每任务 `sync_block_set/wait` 双槽或 `parallel` 绑定（AIV `Scalar` 暴涨 `4×~6×`，总耗时反慢 `+26%~+180%`）；小 Batch 走无握手/波次缩减网格路径，大 Batch 重度合核优先走原生 AscendC。
6. **【P1 核内 `extract_slice / insert_slice` 隐式 `UB → GM` 溢出致 `mte3` 暴涨 `10.3×`】**
   - 在纯向量融合核内使用 `extract_slice / insert_slice` 子切片读写时，BiShengIR 常触发隐式 `UB → GM` 临时溢出搬运，令 `aiv_mte3` 暴涨 `10.3×`；改写为 **1D 线性偏移直接读写（无子切片原语）** 后核时立快 **`4.7×`**。

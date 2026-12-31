# ascend-operator-tuning 版本记录

## 0.2.1 · 2026-12-29

### 变更动机

复盘 `MIX_AIC_1_2` 单行专家空子核（`my_rows == 0`）跨轮漂移的底层硬件机理，纠偏以 `PipeBarrier<PIPE_ALL>()` 刹停全流水的重锤兜底写法，明确单缓冲生产/消费同域门控与 `PIPE_ALL` 严格禁区。

### 修改点

- 修订 `references/ascendc-and-mega-kernels.md` §11.2：阐明单缓冲 `DataCopy` 置于 `if (my_rows > 0)` 分支外引发的多通道 `PIPE_MTE2` 同址 WAW 乱序落盘机理；确立首选将单缓冲预取移入有效行分支同域门控（零 Barrier 且消除空核废 DMA 抢带宽）、次选定向 `PipeBarrier<PIPE_MTE2>()`、并将 `PipeBarrier<PIPE_ALL>()` 严格限定于排障二分探针或核退出边界。

### 影响与兼容性

无 CLI 变更，避免开发者在循环流水核内误用 `PipeBarrier<PIPE_ALL>()` 破坏多级异构重叠。

### 验证

通过 `test_check_tiling_cliff.py` 全套单测与 `skillctl.py validate --release`。

## 0.2.0 · 2026-12-29

### 变更动机

将 Qwen-4 Wave 9 ~ Wave 13 全栈极致性能冲顶（`CATLASS-MSD` 四位直读双引擎、双 Die `Lite-EP2` 发送侧直方图消屏障、全层 `MegaGDN` 按槽桥接、`MIX` 纯 AIV 序言解绑、稀疏注意力滑窗/全精度打分/位图页段/冷页前缀和均分、PTA C++ 异步发射防死锁与防捕图插队）中验证的 9 大微架构突破与 10 类新证伪负优化反例完整沉淀入库。

### 修改点

- 升级 `SKILL.md`、`references/ascendc-and-mega-kernels.md` 与 `references/aclnn-tilelang-and-engine-codesign.md`：
  - 新增 `CATLASS-MSD` `alias_nz_storage` 零拷贝直读 Format 29 `int4b_t` 调原生 `W4A4` Cube（Prefill `12→1` `1.64×`；Decode 多核切 N + `128 KiB` 线性突发 + 编译期 `.ascend.meta` 激活 `+8 TiB L2_CACHE_HINT` 缩时 `11.4%~19.8%`）。
  - 新增 MoE 路由分母恒等消去三级 `PIPE_V Sort32`（`6.59×`）、单次预量化 `DataCopyPad` 4B 散写（`2.41×`）、`Lite-EP2` 发送侧前移直方图消屏障与双流汇合点尾部融合（显式“禁合护栏”原则）。
  - 新增 `MIX_AIC_1_2` 纯 AIV 序言 `SyncAll<true>()` 解绑 AIC 预取（`1.99×`）、`CrossCoreWaitFlag` 空行子核 `PipeBarrier<PIPE_ALL>()` 跨轮防漂移、`CAST_RINT` 精确 RNE 舍入、`Mega-P-QSA G=8` 2048 块滑窗续载、`Mega-P-QLI V7d Fixpipe INT32→FP32` 100% 召回、`G=4` 形状门控位图页段（`4.6×`）、`Host-UVA` 冷页前缀和均分（`107 GB/s`）、同源 `9856` 零拷贝并投与全层 `MegaGDN` `86.2×` 按槽步长直读直写桥接。
  - 固化 **昇腾 PTA C++ 异步发射黄金三定律**（纯裸指针 POD 防 `GIL ↔ TaskQueue` 死锁 + Eager `stream(false)` 入 `OpCommand` + `ACLGraph` 捕图直发前 `stream(true)` 排空防插队乱序）。
- `references/anti-patterns-and-counterexamples.md` 从 **16 类扩充至 26 类**（涵盖跨 `Split-K` 揉单核、双大 UB AIV 核机械串联、列切分 MIX 尾塞整行量化、P 全层 `MegaGDN` 盲搬 D 侧、`1-AIC=1-Expert` 尾波、动态裁空专家、形状敏感核无门控全开、Eager 双流裸调 `stream()` 等）。
- 增强 `scripts/check_tiling_cliff.py` 与单测：新增显式 UB `>176 KiB` 踩编译器顶部保留栈预警（`UB_COMPILER_STACK_RESERVE_RISK`）及多波次轮数不均跨核同步死锁拦截（`UNEVEN_WAVE_CROSS_CORE_SYNC_DEADLOCK`）。

### 影响与兼容性

完全向后兼容既有 CLI 参数（新增可选 `--cross-core-sync`），零第三方依赖。

### 验证

通过 `test_check_tiling_cliff.py` 5 项单测与 `skillctl.py validate --release`。

## 0.1.0 · 2026-12-26

### 变更动机

系统沉淀近期在大模型推理算子调优、AscendC 域级 Mega 融合核、TileLang / ACLNN 连续性优化、图内外系统协同（步进零同步、32 槽流池、同卡双 Die Fabric Lite-EP2、A3 设备直驱 Host-UVA 双流隐藏、免冷启热切）中的实战技巧与 16 类真机负优化反例，填补跨语言算子调优与系统协同技能缺口。

### 修改点

- 新建 `ascend-operator-tuning` 入口 `SKILL.md`，确立调优前五条铁律、快速症状处方表及与 `triton-ascend-optimize`、`ascend-operator-analysis`、`ascend-operator-efficiency-analysis`、`ascend-precision-guard` 的正交路由。
- 新增 `references/ascendc-and-mega-kernels.md`、`references/aclnn-tilelang-and-engine-codesign.md`、`references/anti-patterns-and-counterexamples.md`。
- 新增零依赖分核波次悬崖、NZ 非 16 对齐 Scalar 停顿、UB 半容量双缓冲预算与 L2 自驱逐预检工具 `scripts/check_tiling_cliff.py` 及单测 `scripts/test_check_tiling_cliff.py`。

### 影响与兼容性

独立新增技能，零第三方依赖，兼容 Python 3.10+。不自动重启服务或修改线上部署。

### 验证

通过 `test_check_tiling_cliff.py` 4 项典型悬崖/对齐/UB/L2 回归单测与 `skillctl.py validate` 目录契约校验。

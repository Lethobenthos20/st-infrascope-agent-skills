# Qwen4 实验中的可迁移经验

历史案例用于设计对照。按当前项目约定记录基线、实现、运行环境和证据位置。不同机器与不同执行路径分开报告，分别测量单算子、模块和整网。

- QSA/GBSA 以 NHD 为基线，记录 KV 块数、自动或对齐分配及槽位，单测布局要控制变量。整网按项目最新权重、两侧共享专家 DP 与多流、Coordinator、完整 GSM8K 自建数据及预热约定执行。D 侧按窗口去重 engine 汇总运行请求数、峰值与 MTP accepted/drafted 增量，注明分子分母。历史缺项明示。

## 从实现反推测试

| 历史证据 | 具体改动与观察 | 下一次先验证 |
|---|---|---|
| E14 P06.1、P06.2，R056 `triton/qwen4_exp/qsa.py::_pack_qsa_tile` | 512 个分组索引做矩形搬运，末尾单独写 3 个原始 token。早期变体修过 515 列与随机位置 | 确认 ratio=4、列 stride=1、请求映射连续等前提。测余数 0–3、无效请求、随机位置、填充和第 515 列以外哨兵。另测非连续回退 |
| E14 P08.1，R056 `triton_ple.py::_ple_one_request_2d` | 单请求卷积按 16 行×256 通道分核，首行块补历史。适用 K=4、dilation=3、C=8192、T≥16 等条件 | 测 T=15/16/17、历史开关、空槽、多请求、外残差缺失与有步长的状态。核对后续状态提交 |
| E14 P09.2，R056 `triton/qwen4_exp/wp67.py::_gate_hc` | sigmoid、乘法、残差后显式保留 BF16 舍入，后续复用中间值。与 P05 消费流联动 | 逐点比较舍入，检查 stream 等待和指针归属。联动收益只计一次 |
| E14 P18.2，案例 058 | 四合一差 5806 个量化码和 285 个尺度。只融合 sigmoid 与乘法在 8064×4096 为 226→137 µs | 缩小融合边界，对量化码和尺度分别验收。局部数据不外推整体 |
| E14 P16.3，案例 062 | 真实索引、合成 QKV 的 HND 样例，U8→U16 INT8 核 15.368→11.208 ms，含 pack 15.707→23.251 ms | 同时测转换与消费成本。此项为相邻原生算子反例，不能充当 Triton 实测收益或当前 NHD 基线 |
| E21，案例 016 | 一轮 A3 Decode 的 16K Verify 对照两核累计 1.194+1.878 ms，Triton 14.463 ms | 先保留原 TileLang 路径，独立验证替代核，补齐前后处理边界；累计值不能作整步 |
| E22，案例 025 | gate 首轮命中 0。gate2 修复后四份 trace 各 338 次，但两档整步均慢于 exact。另一个 B4 核换输入回放一致，B=32 对原 GBSA 余弦仍低于该次要求 | 按顺序检查实际调用、独立参考、回放、整步；不同门槛互不替代 |
| E60/E61，手动 `cube` scope | 显式 `scope(core_mode="cube")` 内调 `insert_slice/join` 编译运行 0 报错，但 `SplitMixKernel` 静默裁掉全部 3 次 workspace `store`（0 写 3 读）致输出全错；细粒度 TA 跨核 `sync_block` 令 Scalar 暴涨反慢 `+26%~+180%` | 显式 Cube 域禁含 Vector 切片拼接，离线用 `bishengir-compile` 核对 MLIR 写读守恒；小 Batch (`B<=8/15`) 与大 Batch 按静态形状分档选路 |
| A19/A22/A23/E67，HC `P17.20~P17.23` | ① 去黑盒 `tl.load(ONE)` 改字面量 `1.0` 解锁硬件 `vrec` 单核 `-12.4%`（4 通道 Montgomery 求逆挤爆 UB 反慢 `+38%`）；② 拆出满块 `0-mask` 主循环解锁 `1.25 TB/s` 2D DMA；③ `CHUNK=1024` 2 槽紧退休 + `ORD0`/LIFO 防 8 层排队 `>192 MiB L2` 自驱逐（`P16K` `-42.9%`） | 工作集 `>L2` 必跑 `>=1.28 GiB` 冷环或 8 层排队（禁信单核热 L2 `CONTIG`/FIFO）；动态分片写回同时验量化码与 scale（防 2D 动态 `insert_slice` 第 4..14 片重复写） |
| S35/E78 & S12 E75~E78 | ① `TP=4→TP=1` 变宽检查点核改 `tl.static_range(..., BLOCK_W=2048)` 防爆 192KB UB；② TLA `load_scalar` 显式传 `bypass_dcache=False` 消除 82.9% `LD_DEV` Scalar 停顿，双 `nd2nz` 直拼 L1；③ `tl.split` 拆步致 `34.9×` 雪崩 | 跨 TP 档位必测最大列宽 UB 峰值；PMU `MTE2%` 下降必同查绝对 `Duration` 与 `Scalar` 微秒数；禁用 `tl.split` 拆多步向量 |
| Wave 9~13 `E119/E162/E165/E196/E199/E213` | ① `extract_slice/insert_slice` 隐式 `UB→GM` 溢出令 `mte3` 涨 `10.3×`（改 1D 直访快 `4.7×`）；② `PLE` 4096 通道半行连续突发读 + 仅边界 9 行查状态 `4,761→1,153 µs (4.13×)`；③ 融合文本旋转严格保留逐乘 BF16 舍入（`18→2` 核）；④ 交错 `BF16 SSM-Cache` 按槽步长直读直写替代 `index_select`（`1,787→22.4 µs, 86.2×`），负槽钳位 `0` + 写回标量 `if` 整块跳过；⑤ `PR #25282` 波次缩减网格 `ceil(J/ceil(J/24))` 单 MIX 核收敛 | `<100 µs` 短核禁单看 `NPUGraph.replay` 外围 `~285µs` 底噪；含 `slot` 寻址核必跑 `[-2147483648, -1, 0, num_slots]` 负/超界哨兵；无 Triton CPU 环境兼容 `tl.constexpr` 属性访问 |

这里只记录已存在的实验。若现场源码变化，重新取证并保留旧记录。

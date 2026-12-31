# 热点、PMU 与 Bound 候选

## 必须输出

按 capture/rank/scope 给出类型核时 Top N、Σduration 占比、调用次数、均值、p50/p95/max，并保留 row/TASK 链接。优先同时展示大单次耗时和高频短算子；按 Type 聚合后继续按精确 shape/实现分组，防止把异质任务的均值当作稳定性能。

形状分组键尽量包含 Name、Type、输入输出 shape/dtype/format、Core、Model、block/mix block。缺少字段就注明降低了可比性。长尾可用 n≥20、耗时高于 p95 且超过 1.5×p50 作为排查提示；阈值不是缺陷判定。同采集的同形状任务仍可能来自不同长度、路由分布或 cache 状态。

helper 在缺必要签名字段时只展示相同已知字段的描述统计，不自动判同形状长尾。热点 Top5/10 与 Pareto 要标明当前范围或周期分母；通信/非通信区间仅代表当前视图。其他 scope 可能正在运行，不能把某 scope 的未覆盖时段叫设备空闲。

## 管线比例

先核对当前 CANN 导出字段定义。AIC MAC、AIV Vector、MTE1/2/3、Scalar、Fixpipe 等来自不同侧或不同计数器，可能同时活跃，**不要求加和为 100%**。`cube_utilization` 不能直接换成 MAC ratio 或峰值 FLOPs 利用率。不同硬件版本/PMU 模式的同名字段也要核实。

同侧时间加权：`ratio = Σ(ratio_i × side_time_i) / Σ(side_time_i)`。AIC 字段用有效 AIC 时间，AIV 用有效 AIV 时间；不能一律用 task duration。先按导出定义把百分数规范到 [0,1]，禁止根据值大小猜单位。

合法样本需比例有限且在 [0,1]、对应侧时间 >0、任务未被窗口裁剪。N/A、缺字段、非法值、不活跃侧与真实 0 分开。每项附有效样本 n/N、覆盖核时和权重时间；未覆盖大热点时不外推。派生样本与原始字段都保留。

## 诊断顺序

1. 先识别显式通信/传输、融合通信计算、调度辅助和未知任务，避免按 kernel 后缀误分。
2. 检查 task duration 与 AIC/AIV 时间定义及差异。长 task 但短侧时间可提示等待/同步/时钟口径问题，不直接判算力瓶颈。
3. 查看 MAC、Vector、MTE2 等有效占比、覆盖率和同形状分布，给出 **Cube/Vector/搬运相关候选**。
4. 结合带宽、算术强度、tiling、核间负载与等待信息检验候选，才可升级为较强结论。

基础 helper 只用保守启发式：侧时间差异 ≥5× 且 task≥20 μs 时优先提示核验；最高有效 ratio<0.6 为证据弱；不同资源类最高两项均≥0.6 且差<0.15 为混合候选；其余显示最高项候选。类型内同一候选覆盖 ≥70% 核时才汇总为该候选。阈值须在报告中披露，不能说是官方 Bound 标准。候选仍不等于确认的 compute-/memory-bound。

MTE2 高通常提示搬入活跃，不能凭它确认 HBM 带宽已饱和；Vector 高也不等于向量 FLOPs 利用率高。缺少带宽/字节/FLOPs 时不画定量 Roofline，也不编造理论上限。

## 硬件微架构峰值、MFU 与逻辑 MBU 核算规范

1. **多源硬件参数强制联立（防静默回退旧机型）**：
   - 必须同时核对 `SQLite (NPU_INFO + AICORE_FREQ)`（实测运行主频）与 `PROF_*/device_*/info.json* (ai_core_num + aiv_num)`（物理激活 Cube/Vector 核数），**严禁因 SQLite 存在就跳过 `info.json` 核数读取而回退默认核数**。
   - 典型已核实单 Die 微架构基准：
     - **A3 (`Ascend 910C` 单 Die)**：`24 Cube + 48 Vector`，Cube 每拍 `BF16=8192 / INT8=16384 ops`，Vector 每拍 `VFMA=256 / VADD=128 ops`，HBM 带宽 **`1.6 TB/s`**。
     - **A5 PR (`Ascend 950PR` / `ATLAS_850_486T_112G`)**：`32 Cube + 64 Vector`（实测稳态 `1650 MHz`），Vector BF16 FMA 每拍翻倍至 **`512 ops`**（`VFMA_EQ = 54.07 TFLOPS`，`VADD_VMUL_EQ = 27.03 TFLOPS`）；Cube `BF16 = 432.54 TFLOPS`（整芯标称 `432.54 + 54.07 = 486.60T ≈ 486T`）、Cube `FP8 / MXFP8 / HiF8 / INT8 = 865.08 TFLOPS`（整芯 `919T`）、Cube `MXFP4 = 1730.15 TFLOPS`（整芯 `1784T`）；`112 GiB` HiBL 1.0 访存带宽 **`1.4 TB/s`**。
2. **分精度管线对齐与 `MFU <= 100%` 硬门禁**：
   - 每个算子的有效乘加功必须按其真实硬件执行管线（如 `DT_FLOAT8_E4M3FN → Cube FP8`、`DT_BF16 → Cube BF16`、`VFMA_EQ → Vector FMA`）除以对应管线峰值；整块汇总优先报告多管线加权 MFU（$\sum T_{\text{ideal}, i} / T_{\text{span}}$），需要折算芯片标称单口径（如 `486T` 或 `919T`）时须显式注明等效口径。
   - **硬校验门禁**：单一管线算子 `op_mfu_pct` 物理上不可能超过 `100%`；一旦出现 `MFU > 100%`，必为低精度算子误配高精度峰值分母、主频低估或稀疏/因果系数按稠密全量误算，必须拦截修正。
3. **`逻辑 MBU > 100%` 的物理含义（片上 L2 Cache 驻留复用）**：
   - CSV 缺少硬件 DRAM 读写计数器时，`Logical MBU = 逻辑读写字节 / (Duration × 片外 HBM 峰值带宽)`。当紧邻消费的小张量算子单次工作集 `<= 片上 L2 Cache 容量`（如 A5 `< 128 MB`）时，热数据直接命中数 TB/s 的片上 L2 Cache 而未穿透片外 HBM，逻辑 MBU 可合理超过 `100%`，应在方法说明列明确标注 **`片上 L2 Cache 命中复用（未穿透片外 HBM）`**；大张量算子（远超 L2 容量）逻辑 MBU 逼近 `80%~90%` 则代表片外 HBM 带宽已达物理上限。

## 值得补充的分析

| 分析 | 可从当前 trace 得到的提示 | 还需什么才能作更强结论 |
|---|---|---|
| 长尾/周期波动 | 同形状分布、p95/p50、分迭代差异 | 匹配 workload、路由、cache 状态 |
| 高频短 kernel | 次数、核时及相邻间隙 | Host launch/依赖证据才谈 Host-bound |
| 通信重叠 | 区间交集、覆盖比例 | 跨 rank 时钟、依赖与关键路径 |
| Cache 代价 | 有证据的读写对象、相关 kernel 核时 | HBM/L2 字节、命中率、融合内分解 |
| 核间不均衡 | 已采集的 per-core/tiling 数据 | 缺数据时只列后续采集项 |
| 优化优先级 | 大核时×高覆盖×可操作证据 | 消融或同负载复测的端到端收益 |

优化建议写成“观察→假设→建议改动→验证指标→风险”，不把算子 Σduration 当可直接回收的端到端时间。A3/A5 独立下结论，再列可比条件。

字段复核入口：[Ascend msinsight 系统调优](https://github.com/Ascend/msinsight/blob/master/docs/zh/user_guide/system_tuning.md)、[CANN 算子调优文档](https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/optool/atlasopdev_16_0090.html)。链接是参考入口，运行时仍需核对采集版本。

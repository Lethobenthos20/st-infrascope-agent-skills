# ascend-operator-efficiency-analysis 版本记录

## 0.3.0 · 2026-12-29

### 变更动机

沉淀 Wave 9 ~ Wave 13 十秩全 Shape 算效回读、Split-K 归约子核隔离修复、GBSA 分组跨组重复读取 vs 物理 HBM 控制器核对、短核 `NPUGraph.replay` 底噪剥离及 `10×C` 长稳态三口径对账中的 5 条核心核算防伪新铁律。

### 修改点

- 升级 `SKILL.md` 至 `0.3.0`，将 `references/calibration-pitfalls.md` 从 **12 条扩容至 17 条（`P-1` ~ `P-17`）**：
  - `P-13`：架构阶段归属（`Q5`）不等于算子数学类型——精确隔离 `Split-K` 归约子核防继承注意力公式算出 `660%` 假 MBU，区分跨域混合大核通用公式覆盖率与真实算效，补齐层边界结构锚点。
  - `P-14`：分组注意力跨组重复搬运（防整请求唯一 KV 分子低估 `32.6×`）vs 物理 HBM 控制器实测（`192 MiB L2` 吸收 `>92%`）与小矩阵 `aic_cube_fops` `3.76×` 虚高防伪。
  - `P-15`：剥离单算子 `NPUGraph.replay()` `~285~300 µs` 固定启动底噪（`<100 µs` 短核强制采用 `>=1.4 GiB` Flush 直发核时 + 多层整图 `msprof` `Duration` 双口径）。
  - `P-16`：双流“重叠率 `%` 下降假象”辨析（改用未遮挡净暴露 `Union(all) - Union(main)`）与正式解码 `N = 10 × C` 10 段稳态（拦截 `2×C` 短窗 `AISBench stable_stage` `+30%` 跨窗虚高，`AIS / ServerSteady / 全窗` 三口径并列）。
  - `P-17`：同进程 `A1 → B → A2` 基线自洽标定与评测抽取器格式假阴性（`$276{,}000` / `−10` / 触顶截断）原文剥离。

### 影响与兼容性

保持既有 `calculate.py`、`test_v2.py`、`validate_cases.py` CLI 与 JSON Schema 100% 兼容，仅依赖 Python 3.10+ 标准库。

### 验证

通过 `validate_cases.py`、`test_v2.py` 全部回归单测与 `skillctl.py validate --release`。

## 0.2.1 · 2026-12-26

### 变更动机

同步上游 V2.0 全套物理核算引擎（融合算通 `MegaMoe` 三层解耦核算、Prefill 分块/微缩放原语、跨 Rank 集合通信偏斜审计），并沉淀 240+ 份昇腾 A3/A5 与 GPU H20 对标实测中的 12 大 Profiling / Roofline / PMU / MFU-MBU 校准防伪铁律。

### 修改点

- 同步 V2.0 核算脚本（`calculate.py`、`prefill.py`、`profile_ops.py`、`report.py`、`test_v2.py`、`validate_cases.py`）与 `references/v2.md`、`qwen-prefill.md`、`qwen-decode.md`。
- 新增 `references/calibration-pitfalls.md`：固化 PMU `MTE2%` 假性下降辨析、`P95` 锁频主频反推、纯读 (`1523.9 GB/s`) vs `1R1W/2R1W` 屋顶分离、ACLGraph 空 Shape 锚点恢复与词表归约豁免、冷 L2 `>=1.28 GiB` 轮换、1P1D 三点锁窗防排空尾波、`timing_only` vs `profiling` 防同步落盘冻结污染 TTFT `8.8×`、`AISBench stable_stage` + `ServerSteady` 双口径、跨架构 `2.6×` 不对称带宽比判读等 12 条铁律。

### 影响与兼容性

保持 `calculate.py` / `extract_duration.py` 既有 CLI 接口兼容，仅依赖 Python 3.10+ 标准库。

### 验证

`validate_cases.py` 与 `test_v2.py` 19 项离线算术与契约回归全部通过。

## 0.0.1 · 2026-12-16

### 变更动机

将以下工作流程纳入仓库，便于独立安装和复用。

### 修改点

- 按有效 Shape、逻辑 IO 和 FLOPs 核算算子效率与通信耗时。

### 影响与兼容性

首次收录，无旧版本迁移要求。请按 SKILL.md 准备运行环境。

### 验证

已核对技能名称、版本和脚本语法。未进行真实集群或平台联调。

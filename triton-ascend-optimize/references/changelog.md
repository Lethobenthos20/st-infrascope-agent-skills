# triton-ascend-optimize 版本记录

## 0.2.1 · 2026-12-29

### 变更动机

沉淀 Qwen-4 Wave 9 ~ Wave 13 与 `PR #25282` 单核收敛中的 Triton 微架构实战经验（超大步长交错状态池 `86.2×` 按槽零拷贝桥接与负槽标量跳过、跨步词表卷积 `4.13×` 半行连续突发重构、`extract_slice/insert_slice` `10.3×` 隐式 `UB→GM` 溢出禁区及波次缩减网格收敛）。

### 修改点

- 升级 `SKILL.md` 至 `0.2.1`，将 `references/bi-sheng-microarch-tricks.md` 扩充至 **10 大高收益技巧 + 6 大编译/运行禁区**。
- 更新 `references/qwen4.md` 增补 `E119 / E162 / E165 / E196 / E199 / E213` 可迁移规律与 `<100 µs` 短核 `NPUGraph.replay` `~285µs` 底噪防伪提示。

### 影响与兼容性

保持 `scripts/probe.py` 与 `scripts/compare.py` 100% 兼容，零第三方依赖。

### 验证

通过 `skillctl.py validate --release` 校验。

## 0.2.0 · 2026-12-26

### 变更动机

沉淀 2026 年 12 月中下旬在 Qwen4（Wave 1~8 HC / GDN / QSA）与 Qwen3.8-Next（S12 TA/TLA 双轨攻关）中实证的 BiShengIR 微架构优化规律、TLA DCache/L1 直拼技巧及静默丢写/性能雪崩编译禁区。

### 修改点

- 升级 `SKILL.md` 至 `0.2.0`，强化冷 L2/多层排队复现、半 UB 双缓冲预算、PMU 绝对微秒判读、无卡 MLIR 离线审计及与 `ascend-operator-tuning` 的边界协同。
- 新增 `references/bi-sheng-microarch-tricks.md`：收录去 `tl.load(ONE)` 解锁 `vrec`、满块 `0-mask` 2D 宽突发 DMA、`<=50% UB` `multibuffer` + `tl.static_range`、非对称单 K CV-MIX 预取与早释槽位、多层排队 `CHUNK=1024` + `ORD0`/LIFO L2 防自驱逐、MTE3 `32B` 对齐与 1D Gather、`cann.extension.sort` 稀疏升序重排、TLA `bypass_dcache=False` 与双 `nd2nz` 直拼 L1 等 8 项技巧，以及显式 `cube` scope `SplitMixKernel` 0 写 3 读、2D 动态 `insert_slice` 重复片、`tl.split` `34.9×` 退化等 5 大禁区。
- 更新 `references/qwen4.md` 增补 E60~E78 与 S12 跨项目可迁移实验反例。

### 影响与兼容性

保持 `scripts/probe.py` 与 `scripts/compare.py` CLI 接口 100% 向后兼容，不引入第三方依赖。

### 验证

通过 `compare.py` JSON 初筛回归与 `skillctl.py validate` 校验。

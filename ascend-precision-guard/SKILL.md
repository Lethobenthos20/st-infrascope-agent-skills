---
name: ascend-precision-guard
description: >-
  昇腾大模型推理（vLLM-Ascend / AscendC / TileLang / Triton-Ascend / TLA / ACLNN）全生命周期精度防线技能。
  覆盖三大场景：(1) 代码开发与 PR 检视上库——扫描并识别高危精度缺陷代码（核内同步、ACLGraph/FX 图捕获、FRACTAL_NZ 布局、Host UVA 访存、MTP/混合状态污染、量化契约、CUDA 迁移陷阱）；
  (2) 测试拦截用例设计与验证门禁——按变更类型构建 L0~L4 短路验证流程、NaN 投毒图回放与边界反例；
  (3) 线上/评测精度问题分析定位——从假阳性甄别、拓扑开关二分、首步逐层 Tap 到真实张量单卡反事实回放与 A/B/A 闭环定案。
  纯性能耗时剖析（无精度审查或验证诉求）交给 ascend-operator-analysis，纯集群部署/挂死诊断交给对应运维技能。
metadata:
  version: "0.4.1"
---

# 昇腾推理全生命周期精度防线 (`ascend-precision-guard`)

本技能基于 Kimi-K3 / K3.1、Qwen-3.8-Next / 397B、Qwen-4（含 Wave 1~13 全栈域级 Mega 核、`CATLASS-MSD` 双引擎与 C8-HiSparse）等项目 **90+ 起实战精度故障、异构盲审拦截与 PR 检视经验**沉淀，将精度治理贯穿**「写码自检 / PR 检视 → 分级拦截验证 → 故障根因定位」**三个阶段。

## 0. 免私仓权限自动版本感知与原地自更新（KernelScope 内网源）

外部用户无需 GitHub 私仓权限或 Node 环境，首次可通过工作台一键安装（`irm <KERNELSCOPE_URL>/api/skills/install.ps1 | iex` 或 `curl -fsSL <KERNELSCOPE_URL>/api/skills/install.sh | sh`，本地默认 `http://127.0.0.1:8088`）。
- 每次调用下方扫描/审计脚本会自动按 15 分钟缓存非阻塞检查工作台 `/api/skills/manifest.json`（离线静默放行）；也可显式检查与原地更新：
  ```bash
  python <skill>/scripts/self_update.py check
  python <skill>/scripts/self_update.py self-update
  ```
- 若检测到 `outdated: true`，**先执行一次 `self-update` 并重新读取更新后的 `SKILL.md` 及参考页**，再开展检视或排障。

## 场景路由（按当前任务选读，不一次性全量加载）

| 触发阶段与用户诉求 | 首选动作与必读参考 | 自动化辅助脚本（零第三方依赖） |
|---|---|---|
| **1. 代码开发自检 / PR 检视上库**<br>（审阅 diff、新写算子/融合核、框架适配、MTP/缓存/量化改造） | 1. 运行静态扫描初筛高危行；<br>2. 对照 [代码精度检视红线清单](references/code-review-checklist.md) 逐项核查 7 大高危域；<br>3. 输出「风险等级 + 触发机制 + 修复写法 + 必补拦截用例」。 | `python <skill>/scripts/scan_precision_risks.py <diff或源码路径>` |
| **2. 开发验证 / 上库门禁设计**<br>（设计 UT、单算子回放、图模式验收、非定长并发/复读/榜单回归流程） | 1. 按 [L0~L4 分级门禁与专项拦截用例](references/interception-and-gates.md) 匹配变更影响面；<br>2. 必读 [非定长数据 13 大专属陷阱与 NPU 13 大舍入机理](references/variable-length-and-npu-rounding.md) 消除定长压测假绿盲区；<br>3. 用脚本审计 `warmup + measure` 输出、四分类评测账本与定长 token 守恒。 | `python <skill>/scripts/audit_eval_outputs.py <jsonl路径> [--expected N] [--expected-len L]` |
| **3. 精度故障分析与根因定位**<br>（定长正常但真实集暴雷、NPU 跨芯片/跨批舍入漂移、乱码、`!!!!`/`Fargo` 复读、NaN） | 1. 按 [7 步 SOP + 15 大深水区杀手锏](references/debugging-playbook.md) 单次实验强证伪；<br>2. 对照 [非定长专属陷阱 & NPU 13 大舍入机理 (R01~R13)](references/variable-length-and-npu-rounding.md) 与 [60 类历史病灶台账 (C01~C60)](references/historical-case-ledger.md) 定性。 | 同上（支持首个 EOS 切分、隐蔽回 P 重算早停截断拦截与异常样本快速提取） |

### 与相邻技能的协同边界
- **单算子替换独立交付账本**：需要输出完整 ABI/timing 算子验收表时，可联合 `ascend-operator-validation`。
- **Triton/TLA 性能迭代循环**：在 `triton-ascend-optimize` 每轮计时前，用本技能 L1 门禁守住逐位/ULP 与图回放正确性。
- **远程容器环境采集与黑盒服务恢复**：可复用 `vllm-ascend-accuracy` 的 `env_snapshot.py` 与容器只读发现规约。

---

## 全局精度铁律（所有阶段强制遵守）

1. **HTTP 200 / 图捕获成功 / 单条串行 `curl` 正常 / 定长 `ignore_eos=True` 压测全绿 ≠ 精度正确**：定长满桶压测会完美掩盖 **`1-token` Prefill 残尾量化分裂、混批 `4095` 非 64 对齐检查点失锁、自然早退缩桶尾行 `NaN`、跨组 `block_id` 动态重分配污染、短请求候选不满块越界与非整页缓存命中**（详见 [非定长专属陷阱与 NPU 舍入专题](references/variable-length-and-npu-rounding.md)）。
2. **先验执行身份，再谈数值结论**：切换分支/工作树或跑实验前，必须隔离 4 项编译缓存（`TORCHINDUCTOR_CACHE_DIR`、`ASCEND_CACHE_PATH`、`TRITON_CACHE_DIR`、`VLLM_CACHE_ROOT`），核验 `/proc/<pid>/maps` 实际加载 `.so`/`.o` 的 SHA-256 及 Profiler 真实命中次数 `> 0`（严防死分支 `0` 调用假通过）。
3. **探针先自证无污染，参考标杆须对齐真实中间舍入**：
   - 对比 A/B 实现必须每次从源头独立构造/量化输入（防 W4A8 GMM 等算子**原地改写 INT8 输入**制造假阳性）；
   - 图回放每次 `replay()` 前必须向输出与 padding 尾区**投毒（填 `NaN` / `-999`）**，并用 `A → B → A` 变长度/变槽位回放证明未读陈旧地址；
   - 严禁靠盲目放大 `atol/rtol` 掩盖误差：用分层 CPU Math Oracle 复刻算子真实中间类型（如 `INT8→FP16`、`exp(S-m)→BF16`、RNE 等距中点）区分合法混合精度舍入与真正 Bug。
4. **先切分首个 EOS 与批次敏感性，不把口径失真当算子故障**：
   - 复读率、UTF-8 合法性与业务 MTP 采信率**只统计首个 EOS 之前**（剔除 `ignore_eos=True` 强制越界续写的乱序特殊 token 循环与采信率暴跌/虚高）；
   - 高 MTP 采信率（如 `!!!!` 死循环可达 `85%+`）绝不能替代文本复读检查；`warmup` 与 `measure` 必须双查（警惕 `pos=0` 首 token `!!!!`）。
5. **规避不等于根因解决，定案必须闭合 `A → B → A`**：关闭图模式、开确定性计算、调高 `repetition_penalty` 或回退开关仅可记为**「已规避」**；唯有定位到错误代码行、最小修复通过边界门禁、且同环境单变量回切复现原故障（`A → B → A`）方可判定**「已解决」**。

---

## 标准输出契约

- **代码检视输出**：按 `[P0 必现损坏/越界] / [P1 特定拓扑或图模式触发] / [P2 契约/维护隐患]` 分级列出：`文件:行号` → **失效机理** → **最小修复建议** → **对应的 L0~L3 拦截用例**。
- **验证门禁输出**：逐级标记 `L0 / L1 / L2 / L3 / L4` 为 `PASS / FAIL / NOT_RUN / INVALID_TEST`（严禁用笼统“测试通过”抹平未测层级），附关键指标（命中次数、最大误差/ULP/KL、`pos0`/`bang32`、四分类题数、实际去重并发与自然停止 MTP `accepted/drafted`）。
- **问题排查输出**：明确当前状态（`仅诊断 / 已规避 / 候选修复 / 已解决 / 受阻`）、已排除假设及证据、最小致因链路、修复 diff 与回滚方式。

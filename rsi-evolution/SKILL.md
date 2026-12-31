---
name: rsi-evolution
description: >-
  跨场景通用递归自进化（RSI）实验协议与 AI Infra 算子/推理极致性能攻关流水线：覆盖单机/多维算子长跑、多卡物理沙箱滚动攻关、工程防腐 Meta-Loop 与无脚本 Skills/文档演化。定义 rsi/evolution.md 磁盘契约、物理基线棘轮、异构交叉盲审（变异者 ≠ 评判者）、递归外环升尺（e1→e2）、7 步工业级 Infra-RSI 攻关 SOP 与离线透视看板（rsi/index.html）生成/发布流程。
metadata:
  version: "0.2.1"
---

<!-- ENCODING-GUARD: This file is UTF-8. In Windows PowerShell 5.1, use `Get-Content -Encoding UTF8`. -->

# 通用 RSI 递归自进化协议与工业级性能棘轮 (`rsi-evolution`)

> 核心判据：**清掉当前会话换气后，下一只 Agent 还能不能借助磁盘上的基线、反例、验收脚本和规约，自动避开同一颗雷并单调推高物理上限？**

**会话（实时纠偏 / 任务分派）是唯一控制面，磁盘上的 `rsi/evolution.md` 是唯一事实账本，`rsi/index.html` 是零按钮只读透视报告。**

- **涉及 NPU / GPU 算子融合、大模型推理引擎极致性能冲顶或多卡多 Agent 会战时**：必读 [7 步工业级 Infra-RSI 极致性能攻关手册](references/infra-rsi-playbook.md)（含实网微秒对账与禁合护栏、多象限六重物理硬隔离、免冷启热切二分、异构交叉盲审独立重编、`N!` 零冲突叠栈与 `10×C` 稳态独立复算）。
- **外部项目管理台账衔接（防双头记账）**：若当前工作区已在 `AGENTS.md` 中声明统一的任务治理台账与在线性能中台，正式盲审与多轨合龙直接以工作区既有权威台账与效能中台作为唯一事实源，**禁止重复双写 `rsi/evolution.md` 与 `rsi/index.html`**（无外部治理系统的项目或纯局部高频微探针默认使用 `rsi/evolution.md` + `rsi/index.html`）；但下述**科学双环（异构盲审、棘轮剪枝、Meta-Loop 升尺）与 7 步工业级棘轮 SOP（尤其 Step 2 六重硬隔离、Step 3 免冷启快环、Step 7 零私有依赖上游拆包）在所有场景全程强制执行**。

## 一、科学双环

1. **科学内环**：每轮变更前先写可证伪假设；从干净基线 `champion_ref`（`git:<sha>` / worktree / 文件快照 `snap:<id>`）分叉实验；跑输先记录死路根因与重开信号，再**仅在独立分支 / 独立 worktree** 上物理回退（严禁覆盖用户脏工作区）；坚持**变异者 ≠ 评判者**（独立脚本复跑或异构队友在独立设备上从源码重编盲评，未复验只能标 `待独立复验`，禁自报百分比）。
2. **递归外环（Meta-Loop）**：遇到尾部连续 ≥3 轮 `同层调参` 无推进、刷分漏洞（如短窗虚高、单核热 L2 幻觉、漏编静默回退）或人类新纠偏时，先升级机制——把新反例/底线焊进验收脚本升代 `e_k → e_{k+1}`（拿旧冠军与旧坏样本重测新尺子，严禁跨代混比），并将防偏经验固化为单测/守卫/Skill。切入 `换架构` / `升尺子` / `改势场` 或取得净收益后黄牌自动解除。

## 二、`rsi/evolution.md` 契约

固定路径：`rsi/evolution.md` → `rsi/index.html`（UTF-8；隔离脏文件可用独立 worktree 或 `.git/info/exclude`；表格单元格内禁裸 `|`）。

```yaml
---
title: 大模型推理 / 算子极致性能优化
subtitle: 纯核时、MFU/MBU 与 10×C 稳态吞吐联合演进
status: 等待独立复验
status_tone: amber          # green | amber | blue | danger
champion_ref: git:9a4f2c1
epoch: e2
last_progress: R7 · 14 分钟前
---
```

六个二级章节：
1. `## 约束锁尺`：`seq | source | state | tone | quote | effect`（`state` 含 `已锁`/`已升代`/`已焊` 且不含 `待` 才计入「已锁尺」）。
2. `## 轮次`：`id | epoch | layer | result | note`（`layer`：`同层调参|换架构|升尺子|改势场`；`result` 含 `净收益|晋级|基线` 算推进）。
3. `## 棘轮`：按 `### e2（当前生效）` / `### e1（已封存）` 分块，可选 `> 尺子：...`，表格末列 `裁决`（可附 `role` 标记 `champ`/`rejected`）。
4. `## 谱系`：`id | parent | label | state | tone`。
5. `## 死路`：`title | badge | tone | reason | reopen`（凡真冷或整图跑输现役链的方案，即便精度全过也必须诚实剪枝记入死路，写清硬件/系统根因与重开条件）。
6. `## 复验`：`mutator | judge | state | tone | detail`。

## 三、渲染与发布

1. 生成零依赖自包含离线报告（CSP `default-src 'none'`，0 按钮 / 0 `<script>` / 0 网络请求，仅需 Node.js 标准库）：
   ```bash
   node "<rsi-evolution 技能目录>/scripts/render_report.mjs" rsi/evolution.md -o rsi/index.html
   ```
2. **多 Agent 协作宿主（如 Clowder Works）**内可直接发布到作品库（获得 CSP 沙箱与 `v1→vN` 历史叠版）。因 `slug` 全局唯一，**必须带话题/任务短标识防多话题串版**：
   ```bash
   clowder work publish rsi/index.html --slug "rsi-board-<task-short-id>" --title "RSI 演化看板" --silent --note "第 N 轮 ..."
   ```
3. **纯 CLI 环境**下，直接用浏览器打开离线 `rsi/index.html`。

## 四、通用铁律

1. **非 Git 伞形目录保护**：先定位实际改动的子仓根，在子仓的独立分支 / 独立 worktree 做实验与物理回退，严禁在伞形父目录直接覆盖或就地回退。
2. **单任务单看板**：同一任务只维护唯一看板 slug；仅阶段里程碑叠版，停更旧门户防双写。
3. **多子题 / 多算子分块立尺**：`## 棘轮` 下按「子题 + 代际」分别分块（每块独立尺子说明与表格），严禁混表跨代比指标。

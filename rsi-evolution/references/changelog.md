# rsi-evolution 版本记录

## 0.2.1 · 2026-12-30

### 变更动机

在已有统一项目管理台账与在线性能中台的工作区执行多卡 Infra-RSI 会战时，避免要求 Agent 重复双写本地 `rsi/evolution.md` 与 `rsi/index.html` 造成双头记账，同时确保通用技能表述不含特定本地路径。

### 修改点

- 更新 `SKILL.md`：新增「外部项目管理台账衔接（防双头记账）」条款——当工作区 `AGENTS.md` 已声明统一任务治理台账与效能中台时，正式盲审与多轨合龙直接以既有权威台账与中台为唯一事实源，免双写本地 `rsi/evolution.md` / `rsi/index.html`；同时明确科学双环与 7 步工业级棘轮 SOP 在全场景强制执行。

### 影响与兼容性

无脚本接口变化；独立项目或局部微探针继续默认使用 `rsi/evolution.md` + `rsi/index.html`。

### 验证

通过 `skillctl.py validate --release`、`test_skillctl.py` 单测与私网/本地路径脱敏扫描。

## 0.2.0 · 2026-12-29

### 变更动机

将多轮大模型推理与算子极致性能攻关（Wave 1~13）中验证成熟的工业级多卡/多 Agent 实验组织方法、免冷启热切二分、异构交叉盲审制度与长稳态独立复算防伪机制沉淀入 `rsi-evolution`，并正式纳入 `st-workbench-skills` 统一治理。

### 修改点

- 在 `SKILL.md` 补齐标准 `metadata.version` 并增设工业级 AI Infra 性能攻关路由，脱敏多宿主发布命令示例。
- 新增 `references/infra-rsi-playbook.md`：系统固化 **7 步工业级 Infra-RSI 极致性能棘轮 SOP**（实网全流微秒拆解与显式“禁合护栏” → 多象限六重物理硬隔离与异步滚动流水线 → 三级免冷启热切快环与秒级热切二分 → 「变异者 ≠ 评判者」异构交叉盲审独立从源码重编 `.so` 与棘轮诚实剪枝 → 0 占卡主线 Rebase 预检与 `N!` 全排列零冲突叠栈 → `N = 10 × C` 10 段长稳态冲顶与 0 占卡原始数据独立复算轨 → Stacked PR + 零私有依赖通用拆包 + 效能中台全秩在线回读）。
- 收录零外部依赖离线透视看板渲染器 `scripts/render_report.mjs`（严格 CSP `default-src 'none'`，0 脚本 / 0 网络请求）。

### 影响与兼容性

保持 `rsi/evolution.md` 六章节格式与 `render_report.mjs` CLI 参数 100% 向后兼容；新增手册按需渐进加载。

### 验证

通过 `node scripts/render_report.mjs` 离线 HTML 渲染校验与 `skillctl.py validate --release` 目录及脱敏门禁。

## 0.1.0 · 2026-12-27

### 变更动机

建立跨场景通用递归自进化（RSI）磁盘账本契约与零依赖离线看板渲染流程。

### 修改点

- 定义科学内环与递归外环（连续 3 轮同层调参无推进黄牌预警与升尺机制）、`rsi/evolution.md` 六章节契约与 `scripts/render_report.mjs`。

### 影响与兼容性

首次建立，仅依赖 Node.js 标准库。

### 验证

本地看板渲染与同层内卷预警逻辑测试通过。

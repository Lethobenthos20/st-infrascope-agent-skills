---
name: team-pitfall-guard
description: >-
  AI Infra 团队避坑雷达与自动沉淀技能（联动 team-infra-kb 私仓与 ST · InfraScope /kb）。
  在开发、编译、部署、算子调优、精度排错、多机通信排障遇到异常时自动先查历史踩坑库；命中则直接按方案解决并上报热度；
  未命中则在解决后自动采集 commit id / 叠加 PR、脱敏查重，优先以本人身份向 GitHub 私仓建分支提 PR，离线则自动降级传内网平台。支持自动更新。
metadata:
  version: "0.1.1"
---

# team-pitfall-guard · 团队避坑雷达与自动沉淀

## 0. 最高铁律：说人话，严禁车轱辘话！

写任何排查结论、沉淀案例或命中反馈时，**必须遵守**：
1. **第一句就给结论**：直接说「什么条件下会挂/变慢，改哪里能好」，禁止铺垫空洞背景。
2. **绝不车轱辘重复**：`一句话结论`、`根因`、`解法` 各写各的，**严禁把同一句话换三个说法写三遍**。
3. **只写事实与数字**：写具体报错原文、`commit id`、叠加 PR（`applied_prs`）、Shape、修复前后指标（例如 `M=40 时耗时多 2ms，pad 到 48 后恢复`），**禁用**“表现欠佳 / 显著提升 / 合理配置 / 结合实际情况进行针对性优化”等 AI 废话。
4. **解法必须自包含**：给出别人能直接复制执行的命令、配置或代码片段，**不要强依赖某个个人私有脚本或私有 Skill**。
5. **不知道就直说未测**：严禁脑补没验证过的模型名或版本号。

---

## 1. 标准四步闭环（遇错即触发）

### 第一步：遇错先查（盲目试错前必做）
开发/部署/调优/排错遇到报错、精度异常、性能退化或挂死时，**第一时间**执行：
```bash
python scripts/pitfall_cli.py search "<核心报错行 / 算子名 / 关键词>"
```
- 脚本优先检索 `ST · InfraScope (/kb)`（通过平台一键安装时自动读取 `.skill-bundle-manifest.json` 绑定平台源地址），断网时自动降级查本地高频缓存；
- 每次查询自动带 **24 小时节流检查自更新**，发现新版本会提示或自动同步。
- **高频深水区必查指纹速览**（若未联网也可联动 `ascend-precision-guard` / `distributed-inference-hang-diagnosis`）：
  - 服务内原生算子（如 `GBSA`）吐满屏 `!!!!` 而独立脚本同张量正常 → 查 `ASCEND_CUSTOM_OPP_PATH` 第三方 `libcust_opapi.so` 经 `DT_NEEDED (libopapi.so)` 被 `dlsym` 递归劫持符号；
  - 高并发下自定义 C++ 扩展永久挂死无报错 → 查 `OpCommand::SetCustomHandler` 是否按值捕获 `at::Tensor` 触发 `GIL ↔ TaskQueue` 死锁；
  - `ACLGraph` 捕图回放输出大错但返回权重张量看似正确 → 查捕图直发分支 `fn()` 前是否漏调 `getCurrentNPUStream().stream(true)` 排空 PTA 主机队列；
  - A5 单机 1P1D `/health` 200 但首次拉 KV 报 `103901` → 查单卡隔离下 `local PEER2PEER candidates:0` 误走关闭的 `PEER2NET` 交换口（配 `ascend_local_comm_res_path` 直连端点）。

### 第二步：命中即解决 + 上报热度
如果查到匹配的历史案例：
1. 直接按历史方案验证解决；
2. 解决后**立即上报一次命中**（累计团队热点，不污染 Git 历史）：
   ```bash
   python scripts/pitfall_cli.py hit <KB-ID> --outcome solved --env "A3,CANN8.2"
   ```
3. 如果发现历史方案在新版本已经失效，立刻上报 `outdated` 提醒核验：
   ```bash
   python scripts/pitfall_cli.py hit <KB-ID> --outcome outdated --env "A3,CANN8.3" --note "新版本已改接口"
   ```

### 第三步：未命中 → 解决后自动沉淀
历史库没查到、你排查并**验证解决**后，判断是否值得沉淀：
- **不传**：拼错路径、少打分号、临时网络抖动等个人手误；
- **必传**：排查耗时较长、报错有误导性、硬件/CANN/框架/多机隐蔽坑、算子性能或精度退化。

沉淀步骤：
1. **自动采集真实环境与代码基线**（不要靠猜）：
   ```bash
   python scripts/pitfall_cli.py env-info
   ```
   获取当前仓库的 `branch`、短 `commit id`、最近叠加的 PR 线索。
2. **先查重**（避免建重复条目）：
   ```bash
   python scripts/pitfall_cli.py check-dup --title "<标题>" --signatures "<报错指纹1>,<报错指纹2>"
   ```
3. **生成符合 Schema v1.1.0 的脱敏 Markdown 草稿**（含 `id`、`title`、`tldr`、`category`、`severity`、`status`、`stage`、`deployment`、`hardware`、`stack`、`applied_prs`、`models`、`operators`、`error_signatures`、`author`、`created_at`、`verified_at` 及 6 段式说人话正文）。
4. **一键上传（私仓 PR 优先 → 平台兜底）**：
   ```bash
   python scripts/pitfall_cli.py record --file /tmp/kb-draft.md
   ```
   - **优先通道**：自动通过 `gh api user --jq .login` 取你当前真实 GitHub 用户名，在 `Nothing-98/team-infra-kb` 拉最新 `main` → 新建分支 `kb/<KB-ID>` → 写入文件并重编 `manifest.json` & `CATALOG.md` → 推分支自动提 PR → 触发 InfraScope 增量同步。
   - **兜底通道**：若处于隔离内网容器连不上 GitHub（或未登录 `gh`），自动降级上传到内网 InfraScope `/api/kb/cases`（立即可搜，后续可一键回流私仓）。

### 第四步：手动强制更新 Skill
```bash
python scripts/pitfall_cli.py update
```

---

## 2. 环境变量（可选）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `ST_URL` | 自动读取 `.skill-bundle-manifest.json` 或 `http://127.0.0.1:8088` | ST · InfraScope 服务地址（内网远端可设 `export ST_URL=http://<server>:8088`） |
| `KB_REPO` | `Nothing-98/team-infra-kb` | 团队知识库 GitHub 私仓 |
| `KB_AUTO_UPDATE` | `1` | 设为 `0` 关闭 24h 自动更新检查 |

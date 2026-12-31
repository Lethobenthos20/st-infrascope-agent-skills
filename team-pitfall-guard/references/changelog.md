# team-pitfall-guard 版本记录

## 0.1.1 · 2026-12-29

### 变更动机

将 `team-pitfall-guard` 正式回流纳入 `st-workbench-skills` 统一版本治理，清除源码中硬编码的内网 IP 默认值，改为优先自动继承平台安装包 `.skill-bundle-manifest.json` 源地址，并补充高频深水区故障指纹速查指引。

### 修改点

- 规范化 `SKILL.md` `metadata.version`（`0.1.1`）与 `references/changelog.md` 四段式版本记录。
- `scripts/pitfall_cli.py` 移除硬编码内网 IP，改为按 `ST_URL` → `KERNELSCOPE_URL` → `.skill-bundle-manifest.json` (`origin` / `serverUrl`) → `http://127.0.0.1:8088` 顺序自动解析中台地址。
- 在 `SKILL.md` 补充 `dlsym` `DT_NEEDED` 符号劫持、PTA `OpCommand` 死锁、`ACLGraph` 捕图直发乱序与 A5 `HIXL 103901` 四类高频故障指纹速查与相邻技能联动说明。

### 影响与兼容性

完全兼容既有 `pitfall_cli.py` 全部子命令，零外部依赖，通过平台一键安装脚本下发时自动继承内网服务源地址。

### 验证

通过 `python -B scripts/pitfall_cli.py --help`、`env-info` 本地冒烟测试与 `skillctl.py validate --release` 脱敏校验。

## 0.1.0 · 2026-12-26

### 变更动机

构建联动 `Nothing-98/team-infra-kb` 私仓与 `ST · InfraScope (/kb)` 避坑雷达的团队避坑检索与自动脱敏沉淀闭环。

### 修改点

- 新增 `scripts/pitfall_cli.py`：支持遇错先查（含 24h 节流自更新与离线缓存）、命中热度上报、自动采集 `git commit id`/叠加 PR、脱敏查重、GitHub 私仓自动建分支提 PR 优先与内网平台兜底上传。
- 确立「第一句给结论、严禁车轱辘话」写作规范。

### 影响与兼容性

首次建立，仅依赖 Python 3.8+ 标准库。

### 验证

本地检索、脱敏拦截与私仓索引联动验证通过。

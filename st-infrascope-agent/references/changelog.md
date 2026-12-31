# st-infrascope-agent 版本记录

## 0.2.6 · 2026-12-25

### 变更动机

统一 ST · InfraScope 效能中台（整合 Feature Radar 与 KernelScope）的三级渐进披露查询接口（MCP 原生工具与便携式 `st-cli.mjs`）。

### 修改点

- 收录 L0~L2 渐进披露 MCP 工具链（`st_catalog`、`st_context_pack`、`st_search`、`st_list_runs`、`st_inspect`、`st_compare`）与随包 `scripts/st-cli.mjs` CLI 说明。

### 影响与兼容性

兼容本地 `:8088` 与内网 `ST_URL`，需要 Node.js 22+ 运行 CLI。

### 验证

通过 `skillctl.py validate` 规范检查。

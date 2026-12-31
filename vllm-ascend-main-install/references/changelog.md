# vllm-ascend-main-install 版本记录

## 0.1.0 · 2026-12-30

### 变更动机

将 Wave 1~13 源码联编、多 PR 叠栈与自定义算子（AscendC / CATLASS / 自定义 OPP）构建中反复踩过的“洁净树漏编 `.so` 静默回退、跨分支缓存串用、`DT_NEEDED (libopapi.so)` `dlsym` 递归符号劫持、`dav-c220-vec` 架构标志错配与 `.ascend.meta` 宏静默空操作”五大高危编译坑系统融入构建与验收门禁。

### 修改点

- 升级 `SKILL.md` 与 `references/artifact-and-pr-validation.md`：确立四大编译缓存隔离、洁净树 `.so` `SHA256SUMS` 防静默回退、`ASCEND_CUSTOM_OPP_PATH` `DT_NEEDED` 递归劫持与同名 vendor 遮蔽审计、`dav-c220-vec` / `.ascend.meta` 编译核验及多 PR 生产者→消费者契约闭合五大门禁。
- 增强 `scripts/verify_vllm_environment.sh`：向后兼容新增 CANN 版本号、4 项编译缓存隔离变量回显，以及在存在 `readelf` 时自动扫描 `ASCEND_CUSTOM_OPP_PATH` 中 `libcust_opapi.so` 误链基础 `libopapi.so` 的高危告警。
- 更新 `agents/openai.yaml` 中文交互入口描述。

### 影响与兼容性

保持既有 4 个 Shell 脚本环境变量接口 100% 向后兼容，零硬编码版本、IP 或私有凭据。

### 验证

通过 `skillctl.py validate --release`、`test_skillctl.py` 全套单测及脚本语法/脱敏检查。

## 0.0.1 · 2026-12-16

### 变更动机

将以下工作流程纳入仓库，便于独立安装和复用。

### 修改点

- 在容器中配置并验证 vLLM 与 vLLM-Ascend 主线源码安装。

### 影响与兼容性

首次收录，无旧版本迁移要求。请按 SKILL.md 准备运行环境。

### 验证

已核对技能名称、版本和脚本语法。未进行真实集群或平台联调。

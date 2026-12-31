# discover-vllm-ascend-runtime 版本记录

## 0.1.0 · 2026-12-30

### 变更动机

将多轮线上精度/性能排障与异构盲审中沉淀的“进程级 `/proc/<pid>/maps` 动态库 SHA-256 与 `(deleted)` 悬空旧库识别、多 OPP Vendor 遮蔽审计、运行期模型类名改写/CANN 补丁白名单失配取证、物理卡异构核数核查以及单机隔离卡 Mooncake HIXL 本地通信路径核查”融入只读运行态发现规约，并兼容容器内本机零依赖直跑。

### 修改点

- 升级 `SKILL.md`：支持容器内本机直查与跨机 SSH 双模式；扩充 Worker 进程级动态库映射核验、物理 NPU 核数同构性快照、运行期类名/CANN 版本白名单核对及 Mooncake `ascend_local_comm_res_path` 本地通信拓扑取证。
- 升级 `references/native-load-evidence.md`：新增零副作用的 `/proc/<pid>/maps` 算子动态库 SHA-256 与 `(deleted)` 悬空旧库只读探测脚本模板，规范白名单环境变量过滤与跨节点哈希对账。
- 更新 `agents/openai.yaml` 中文交互入口描述。

### 影响与兼容性

完全保持 `VLLM_ASCEND_RUNTIME_CONTEXT` `schema_version: 1` 字段结构向后兼容，全程只读零副作用、零敏感凭据输出。

### 验证

通过 `skillctl.py validate --release`、`test_skillctl.py` 全套单测及脱敏扫描。

## 0.0.1 · 2026-12-16

### 变更动机

将以下工作流程纳入仓库，便于独立安装和复用。

### 修改点

- 只读探测运行中的 vLLM-Ascend 服务与运行环境。

### 影响与兼容性

首次收录，无旧版本迁移要求。请按 SKILL.md 准备运行环境。

### 验证

已核对技能名称、版本和脚本语法。未进行真实集群或平台联调。

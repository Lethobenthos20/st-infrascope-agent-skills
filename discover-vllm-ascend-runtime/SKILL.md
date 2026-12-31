---
name: discover-vllm-ascend-runtime
description: >-
  只读探测运行中的 vLLM-Ascend 服务与容器运行态环境，输出证据可追溯的 VLLM_ASCEND_RUNTIME_CONTEXT：覆盖真实 Worker 进程导入的 vLLM/vLLM-Ascend 路径与 Commit、/proc/<pid>/maps 已加载自定义 .so 与 OPP 动态库 SHA-256（拦截 deleted 悬空旧库与符号遮蔽）、CANN 版本与物理 NPU/Die 核数同构性、PD/Mooncake/HIXL 拓扑（含单机隔离卡本地通信路径）、投机解码与 Prefix Cache 重置能力。适用于性能压测、采集或排障前的零侵入环境摸底。
metadata:
  version: "0.1.0"
---

# 运行态环境与动态库取证探测 (`discover-vllm-ascend-runtime`)

在不改动运行中服务、不重装包、不重启任何进程的前提下，对目标 `vLLM-Ascend` 服务执行只读运行态体检，产出一份字段全部带证据溯源的 `VLLM_ASCEND_RUNTIME_CONTEXT`（兼容本机/容器内直查，跨机探测可选配合 `connect-servers`）。

## 标准只读探测流程

若同一任务内服务身份、配置、拓扑和二进制均未变化，可直接复用已采集的上下文并仅刷新待核字段，无需每次重复扫全集群。

1. **严禁使用历史记忆兜底**：按「本次显式传入参数 → 运行中进程实时观测事实 → 安全推导值」合并信息，**绝不拿历史 IP、旧容器名、旧端口或侧旁未挂载源码目录充当当前运行目标**。
2. **锁定真实 Worker 进程（而非外层启动脚本）**：交叉核对监听端口、`/v1/models` 响应、容器元数据与 `EngineCore / WorkerProc` 进程的真实 `PID`、`starttime`、`argv` 与 `cwd`。
3. **进程级 Python 包与原生动态库 `/proc/<pid>/maps` 指纹取证**：
   - 检查运行中 Worker **实际加载**的 `vllm` 与 `vllm_ascend` 路径、版本与 Git Commit（而非宿主机/容器旁路闲置目录）；
   - 涉及自定义算子、多 OPP Vendor 或怀疑“改码未生效”时，必按 [原生动态库与符号映射取证规约](references/native-load-evidence.md) 读取 Worker 的 `/proc/<pid>/maps`：核算 `_C_ascend*.so`、`libcust_opapi.so`、`libcust_opmaster*.so`、`*_ext.so` 的物理路径与 SHA-256，当场识别 **`(deleted)` 内存悬空旧库**、**内置同名 Vendor 遮蔽**以及**运行期模型架构名改写 / CANN 补丁号白名单失配**。
4. **物理 NPU / Die 同构性与编译缓存环境核查**：
   - 记录可见物理卡真实型号（如核验是否混入 `9362` 20-AIC 与 `9382` 24-AIC 异构卡）、CANN 精确补丁号（如 `9.3.0.P036`）、`HCCL_BUFFSIZE` 与 `TASK_QUEUE_ENABLE` 状态。
5. **推导单实例 / PD 分离与 Mooncake 通信拓扑**：
   - 从生效启动参数与运行日志提取 `dp_size / tp_size / ep_size`、P/D 节点角色及 `kv_transfer_config`（如 `Mooncake / HIXL / MMC` `load_async` 状态；单机单卡/双 Die 隔离部署时重点核查是否显式配置 `ascend_local_comm_res_path` 走 `PEER2PEER`，避免默认走 `PEER2NET` RoCE 触发 `HIXL 103901`）；无法证实的字段填 `null` 并记入 `evidence_gaps`，严禁猜测补全。
6. **投机解码、`DEV_MODE` 与 `NO_PROXY` 契约**：
   - 从生效 `speculative_config` 确认 `mtp / dspark` 状态；
   - 核实 `VLLM_SERVER_DEV_MODE` 与 `POST /reset_prefix_cache` 端点（注意：实际发送重置请求会清空缓存状态，仅在调用方即将建立新评测基线且明确要求时才探测，否则标 `probe_performed: false`）；
   - 汇总 `localhost`、代理与全部 P/D 节点生成 `NO_PROXY / no_proxy` 清单，按 [运行态上下文契约](references/runtime-contract.md) 输出 JSON/YAML。

## 只读安全边界

- 全程零副作用（不装包、不改启动脚本、不杀进程、不在探测阶段私自发推理压测或篡改 `ASCEND_CUSTOM_OPP_PATH` 顺序）。
- 端口监听或旧日志文件存在 ≠ 服务就绪；必须明确区分「配置声明值」「进程实测值」与「未证实缺口（`evidence_gaps`）」。

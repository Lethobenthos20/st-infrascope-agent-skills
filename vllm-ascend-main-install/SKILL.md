---
name: vllm-ascend-main-install
description: >-
  在容器或宿主机配置、联编并验证 vLLM 与 vLLM-Ascend 源码及自定义算子构建（支持指定分支/Commit/多 PR 叠栈、代理配置、CANN 兼容性核验、COMPILE_CUSTOM_KERNELS=1、独立 AscendC/CATLASS 扩展编译、四大编译缓存隔离与 OPP 动态库符号劫持防呆校验）。不负责自动拉起线上推理服务或压测。
metadata:
  version: "0.1.0"
  short-description: 配置与验证 vLLM / vLLM-Ascend 双仓源码及自定义算子联编
---

# vLLM / vLLM-Ascend 源码与自定义算子联编 (`vllm-ascend-main-install`)

本技能将 **人工版本决策**（镜像选型、目标分支/PR 栈、补丁范围与清理授权）与 **确定性构建验收动作**（代理导出、双仓配套同步、源码+自定义核编译、四大缓存隔离及二进制/符号加载防伪门禁）严格解耦，兼容容器内本机直跑与跨机（可选配合 `connect-servers`）执行。

## 标准分阶段构建流程

按任务诉求执行所需阶段；优先复用已授权且工具链匹配的既有容器，仅在确需时配置代理或新建容器。**源码构建任务的终点是构建产物与导入/符号契约验收通过**，不擅自启动模型推理服务或执行压测。

1. 动手前先读 [分阶段执行参考](references/workflow.md)；若涉及多 PR 叠栈、自定义算子包（OPP / `*_ext.so`）、增量复用或动态库符号冲突，必读 [构建产物、OPP 符号与 PR 叠栈防伪验证](references/artifact-and-pr-validation.md)。
2. **环境前检（只读）**：在目标容器（远端机器可配合 `connect-servers`）核查物理 NPU 型号与各卡核数同构性（`npu-smi info`，严防 `9362` 20-AIC 与 `9382` 24-AIC 混编混跑）、CANN 根目录及 `opp/version.info`、Python、`torch` 与 `torch_npu` 版本。
3. **代理与容器边界**：需要代理拉取 GitHub 源码时，在当前 Shell `source scripts/configure_proxy_env.sh`（绝不把凭据落盘写入全局配置）；新建容器时显式挂载所需 NPU 设备、CANN/驱动目录与独立工作树目录。
4. **锁定双仓配套提交与 PR 叠栈**：
   - 解析目标 `vLLM-Ascend` 分支/Tag/Commit/PR；若为 `main` 且未显式指定 `vLLM` 提交，必须读取 `.github/vllm-main-verified.commit` 锁定经验证配套的 `vLLM` commit（严禁盲拉未验证的“最新” `vllm main`）。
   - 叠加多个 PR 或本地补丁前，先在干净副本执行 `git apply --check --index`（多补丁组合验证正反向无冲突），记录双仓 `HEAD` 与 `git diff --stat`。
5. **隔离四大编译/JIT 缓存（防命中陈旧二进制）**：
   切换分支、重排 PR 栈或更换 CANN 补丁后，必须按当前构建工作树隔离或清空 `TORCHINDUCTOR_CACHE_DIR`、`ASCEND_CACHE_PATH`、`TRITON_CACHE_DIR`、`VLLM_CACHE_ROOT` 四项缓存目录。
6. **同步与编译**：
   - 加载 CANN 环境（`source $CANN_HOME/bin/setenv.bash`），运行 `scripts/sync_vllm_sources.sh` 同步源码与子模块（该脚本不擅自装包或改码）；
   - 编译 `vLLM`：`VLLM_TARGET_DEVICE=empty python -m pip install -v -e . --no-deps --no-build-isolation`；
   - 编译 `vLLM-Ascend` 及内置自定义核：`COMPILE_CUSTOM_KERNELS=1 python -m pip install -v -e . --no-deps --no-build-isolation`（仅在跨同构机器显式复用已验证构建缓存时才设 `COMPILE_CUSTOM_KERNELS=0`）；
   - 若含独立 C++ / AscendC / CATLASS 自定义扩展，核对编译标志并校验产出 `.so` 的 `SHA256SUMS`。
7. **构建后五重防伪验收**：运行 `scripts/verify_vllm_environment.sh` 并按下方门禁核对 import 路径、双仓 HEAD、自定义 `.so` 存在性与 OPP 符号绑定；遇错保留第一处真实编译报错现场，严禁擅自升级 `torch` 抹平 `pip check`、删 Docker 数据或改动宿主机 CANN/驱动。

---

## 编译与自定义算子联编五大防坑铁律（必查门禁）

1. **严防“洁净树漏编 `.so` → Python 静默 Fallback”暗桩**：
   许多自定义算子包装层在找不到 `*_ext.so` 时会静默回退原慢路径（`0` 报错，但线上吞吐暗跌或修复补丁 `0` 次触发）。构建收尾必须生成并核对全部目标 `.so` 的 `SHA256SUMS`，并在独立 Python 进程显式 `ctypes.CDLL` / `torch.ops.load_library` 验证加载成功。
2. **严防 `ASCEND_CUSTOM_OPP_PATH` `DT_NEEDED (libopapi.so)` 递归符号劫持与同名 Vendor 遮蔽**：
   - 自定义或第三方 `libcust_opapi.so` **严禁将基础 `libopapi.so` 列入 `DT_NEEDED`**——否则 `dlsym` 会顺着依赖树递归截获原生 `aclnnGroupedBiasSparseAttention` 等符号，架空 `libopapi_transformer.so` 导致服务吐满屏 `!!!!`；构建后必须用 `readelf -d` 审计 `NEEDED` 并用 `dladdr` 核验目标符号绑定的物理 `.so`；
   - 镜像内置 vendor 与自编 vendor 重名时会按 `ASCEND_CUSTOM_OPP_PATH` 顺序静默遮蔽；改动多模板特化算子（如 5 分支模板核）必须全目录 `grep` 改齐全部实例。
3. **AscendC 架构标志与 `.ascend.meta` `L2_CACHE_HINT` 编译门禁**：
   - 910B/A3 纯 Vector 算子（`KERNEL_TYPE_AIV_ONLY`）**必须传 `--cce-aicore-arch=dav-c220-vec`**（误传 `dav-c220` 会按 1:2 MIX 模式拉起双倍 96 个 AIV 子核导致 `task>=48` 并发踩踏）；
   - 使用 `SetL2CacheHint` 绕过 L2 时必须确认编译期同时激活 `-DL2_CACHE_HINT` / `__NPU_DEVICE__` 且产物 ELF 含 `.ascend.meta` 段（否则 `tikcfw` 默认退化为空操作）。
4. **多 PR 无文本冲突 ≠ 语义契约闭合**：
   `git apply --check` / `MERGEABLE` 通过后，仍须沿 `producer → metadata 字段/生命周期 → consumer` 核查上游新增字段是否被旧 PR 覆盖遗漏。
5. **`pip check` 仅作只读诊断，严禁盲目重装 `torch / torch_npu`**：
   昇腾基础镜像常带定制版 `torch_npu` wheel，任何 `pip install` 必须带 `--no-deps --no-build-isolation`，防止把镜像匹配好的 `torch` 覆盖成公版 CPU/CUDA 包。

## 内置确定性辅助脚本（零硬编码版本与凭据）

- `scripts/configure_proxy_env.sh`：`source` 注入当前 Shell 代理与 `NO_PROXY`，不写任何持久化凭据。
- `scripts/sync_vllm_sources.sh`：拉取指定分支/Tag/Commit/PR、子模块并自动解析 `.github/vllm-main-verified.commit`。
- `scripts/install_vllm_ascend_main.sh`：参数化端到端同步+源码联编脚本（支持 `INSTALL=0` 仅同步预检）。
- `scripts/verify_vllm_environment.sh`：一键核对 Python 包实际导入路径、双仓 HEAD/dirty 状态、CANN 版本、4 项编译缓存隔离变量、OPP 检索顺序与 `DT_NEEDED` 隐患。

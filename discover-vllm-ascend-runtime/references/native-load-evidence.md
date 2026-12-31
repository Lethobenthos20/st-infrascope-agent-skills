# 原生动态库、OPP 优先级与进程内存映射取证 (`native-load-evidence`)

用于排查“代码已合入/编译已通过，但线上精度或性能表现像没生效”、多 OPP Vendor 冲突、跨节点二进制不一致或第三方动态库符号污染。全程严守只读边界。

## 五步取证法

1. **锁定真实计算 Worker PID**：从目标服务端口/容器树向下定位实际持卡的 `VLLM::Worker_*` / `EngineCore` 子进程（记录 `host/container`、`pid`、`starttime`、`role/rank`、`cwd`）；外层 bash 或新开的交互 `python3` shell 不能代表服务进程内存态。
2. **采集 `/proc/<pid>/maps` 真实加载动态库与 SHA-256**：
   在目标容器内对运行中 Worker 执行只读快照（仅输出算子/框架相关 `.so`，严禁转储含密钥的全量 `environ`）：
   ```bash
   python3 - "$WORKER_PID" <<'PY'
   import hashlib, os, pathlib, sys
   pid = sys.argv[1]
   keys = ("vllm_ascend", "_C_ascend", "cust_op", "opapi", "_ext.so", "catlass", "msd_", "tilelang")
   seen = set()
   for line in open(f"/proc/{pid}/maps", encoding="utf-8", errors="replace"):
       parts = line.strip().split(None, 5)
       if len(parts) < 6:
           continue
       path = parts[5]
       if path in seen or not any(k in path for k in keys):
           continue
       seen.add(path)
       clean = path.removesuffix(" (deleted)")
       deleted = path.endswith(" (deleted)")
       sha = "UNREADABLE_OR_DELETED"
       if not deleted and os.path.isfile(clean):
           sha = hashlib.sha256(pathlib.Path(clean).read_bytes()).hexdigest()[:16]
       print(f"{'DELETED' if deleted else 'ACTIVE ':7s}  sha256={sha}  {path}")
   PY
   ```
   - 若出现 **`DELETED`（`path (deleted)`）**：说明磁盘上的 `.so` 在服务启动后被重编覆盖，**内存里跑的仍是旧二进制**，严禁拿磁盘新文件哈希冒充运行态身份！
   - 若预期自定义 `*_ext.so` 未出现在 maps 中：区分“懒加载算子尚未触发首次前向（记 `UNKNOWN/LAZY_UNLOADED`）”与“路径缺失已被 Python `try/except` 静默 fallback 到慢路径”。
3. **审计 `ASCEND_CUSTOM_OPP_PATH` 优先级与同名 Vendor 遮蔽**：
   - 读取 `/proc/<pid>/environ` 中的 `ASCEND_CUSTOM_OPP_PATH`、`LD_LIBRARY_PATH`、`LD_PRELOAD`、`TASK_QUEUE_ENABLE`（仅过滤这几个白名单键，绝不打印 Token/密码）；
   - 按冒号切分顺序检查是否存在镜像内置同名 vendor 排在自编 vendor 之前遮蔽新核，或某个 vendor 的 `libcust_opapi.so` `DT_NEEDED` 误链了基础 `libopapi.so`。
4. **排查“运行期架构类名改写”与“CANN 补丁白名单失配”两类隐蔽 `0` 命中**：
   - 核对日志生效模型类名（例如配置写 `Qwen4ForCausalLM / qwen4_moe_text`，框架运行期内部重映射为 `qwen4_exp_text`，导致只匹配旧名的自定义算子分派器 `0` 次命中）；
   - 核对 `opp/version.info` 精确补丁号（如升级至 `9.3.0.P036` 后，旧代码硬编码仅放行 `P253` 会静默关闭优化回退 `AI_CPU`）。
5. **跨节点 / 跨 P-D 角色哈希对齐**：
   - 多机 PD 或多卡 EP 部署下，对比 P 各节点与 D 各节点 `mapped_libraries` 的 SHA-256 及各物理卡真实核数（拦截某台节点漏同步 `.so` 或混入异构核数物理卡）。

## 结构化附件格式

调用方需要独立取证附件时，保存为 `native-load-evidence.json`（包含 `process_identity`、`role`、`observed_at`、`configured_search_order`、`mapped_libraries[{path,hash,deleted,gap}]`、`node_differences`、`evidence_gaps`），并在 `VLLM_ASCEND_RUNTIME_CONTEXT.evidence` 中引用，保持 `schema_version: 1` 兼容。

# 构建产物、OPP 动态库符号与 PR 叠栈防伪验证

在叠加多个 PR/补丁、编译自定义算子包（`ASCEND_CUSTOM_OPP_PATH` / `*_ext.so`）、排查“编译 exit 0 但运行未生效/符号错乱”或跨容器复用构建产物时必读。

## 1. 四大编译缓存隔离（切换分支 / PR / CANN 必做）

编译或启动验证进程前，将四大 JIT 与算子缓存绑定到当前独立工作树（防止跨分支串用旧 `.o/.so`）：

```bash
export CACHE_TAG="$(git -C "$VLLM_ASCEND_DIR" rev-parse --short HEAD)"
export TORCHINDUCTOR_CACHE_DIR="$WORK_ROOT/.cache/$CACHE_TAG/inductor"
export ASCEND_CACHE_PATH="$WORK_ROOT/.cache/$CACHE_TAG/ascend"
export TRITON_CACHE_DIR="$WORK_ROOT/.cache/$CACHE_TAG/triton"
export VLLM_CACHE_ROOT="$WORK_ROOT/.cache/$CACHE_TAG/vllm"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$ASCEND_CACHE_PATH" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
```

## 2. 生成链、`.so` 指纹与 OPP 符号劫持审计

`pip install` 或 `cmake --build` 返回 `0` 仅代表编译通过，**绝不等于目标 `.so` 已产出且符号绑定正确**：

1. **洁净树 `.so` 清单与 `SHA256SUMS` 锁死**：
   - 沿 `OpDef / host / kernel → 编译 .so → INI/JSON 注册 → 安装路径 → Python import 加载` 逐级核查；修改代码生成器或缩短算子列表时，检查下游生成文件是否含 `O_TRUNC`（防旧尾部残留）。
   - 对所有预期产出的自定义 `.so` 执行 `sha256sum` 归档 `SHA256SUMS`，杜绝因洁净树漏编子目录 `.so` 触发 Python 静默 fallback。
2. **`ASCEND_CUSTOM_OPP_PATH` `DT_NEEDED` 递归符号劫持检查（血泪高危项）**：
   - 检查每个 vendor 下的 `op_api/lib/libcust_opapi.so` 是否错误链接了基础 `libopapi.so`：
     ```bash
     for so in $(echo "${ASCEND_CUSTOM_OPP_PATH:-}" | tr ':' ' '); do
       [[ -f "$so/op_api/lib/libcust_opapi.so" ]] && {
         echo "=== $so/op_api/lib/libcust_opapi.so ==="
         readelf -d "$so/op_api/lib/libcust_opapi.so" | grep NEEDED || true
       }
     done
     ```
   - 若第三方 `libcust_opapi.so` `NEEDED` 了基础 `libopapi.so`，运行时 `dlsym` 会沿依赖树递归抢注原生算子（如 `GBSA`）符号，架空 `libopapi_transformer.so`。构建验收时可在隔离进程用 `ctypes` + `dladdr` 核验关键 `aclnn*` 符号真实落入的物理 `.so` 路径。
3. **AscendC 架构与 `.ascend.meta` 段核验**：
   - 纯 AIV 核构建日志必须确认 `--cce-aicore-arch=dav-c220-vec`（非 `dav-c220`）；
   - 若启用了 `dav-c220` `SetL2CacheHint`（`+8 TiB` 双页表旁路），用 `readelf -S <kernel.o/.so> | grep ascend.meta` 确认元数据段已实际发射（未传 `-DL2_CACHE_HINT` 时宏静默退化为空操作）。
4. **NFS / 共享盘动态库热覆盖风险**：
   - 切勿直接覆盖运行中服务正在 `mmap` 的共享盘 `.so`（会引发进程 `SIGBUS` 或 `(deleted)` 悬空映射身份不明）；始终在独立工作树或原子替换路径下编译并重启/新开验证进程。

## 3. 多 PR 叠栈（Stacked PRs）零冲突与语义契约核验

1. **冻结集成身份**：固定记录 `base_commit`、各叠加 PR 编号与各自 `HEAD SHA`、应用顺序及最终 `git diff --stat`。
2. **组合顺序与反向预检**：多独立特性补丁合龙前，在干净基点副本做 `git apply --check --index`（含反向 `-R` 检查），确认零文本冲突、零重复辅助函数定义。
3. **生产者 → 消费者语义闭合**：无文本冲突不代表语义兼容（历史曾出现无冲突 rebase 漏掉上游新增的 `attn_metadata` 生产者字段，导致消费者运行期崩 `NotImplementedError` 或读 `None`）；必须沿 `producer → metadata 存储/图更新 → consumer` 跑一次真实命中目标设备分支的最小前向验证。

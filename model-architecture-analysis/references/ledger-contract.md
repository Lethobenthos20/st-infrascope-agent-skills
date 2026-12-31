# 显式张量账本契约 v1

`architecture_math.py` 是离线算术辅助：把已经核对的 shape/dtype/副本关系转成可复核小计。它不获取模型、不读取任意 config/index，不自动推断并行策略，不生成 HTML，也不验证 SVG 或数值正确性。

见 [合成输入](../assets/example-ledger.json)。顶层字段：`schema_version:1`、`entries:[]`；可选 `delta_cases:[]`、`compression_cases:[]`。

## entries

| 字段 | 含义 |
|---|---|
| name | 展示名 |
| storage_id | 唯一存储身份；共享别名重复此 ID，其他定义需完全一致 |
| kind | weight / cache / buffer；只有 weight 计入参数 |
| scope | 如 unique-model / rank0 / reference-cache；每组独立汇总，不能跨口径相加 |
| placement | cpu / npu / unknown；未知归独立组，不假定在设备上 |
| shape | 正整数数组；`[]` 表示 scalar，`null` 表示形状未知 |
| bits | 元素存储位宽 1..64；未知 `null`，BF16/FP16=16、FP32=32 |
| count | 默认 1，相同 shape 的张量个数/副本数；须显式填写，不自动乘层数或除 TP/EP |
| overhead_bytes | 默认 0，每个张量的已知额外存储（scale/zero/padding 等）；0 只表示本次未加入，不表示实际不存在 |

storage_id 在整份文件中唯一；global 和 per-rank 是不同口径，使用不同 ID。不同 placement、不同层或实际副本也使用不同 ID 或 count，不用 alias 抹掉真实副本。相同 ID 字段不一致会拒绝，避免悄悄去重错误。

`storage=count×(ceil(prod(shape)×bits/8)+overhead_bytes)`，每个张量分别做字节取整。缓存、buffer 的 elements 不算权重参数；已知 shape 但未知 bits 仍能计算参数，storage 为 null。

输出 groups 提供已知参数与已知 bytes/GB/GiB 小计、完整性与未知对象列表。**complete 只表示输入项可计算，不表示覆盖完整模型或实际内存峰值**。参考 raw 历史和目标 ring 是替代方案，放不同 scope。物理分配若未知，就用单独的未知条目或只报告逻辑载荷；不要将“有效载荷+同对象完整分配”相加。

## 其他检查

`delta_cases` 每项含 name、state `[B,Hv,Dk,Dv]`、query `[B,T,Hq,Dk]`。要求 batch/key-width 相同且 Hv/Hq 为正整数；输出 `[B,T,Hv,Dv]`。仅适用于均匀头映射，不证明递推公式或因果性正确。

`compression_cases` 每项含 name、past（≥0）、current（>0）、ratio（>0）。从 token 1 起不重叠完整块，输出每个新 token 的完成块数、尾 token 数和新闭合块区间。它不模拟实际 raw ring、滑窗、重叠压缩或 partial pooling，不推出物理容量。

## 运行

```text
python -X utf8 scripts/architecture_math.py --input assets/example-ledger.json --output <工作目录>/audit.json
```

先备份已有输出，再按需加 `--overwrite`；输入文件不能用作输出。核算结果链接回 shape 来源和 dtype/副本假设，不能用脚本运行成功取代证据审查。

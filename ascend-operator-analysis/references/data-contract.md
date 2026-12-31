# 规范化输入与基础工具


`scripts/profile_math.py` 只依赖 Python 标准库，不自动猜测厂商 CSV 字段、层序或 cache 语义。先在本次工作区编写适配器，将一份 capture 的一段同 rank、同 clock 窗口转成以下 JSON。实际版本字段名与单位需核对；原始字段可保留在 `source`、`pmu_raw` 中。

```json
{
  "id": "capture-rank0-step",
  "metadata": {"hardware":"已核实型号", "rank":0, "source_sha256":"实际文件哈希", "window_kind":"complete-cycle", "boundary_evidence":"实际边界证据"},
  "window_ns": ["1000000", "1100000"],
  "events": [{
    "id": 2, "start_ns":"1001000", "duration_ns":"5000",
    "type":"Attention", "name":"实际 kernel 名", "category":"compute", "stream":"3",
    "source":{"file":"原始文件路径", "record":2, "task_id":"17"},
    "shape":{"input":"已核实 shape", "dtype":"BF16"},
    "cache":{"access":"R", "object":"KV pages", "evidence":"实际代码或参数证据"},
    "pmu":{"aic_mac_ratio":"0.1", "aic_mte2_ratio":"0.8", "aicore_time(us)":"4"}
  }],
  "layers":[{"id":"local-1", "type":"attention", "scope":"main", "rows":[2], "complete":true}],
  "stages":[{"id":"s1", "name":"注意力", "layer_id":"local-1", "rows":[2], "evidence":"架构映射依据"}]
}
```

上例只演示 schema，不是实测数据或完整性能分析。`metadata.source_sha256` 是可选来源标识，helper 不要求计算它；可使用文件路径、采集身份和原始记录定位，已有哈希则保留。完整可执行合成数据见 [example-profile.json](../assets/example-profile.json)。

## 字段规则

- `window_ns` 两端和事件绝对开始/持续时间为整数 ns 的十进制字符串；适配器可调用 `to_ns(text,'us')`。本工具拒绝浮点时间和小于 ns 的隐式舍入；若源数据有更细精度，在适配器中明确统一舍入方式并记录最大误差。
- `id` 唯一；`source` 保留原始文件、记录号、TASK、stream 和已有采集标识等可追溯信息。空窗口可生成，但必须说明没有有效数据。
- `category` 必须显式取 `compute/layout/comm/transfer/mixed/scheduler/unknown`；事件仍可带独立 cache 标签。未确认类型用 unknown，不能推成 scheduler。
- `semantic:false` 是仅展示的上下文；scheduler 也不进有效统计。默认 semantic=true，未知算子仍纳入有效核时并单列未知。
- `cache` 可省略。R/W/RW 必须有 object 与 evidence；只有名称暗示可用 `?`，说明不确定原因。多个 cache 对象可写明在 object/evidence 中；需要结构化多对象时扩展适配器/模板并补测试。
- `pmu` 的规范键包含 `aic_mac_ratio`、`aiv_vec_ratio`、`aic_mte1/2/3_ratio`、`aiv_mte2/3_ratio`、`aic_scalar_ratio`、`aiv_scalar_ratio`、`aic_fixpipe_ratio`。AIC 权重键为 `aicore_time(us)`，AIV 为 `aiv_time(us)`。这些是适配后契约，**不保证原始导出使用相同拼写**。不要把 AIV 的指标塞入 AIC 权重。N/A 可省略或原样传入。
- `layers` 是架构映射结果，不是 helper 猜测结果。rows 唯一且不能跨层重复；不含 scheduler/context。scope 默认 main，可为 MTP 等。type 为子类，`parent_type` 可生成父类合计，所有子类需一致标父类；不要再传重复的父层。越界或 `complete:false` 层单列部分层，不进完整层均值。
- 事件继承所属层的 scope；无层映射的事件可显式给 scope，否则归为 unassigned。主模型/MTP 热点分别聚合。`share_pct` 以本 scope 有效核时为分母，`cycle_kernel_share_pct` 以全窗口有效核时为分母，两者都不是周期墙钟占比。事件与层的 scope 冲突时拒绝计算。
- `stages` 可选；每条需 id/name/rows/evidence，若有 layer_id，其 rows 必须是该层子集。各阶段的事件所有权不重复，但时间包络可以重叠。共享融合阶段用一个阶段表示，勿虚拆时长。

## 执行

在当前环境确定真实 Python 与技能目录，不写死作者路径。下面的 shell 参数都是示意相对路径；可在技能目录运行，或使用绝对路径：

```text
python -X utf8 scripts/test_profile_math.py
```

`--help` 查看 CLI。默认拒绝覆盖已有结果；先备份再用 `--overwrite`。无论如何都拒绝覆盖输入或模板。输出 JSON 中 `window_ns` 和原始 epoch 仍为字符串，事件 start_ns 是窗口内相对整数，安全用于浏览器。

基本输出有完整/部分层账本、层类型汇总、互斥类别核时、有效 Σduration/union、上下文核时、线性插值 p50/p95、同侧时间加权 PMU 及 Bound 候选。

新增输出：stages 的 `active_intervals_ns` 是相对窗口的合并区间，`span_ns/union_ns/gap_ns/kernel_sum_ns` 含义分别为包络/活跃并集/包络内空隙/核时；layer_types 给出 `representative_layer_id`（仅完整层）、`median_span_ns` 及父子关联。`hotspot_views` 提供 cycle、scope、layer_type 和 parent_type 视图；`denominator_ns` 固定为全周期有效核时，`view_sum_ns` 为该视图核时，行 `share_pct` 以视图为分母，`cycle_share_pct` 以全周期为分母。

精确 shape signature 包含 name/type/category、全部 shape 字段与 source.model_id。适配器把原始形状字段映射为 input/output/input_dtype/output_dtype/input_format/output_format/core/block/mix_block；原字段可并存。缺失键在 `missing_fields` 公开，缺失不等于可比；缺必要字段时禁用自动长尾判定并给 reason。每组有行引用、最长样本、分位数及 PMU；相同签名仍可能有路由/cache 状态差异。diagnostics 包含 Top5/Top10/Pareto、短任务、显式通信与非通信重叠和 cache 覆盖。concentration 的 share_pct 分母为当前 view；communication.window_uncovered_ns 为全窗口减本 view 活动并集，非 cycle 视图不能解释成设备空闲。`analysis_options.short_kernel_threshold_ns` 默认10000ns，严格小于阈值；融合通信不虚拆为显式通信。

可选 `report` 包含 title、summary、workflow、limitations、provenance；条目可使用 title/body/evidence。`events[].semantic_info` 包含 operation、meaning、inputs、outputs、evidence、confidence、optimization、limitations，由模型适配器编写，helper 原样保留。report 与 semantic_info 可有 `links:[{"label":"来源摘录","href":"source_excerpts/example.txt"}]`，仅引用随报告提供的相对文件，不含协议或父目录跳转。证据 JSON 可单独留存。生成可核验的 HTML 时，使用 scripts/report.mjs compile 和相同的标准采集输入。

## 工作台阶段和执行域

源数据用 executionScope 表达 main、mtp 或 periphery。层类型、阶段 ID 和兼容别名从所选模型本体读取，架构映射保留原始调用 ID 和窗口。编译结果的 capture.json 包含本体、规则、锁窗物理行、核时和 HTML 摘要。

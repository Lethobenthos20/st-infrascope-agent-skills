# 可检查的语义图账本 v2

`graph-ledger.json` 保存语义，不使用 box/lines/in/out 等几何字段代替张量。允许额外布局字段，但核验读取的是以下契约。

```json
{
  "schema_version": 2,
  "sources": [{"id":"S1","kind":"code","location":"model.py:10-20","revision":"sha-or-file-hash"}],
  "expected_layer_count": 2,
  "variants": [{"id":"dense","layer_indices":[0,1],"graph":"decoder","evidence":["S1"]}],
  "graphs": [{
    "id":"decoder", "scope":"decoder",
    "nodes":[
      {"id":"X","kind":"input","op":"hidden input","inputs":{},
       "outputs":{"x":{"tensor":"hidden_in","shape":["B","T",8],"dtype":"BF16","layout":"BTH"}},"evidence":["S1"]},
      {"id":"Y","kind":"output","op":"return","inputs":{"x":{"tensor":"hidden_in","shape":["B","T",8],"dtype":"BF16","layout":"BTH"}},
       "outputs":{},"evidence":["S1"]}
    ],
    "edges":[{"from":"X:x","to":"Y:x","role":"main"}]
  }],
  "tensor_checks":[{"name":"Wqkv","expected_shape":[24,8],"observed_shape":[24,8],"evidence":["S1"]}]
}
```

这个片段只演示格式，不是合格的 decoder。完整合成例见 [example-graph.json](../assets/example-graph.json)。`expected_layer_count` 只针对一个主栈；encoder/decoder双栈分别保存账本或用全局唯一编号并明确映射。附属子图不重复计主层。

## 节点和边

- kind 为 `input/output/operator/state/weight/composite`。operator 的 `formula` 写数学公式或准确操作语义；composite 的 `subgraph` 指向单独展开图，并提供 `bindings:{inputs:{父输入端口:子图input节点输出端口},outputs:{父输出端口:子图output节点输入端口}}`，例如 `{"inputs":{"x":"X:x"},"outputs":{"y":"Y:y"}}`。接口shape/dtype/layout一致，边界端口全部映射；tensor identity在子图作用域内可重命名。不能用“QKV+gate+norm+attention”复合框隐藏分支。
- inputs/outputs 是 `端口名 → {tensor,shape,dtype,layout}`。tensor 表示同一个逻辑值的身份；shape 采用整数与已声明符号。标量 `[]`，未知 `null`。tensor身份、shape、dtype、layout不兼容时必须有 reshape/cast/repeat/broadcast等转换节点，不能靠边连过去。
- 每个输入恰好一个生产者；相同输出可 fan-out。所有输出连接消费者或写 `disposition` 解释为何不再使用。未录入的张量不会被工具发现，仍需对照源码。
- 残差 Add 必须有原始skip和计算分支两个端口、两条边；多分支残差写出每一候选、权重来源、读与写。role 可用 main/residual/gate/state/weight；role 不改变运算语义。
- 参数可通过 weight 节点接入，或节点 `weights:["Wq"]` 引用顶层 `weight_catalog:{"Wq":{shape:[8,8],dtype:"BF16",evidence:["S1"],storage_id:"..."}}`；该catalog与参数账本对齐。两种方式均须在算子表显示。不要为可读性隐藏可训练的gate/norm参数。
- 持久状态拆成 `state_prev` 输入边界、read/update算子、`state_next` 输出边界，并附 `state_access:[{object,mode,version}]`。同刻图应为DAG，跨调用依赖在生命周期表中表达。当前token残差缓冲不等于跨token cache。
- 所有关键节点和shape断言有 evidence ID；shape expected来自配置公式，observed来自header，分别定位。源文件只写“官方代码”不够，需revision与行/符号。

## 从同一份账本生成图和表

1. 运行 `python -X utf8 scripts/export_operators.py --input <graph-ledger.json> --csv <operators.csv> --html <operators.html>`，导出 node ID、op、formula、inputs、outputs、weights、state_access、evidence。HTML片段可按图分组美化，内容保持同源。
2. SVG节点显示相同ID、op、最关键shape和R/W徽标。图中文字精简，公式、dtype变化和实现细节留在紧随其后的表中；不是把表缩小塞进图里。
3. 每个语义edge对应可见连线或明确的续接标签；每个可见节点可映射回语义node。几何锚点独立于语义端口。
4. `validate_report.py` 检查已录入的端口完整性、兼容性、变体编号、DAG和explicit shape assertions。符号需统一写法；它不做符号代数化简、不解析forward、不验证公式对错。
5. 对照源码逐段做人工遗漏检查，再渲染逐图复核。机器pass只属于工具输出中列出的scope。

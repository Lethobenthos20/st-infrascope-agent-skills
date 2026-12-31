# 整模型覆盖与完成条件

用户请求“分析某模型”时默认分析整模型。只有明确要求局部分析、格式样稿或某个公式时，才以局部结果结束。格式确认是质量检查环节，不是额外授权关卡；确认后继续原任务的全部范围。报告大、上下文长或单层图已经可读，都不是自动缩小范围的理由。

## 先列完范围，再选择代表层

从 config、权重前缀和 matching forward 建立以下路径，并用证据说明存在、缺失或未知：

1. 输入与嵌入：token / patch / frame / audio 入口、位置处理、条件输入或其他前处理边界。
2. 每个独立重复栈：text、vision、audio、encoder、decoder、diffusion stages 等按实际存在性分别计数和分组。每个栈使用自己的零基层号，不能把 vision 的第0层当成 text 的第0层冲突。
3. 所有执行变体：attention/mixer、Dense/MoE、norm/residual 顺序、状态读写、注入、共享、首层初始化、周期边界和末层收尾。按完整执行路径分组，不能只按 attention 名称分组。
4. 跨模块桥接与输出：projector/merge/scatter、encoder→decoder、最终归一化/head、MTP/draft 等。没有该模块时用依据说明不存在，不能静默遗漏或套用其他模型结构。

每种变体追一份完整输入到输出路径，相同结构的其余层以**位置列表、重复数和差异参数表**映射。不同结构不得借“代表层”省略。最后一层若与普通层执行相同，可复用层图，但仍须单独说明模型级最终合并/head 的输入来源。prefill/decode 或扫描循环体是执行模式/子图，不额外增加网络层数。

## 可复核覆盖计划

保存 `coverage-plan.json`。主栈用 `from_ledger_variants` 引用语义账本的 `expected_layer_count` 与全部 `variants`；禁止重写成样稿涉及的一个层。其他栈填写独立 count 与 variants；数字均须追到 config/构造函数/权重证据。

```json
{
  "schema_version": 1,
  "delivery_scope": "full_model",
  "stacks": [
    {"id": "text", "from_ledger_variants": true},
    {"id": "encoder", "count": 2, "evidence": ["CFG"],
     "variants": [{"id": "encoder-block", "layer_indices": [0, 1],
                   "graph": "encoder-block", "evidence": ["CODE"]}]}
  ],
  "components": [
    {"id": "projector", "presence": "present", "graph": "projector", "evidence": ["CODE"]},
    {"id": "draft", "presence": "absent", "reason": "配置关闭且构造路径与权重均无该模块", "evidence": ["CFG", "CODE"]}
  ]
}
```

以上只有 schema 示例，不能把两层 encoder 或模块存在性当模型默认值。单栈例见 [example-coverage-plan.json](../assets/example-coverage-plan.json)。`presence` 可以为 `unknown`，必须说明待核验项，此时完整性为 partial。用户明确要求局部时设置 `delivery_scope: partial` 和 `scope_reason`，但保留整模型清单以显示未覆盖项；局部产物永远不能得到整模型 pass。

## 从计划到实际报告

- 首页或概览给出覆盖矩阵：栈/变体、适用位置与数量、完整图、算子表、子图、状态说明、当前证据限制；链接到真正交付的章节。
- 每个变体至少有完整外壳图。使用 composite 时，链接到本报告内实际展开的子图；scan 的 `iteration.body_graph` 也必须展开。模块名或一句“参见实现”不能代替子图。
- SVG 的可见节点由 renderer 写入 `data-semantic-ref="graph:node"`；多个语义节点用 `|` 分隔。五列算子表的行内标记使用 `data-operator-ref`，由 `export_operators.py` 自动生成。自定义表保留相同标记，确保它们对应真实可见行。
- 执行 `validate_coverage.py`：主栈/其他栈位置恰好覆盖一次；递归追踪 composite/scan 子图；核对每个语义节点在实际 HTML 的 SVG 和算子表中出现。仅在 JSON 声明已完成、只有图标题、只导出独立 SVG 而未放进报告，均不能通过。
- 另外执行语义校验、全部图的连线检查与浏览器验收。覆盖检查只证明已声明清单与文件一致，不能发现清单本身漏掉的模块，也不证明公式、图的深度或实际可见性；仍须回溯源码和检查截图。

完成所有有证据可做的项目后再交付。证据不足的项给出具体缺口、影响和补证方法，继续完成其余模块，不能因其中一项未知就退回单层示例。最终答复报告实际覆盖和未完成范围，不把“已完成一层”写成“模型分析完成”。

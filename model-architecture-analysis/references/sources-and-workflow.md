# 来源与工作流

## 先建立分析边界

记录模型发布名、checkpoint/revision、分析日期、推理框架与目标后端 commit、硬件和精度。主模型、draft/MTP、视觉塔、音频模块、Ngram/PLE、embedding/LM head 分项注明是否启用、是否计入。不同模型之间的报告可以复用结构，不能把参考模型的节点、数字和层排列当作待分析模型事实。

默认产物：`<model>-analysis-report.html`、`diagrams/*.svg`、`evidence.json`、显式参数/缓存账本与计算输出、`verification.json`。按用户范围裁剪，不强制为小问题建立整套文件。更新已有报告时先建立带时间或版本的备份，保留图号与锚点；原始输入资料保持只读。

## 证据链

| 来源 | 适合支持 | 不足以单独支持 |
|---|---|---|
| 模型卡/论文 | 发布边界、训练目标、官方评测、设计意图 | 实际后端物理 cache、Ascend 吞吐 |
| config/模型配置类 | 维度、层数、默认选项、模块开关 | 某次服务的有效配置 |
| 参考 modeling 源码 | 公式、norm/激活、逻辑路径、参考缓存生命周期 | 融合后的 kernel 数或目标设备容量 |
| 目标后端源码 | 实现状态、布局、融合、分配、并行路径 | 未采集运行时的真实调用栈与耗时 |
| checkpoint tensor header | shape、dtype、权重清单 | 内存分配器峰值与实际通信开销 |
| checkpoint index | 张量名与分片位置 | 缺失的 shape/dtype；不能按分片数估参数 |
| profiling/有效启动参数 | 指定硬件、rank、负载下的实际执行 | 其他版本或负载的结论 |

来源记录至少含 `id、类型、URL/文件、revision或SHA256、定位（页/符号/行）、支持的结论、限制`。代码行需同时记录 commit；报告发布时间不能代替代码版本。冲突保留双方：例如“论文设计”“参考实现”“Ascend 实现”分列，不擅自合并。

非平凡公式与关键数字建立claim记录：`id / expression或value / symbols及shape / constants来源 / implementation分支 / source IDs及具体定位 / derivation / status`。一个来源ID只指向整个大类不足以证明具体缩放或边界规则；补字段/表达式/张量名。源码已经明确的scale应写出，跨后端数值等价尚未测试则单列，不把两者一起省略。

未知项记录 `id / 问题 / 已查证据 / 缺什么 / 影响的结论和情景 / 当前下界或条件式 / 解除条件`，并按 [architecture-discovery.md](architecture-discovery.md) 的A/B/C/D分类。未知workspace不妨碍计算已知状态的条件式；不可访问的源码不允许用前代结构补齐。

## 获取策略

先读取用户提供材料和已有本地代码，缺配置时只获取必要配置/源码/权重头。查看模型代码不需要默认下载全量权重，也不需要执行模型仓库中的任意代码。远程资料按来源要求读取官方原始内容；模型卡、论文或源码不可访问时说明影响，继续能够验证的部分。

固定所用版本，区分用户指定的参考版本与采集时实际版本。不要为得到“最新”实现自动覆盖本地代码；已有修改不重置。没有调用栈时可以用算子名、shape 和模型位置做架构推断，标出依据和置信度，不编造精确源码行归属。

## 工作记录与验收

先形成层类型/数量/位置表与模块范围，再逐类补细节；不机械复制每一层相同流程。发现特殊 PLE、跨层共享、MTP 或多模态插入时建立独立变体。公式结果与图、表使用同一份已核对数字。

verification 按 [report-contract.md](report-contract.md#验收闸门) 分项记录 `pass/fail/partial/not_run/not_applicable`、准确scope和证据；工具没有跑、页面没看过就不记 pass。总字节对账通过命名为checkpoint_payload_sum，不冒充全部参数、shape或部署核验。

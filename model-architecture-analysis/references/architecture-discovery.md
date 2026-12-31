# 从任意模型资料发现架构

## 先收集事实，再选择分析分支

1. 读取 config 的 `model_type/architectures/auto_map`、嵌套 text/vision/audio 配置、量化配置和 tokenizer/processor 配置；保存原文件与 hash。字段名是线索，执行顺序由 forward/loader 决定。
2. 权重存在时读取 safetensors header/index，分组张量前缀、shape、dtype 与实际载荷；不加载数 TB 权重。仅远程权重可用时使用服务支持的 header/range 接口或现成权重索引；遵守权限，不为摘要下载全模型。
3. 在同目录、官方仓库或模型卡定位 matching modeling code、configuration class、weight loader，再定位后端实现。固定 revision。config 的名称相似不能证明兼容；未知新模型不替换成前代。
4. 沿构造函数与 forward 建模块树，再用张量名称与 shape 检查它。将主模型、encoder/decoder、附属塔、projector、MTP、训练专用模块和量化辅助张量分开。
5. 建立层变体表：`id / module path / zero-based positions / repetition count / attention-or-mixer / FFN / residual shell / special injection / weight sharing / graph ID / evidence`。不只按 attention 类型分组；不同 dense/MoE、首末层、门控、共享方式也可能改变路径。
6. 每个变体挑一层追完整路径，检查所有例外层；核对 layer count 与实际张量前缀。生成位置条带，使周期、首层和特殊层一眼可见。“挑一层”是在每个等价类内复用，不能只挑整个模型的一层。按 [整模型覆盖](full-model-coverage.md) 对各独立栈分别计数，并将入口、桥接、head 和实际子图纳入交付计划。

## 三种资料条件

| 现有输入 | 立刻能做 | 仍需寻找/保留 |
|---|---|---|
| config + 全部 headers + matching code | 全结构、所有矩阵对账、完整语义图、逻辑状态公式 | 后端物理分配、fusion、workspace 和性能需要目标实现/运行证据 |
| config + headers | 模块候选、物理存储、投影尺寸约束、层重复关系 | forward 顺序、norm/位置/门控、cache 更新和 tied loader 语义；主动查匹配源码 |
| config only | 已声明字段、候选公式、支持的上下文配置与理论参数范围 | 字段默认值/别名、实际权重、packing、异常层、执行语义；不能把理论值写成权重核实值 |

缺失项分 `A 可由现有信息推导`、`B 可通过公开/本地源码补齐`、`C 必须目标运行测量`、`D 当前不可获得`。先完成 A、查找 B；C/D 列出影响与验证方法。用“未知”跳过能读到的源代码不算完成。

## 按实际模块选择展开路径

| 发现的骨架/模块 | 需要追踪的关键问题 |
|---|---|
| Dense decoder MHA/GQA/MQA | Q 与 KV 头数、head_dim、packed宽度、RoPE/QKnorm、mask与cache、FFN与两次残差 |
| MLA/latent/sparse/compressed attention | 低秩上下投影、解耦位置分支、索引器独立头数、选择/压缩公式、潜变量缓存 vs 展开KV、边界可见性 |
| Linear attention / Delta / SSM / hybrid | recurrent state 轴与dtype、更新和读出顺序、短卷积状态、门控来源、prefill chunk与decode等价关系；非方状态检查 |
| MoE | 路由分数/top-k/归一化/dispatch、专家 gate-up-down、shared专家/门、组合、专家并行及不均匀分配 |
| Encoder / encoder-decoder | 双向/因果mask，self vs cross attention，encoder输出生命周期，静态cross-KV与decoder-KV分开，tie关系 |
| 视觉/音频塔 | 输入patch/frame/time轴、卷积/位置编码、tower layers、pool/merge/downsample、projector到主干维度、token替换位置 |
| Diffusion / U-Net / DiT | 空间/时间尺度、conditioning/time embedding、block variants、skip/concat、cross-attention、采样调用边界；无证据不引入自回归KV |
| CNN / 其他模块 | 实际计算图、权重共享、空间尺寸公式、激活/工作区生命周期；用模块路径替代decoder模板 |
| MTP / draft / speculative | shared或独立embedding/head、外部hidden与token融合、step复用关系、训练目标 vs 实际推理路径、额外状态 |

此表是发现问题的索引，不是支持所有架构的自动解析器。新算子继续沿源码和权重建立计算图，不以某家族的默认公式强行填空。

## 必须显式交叉核对的形状

- `Wq/Wk/Wv/Wqkv`：PyTorch Linear 通常 `[out,in]`，后端可转置；打包宽度是各分支之和，GQA 不等于 `3*Hq*D`。若每支1536，则三支打包4608；这是检查范例，不是模型默认值。
- FFN：gate/up/down、bias、共享与 routed、latent入口/出口、专家数和top-k；用实际权重轴推导。
- embedding/head：词表padding、tie标志与loader alias同时查，config tie不自动证明checkpoint只有一份。
- 状态：head映射、Dk与Dv、FP32累积、卷积kernel是否含当前token、ring是否只分配窗口。
- 分片：global、rank-local与packed kernel三列；不能把加载到rank的shape反推成全局总量而不看loader。

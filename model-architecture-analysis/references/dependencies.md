# 依赖、参考来源与协作边界

## 必需与可选

| 项目 | 关系 |
|---|---|
| 本技能 SKILL.md 与 references | 核心工作流；安装整个技能目录 |
| Python 标准库 | 使用附带核算/回归脚本时需要；建议 Python 3.12 |
| 用户提供的论文、config、源码、checkpoint header | 分析证据；缺哪项明确影响，不要求下载全量权重 |
| model_analysis / ascend-model-analysis | 可选的方法与展示参考，不是运行时依赖 |
| MindIE 插件或知识/Profiler 工具 | 可选交叉核验，按当前可用工具和用户授权使用；不自动安装、激活或伪称调用 |
| ascend-operator-analysis | 有 profiling、需要实际耗时/时间线/PMU 时可组合使用 |
| SVG/HTML 渲染工具 | 导出 PNG 或视觉验收时按环境选择；记录未完成的验收 |

没有 `model_analysis` 或 MindIE 也能执行本技能：根据用户资料、固定版本源码和显式核算继续。不存在强制激活口令或某台机器的路径依赖。

## model_analysis 参考仓库核对

- 仓库：[gcw_hasgjVbP/model_analysis](https://gitcode.com/gcw_hasgjVbP/model_analysis)。
- 核对日期：2026-11-14。
- 核对 commit：`b4b1dc1b0f742da29f054c91086aac373134a19d`。
- README 描述了 Ascend 模型适配分析、架构/算子拆解、KVCache、量化与并行内存、官方部署比较等流程。
- 在该提交树中可见 `skills/ascend-model-analysis/SKILL.md`、`references/css-template.md`（位于该技能目录中）及 `.trae/skills/` 的对应副本。
- `transformers` 在该树中是 gitlink，指向 `281dd533060988a1de8d063c4c1ea72b304a2bb8`；普通克隆不代表已经取得其源码。本技能不依赖该子模块。
- 在该提交的跟踪文件路径中未发现 LICENSE/COPYING/NOTICE 命名的许可文件。这是该版本的文件检查结果，不代表对后续版本的判断。

本技能依据实际报告迭代需求独立编写，不分发上游 SKILL、CSS、报告、模型源码或子模块，也不把本仓库 MIT 许可证声明套到它们上面。需要进一步复用上游文件时，先核对该文件的许可与署名条件；仅链接参考来源无需把仓库作为依赖安装。

需要参考时可单独检出明确版本并读取必要文件；记录自己的实际 commit，不自动拉取覆盖已有分析。上游更新不会自动改变本技能的计算规则。

## 与现有技能的分工

2026-11-14 的连线修订按用户要求读取已安装 `ascend-model-analysis/SKILL.md` 与 `references/css-template.md`，采用平行投影分支、线上张量标注、Attention/FFN 分列及右侧虚线残差旁路等方法。本技能继续使用用户指定的 Qwen 页面 CSS 与自有 SVG 渲染器；显式张量连接点、独立输入端口和几何检查由本技能实现。参考文件提供 HTML/CSS 绘图约定，并不提供自动避障布线器。

本次使用本地已安装文件；远程页面读取超时，没有据此断言本地与最新仓库一致。实际文件指纹保留在分析项目的参考记录中，历史核对 commit 与本次本地文件检查分别记录。

已有 `ascend-model-analysis` 可继续用于它自己的适配报告流程。本技能采用不同名称，侧重从结构到完整层图、shape、跨调用状态和可复核账本的衔接，避免覆盖已有安装。

与 `ascend-operator-analysis` 联用时，共享层类型、节点/阶段 ID、cache 对象和版本证据；架构推断与测量数据保持标签区别。安装本技能不会额外安装其他插件或技能。

# ST · InfraScope Agent 技能包 · 全套严选精品包（14 合 1 · 全栈研发推荐） (套件 v0.4.1 · 960ab4449d1f)

- 默认工作台地址：`http://100.105.32.131:8088/`
- 发布日期：`2026-12-30`
- 组合包说明：覆盖算子调优、Triton/AscendC 核实现、7 步工业级 Infra-RSI 棘轮、白盒精度防线、上库精简检视门禁、双仓与自定义核联编、运行态动态库取证、团队避坑雷达、V3 物理核算与中台 MCP 全闭环。

## 包含技能 (14 项)
1. `ascend-operator-tuning` (v0.2.1)：昇腾算子调优总纲与 AscendC / 系统协同加速 — 浓缩 Wave 1~13 全栈冲顶经验：覆盖 CATLASS-MSD 零拷贝四位直读 W4A4 双引擎、MIX 纯 AIV 序言解绑、Lite-EP2 发送侧直方图消屏障、PTA C++ 异步发射黄金三定律、Host-UVA 107GB/s 前缀和均分及 26 类真机负优化反例。
2. `triton-ascend-optimize` (v0.2.1)：Triton-Ascend & TLA 核迭代提速与 BiShengIR 微架构调优 — 面向 @triton.jit 与 @tla.jit 算子开发提速，系统沉淀 BiShengIR 10 大微架构破壁技巧（含 86.2× 超大步长状态池按槽桥接与 4.13× 连续突发 PLE 卷积）及 extract_slice 隐式溢出、SplitMixKernel 0写3读等 6 大编译禁区。
3. `rsi-evolution` (v0.2.1)：通用 RSI 递归自进化协议与 7 步工业级性能棘轮 — 定义 rsi/evolution.md 科学双环磁盘账本与外部项目管理台账防双头记账衔接协议，完整沉淀多卡多 Agent 会战验证的 7 步工业级 Infra-RSI 极致性能棘轮 SOP、「变异者 ≠ 评判者」异构交叉盲审独立重编制度与 10×C 长稳态独立复算规约。
4. `ascend-precision-guard` (v0.4.1)：昇腾推理全生命周期白盒精度防线 — 精度域全能旗舰：覆盖 PR 高危缺陷静态扫描（含 PTA 死锁/捕图乱序/CAST_ROUND/单缓冲分支外未配平 MTE2 同址 WAW）、L0~L4 短路门禁、C01~C60 病灶台账、非定长测试 13 大专属陷阱、昇腾 NPU 13 大舍入机理 (R01~R13) 与 15 大深水区排障杀手锏。
5. `vllm-ascend-code-hygiene` (v0.1.0)：vLLM-Ascend 精简编码规范与上库准入检视门禁 — 打通 RSI 实验冲榜补丁向干净上库 PR 收敛（Upstream Convergence）的最后一道闸门：确立最小净增量替换、热路径零探测、公共层零模型硬编码、零临时环境变量泛滥、单参数化精炼单测与低级缺陷清零六大一票否决铁律。
6. `team-pitfall-guard` (v0.1.1)：团队问题沉淀与自动查坑（team-infra-kb） — 开发/排错遇异常先自动查历史踩坑库；命中则直接解决并上报热度；未命中则在解决后自动采集 commit id / 叠加 PR、脱敏查重，优先以本人身份向 Nothing-98/team-infra-kb 私仓建分支提 PR，离线自动降级传平台。
7. `vllm-ascend-main-install` (v0.1.0)：vLLM / vLLM-Ascend 源码与自定义算子防伪联编 — 标准化容器内 vLLM 与 vLLM-Ascend 双仓配套源码构建、多 PR 叠栈与自定义核（COMPILE_CUSTOM_KERNELS=1 / AscendC / CATLASS / OPP）编译流程，内置四大缓存隔离、.so SHA256SUMS 锁死与 OPP DT_NEEDED 符号劫持防呆门禁。
8. `discover-vllm-ascend-runtime` (v0.1.0)：运行态环境体检与 /proc/maps 动态库取证探测 — 在压测、Profiling 或排障前对在线 vLLM-Ascend 服务做零副作用环境摸底：锁定真实持卡 Worker PID，核验实际加载源码版本、/proc/<pid>/maps 动态库 SHA-256（揪出 deleted 悬空旧库）、物理卡核数同构性与 PD/Mooncake HIXL 拓扑。
9. `ascend-operator-efficiency-analysis` (v0.3.0)：昇腾算子 V3 三层物理效率核算与校准防伪规范 — 提供与平台同源的离线三层物理效率核算器（覆盖 MegaMoe 融合算通、GBSA 组并集稀疏注意力、分块线性注意力与跨 Rank 慢卡偏斜回溯），并沉淀 17 大 Profiling / Roofline / PMU / 稳态压测校准防伪铁律。
10. `st-infrascope-agent` (v0.2.6)：ST · InfraScope 全平台极速数据查询与穿刺协同 — 采用 L0 目录 → L1 摘要 → L2 切片三级渐进式披露，毫秒级读取全量历史算子实测、双版本 A/B 差异、特性雷达三仓 PR、全景报告与 AI 深度拆解。
11. `ascend-operator-analysis` (v0.2.6)：昇腾逐算子语义与时间线深度剖析 — 将现有 Ascend/CANN 采集数据编译为中文逐算子 HTML 报告与反池化效率审计，覆盖多流时间线、融合算通三层 MFU/MBU/远端带宽解耦、跨 Rank 同步等待回溯与 AIC/AIV/MTE 瓶颈初判。
12. `model-architecture-analysis` (v0.2.6)：大模型结构拆解与显存张量账本 — 从论文、配置与源码出发构建完整模型分层架构 SVG 图、显式张量维度流转、KV/状态缓存跨步生命周期、参数显存核算与昇腾并行适配报告。
13. `kernelscope-workbench` (v0.2.6)：KernelScope 一键分析与上传工作台 — 本地 Agent 一站式解析单卡、多 Rank/PP 目录或 >200MB 大型 CSV，提取稳态代表周期生成交互式逐算子 HTML 报告并一键上传挂接至工作台。
14. `kernelscope-publish` (v0.2.6)：KernelScope 轻量高速入库客户端 — 面向远端服务器归档目录的零拷贝并行导入与单/多 Rank 采集文件（CSV/XLSX/JSON）轻量命令行上传工具，与工作台共享免密登录凭证。

## 后续一键检查更新与原地升级
```bash
curl -fsSL "http://100.105.32.131:8088/api/skills/install.sh" | sh
# 若已安装全套/工作台或精度防线，也可直接运行内置自更新：
node ~/.agents/skills/kernelscope-workbench/scripts/workbench.mjs self-update
python ~/.agents/skills/ascend-precision-guard/scripts/self_update.py self-update
```

---
name: vllm-ascend-code-hygiene
description: >
  vLLM / vLLM-Ascend 高质量精简编码规范与上库准入代码检视（Code Review）硬门禁技能。
  适用于：(1) 编写或重构准备合入 vllm-ascend 的 Python / C++ / AscendC / Triton 代码；
  (2) 将 RSI 实验冲榜补丁收敛为干净、最小增量、零死代码的上库 PR（Upstream Convergence）；
  (3) 专职代码检视官执行逐行审查，拦截过度防御、热路径冗余校验、环境变量泛滥、公共层侵入、充数单测与低级工程缺陷。
metadata:
  version: "0.1.0"
---

# vLLM-Ascend 高质量精简编码与上库检视规范

所有面向 `vllm-ascend` 的代码开发、实验补丁上库收敛与 PR 代码检视必须严格遵守以下 **6 条硬红线**。

---

## 一、六大编码铁律（开发必遵 · 检视一票否决项）

### 1. 最小净增量：替换而非堆叠（Minimal Net Diff & Replace, Don't Pile）
- **删净旧路径**：新算子或新路径通过精度/性能验收后，上库分支**必须彻底删除**被替代的旧过渡 wrapper、废弃实验分支、注释掉的死代码与临时 `build.sh`，严禁 `+2000 / -10` 式只增不删堆叠。
- **严控 Diff 噪音**：禁止顺手格式化未修改段落、改写无关注释或混入与本 PR 目标无关的顺手修改。
- **零二进制入库**：严禁将 `.so`、`.o`、`.whl`、缓存目录或临时测试数据带入 Git 树。

### 2. 拒绝过度防御与冗余校验（Trust Internal Contracts, Fail-Fast）
- **信任内部契约**：模型内部层与算子内部辅助函数信任上游已保证的张量类型、维度与设备，**严禁**层层重复堆砌 `isinstance`、`hasattr`、`getattr(obj, "x", None)`、重复 `assert x.is_contiguous()` 或防御性 `.clone()` / `.contiguous()`。
- **Python 热路径零探测**：`forward()` / `decode` 每步执行的热路径中，**严禁**出现 `os.getenv()`、`try...except`、动态 `import` 或反射属性探测；所有分派决策与扩展绑定必须在 `__init__`、图编译期或模块初始化期一次性完成。
- **严禁静默吞错 Fallback**：禁止在算子运行期用宽泛的 `except Exception:` 吞掉报错并悄悄回退慢路径（会掩盖真实算子故障与性能退化）。可选自定义扩展缺失仅允许在加载期显式判定并记录一次 `logger.warning_once`。

### 3. 严控影响半径与架构边界（Minimal Blast Radius）
- **公共层零模型硬编码**：特定模型（如 Qwen4 / Kimi-K3）的专属算子融合或元数据准备必须收敛在 `vllm_ascend/models/` 或 `vllm_ascend/ops/` 的标准扩展接口内，**严禁**在 `worker/`、`attention/`、`scheduler` 等公共主干散落模型专属分支或硬编码逻辑。
- **标准构建接入**：C++ / AscendC 自定义算子必须接入仓库统一的 `CMakeLists.txt` / `setup.py` 编译与注册链路，严禁依赖手工执行子目录 `build.sh` 或硬编码容器绝对路径。

### 4. 环境变量与开关克制（Zero Env Sprawl）
- **默认零新增环境变量**：优先依据模型 `PretrainedConfig`、硬件能力（如 A2 / A3 SoC）或输入 `shape` 阈值静态/自动选路，上库 PR 原则上 **0 新增临时环境变量**。
- **确需保留必收口**：若确有线上运维开关必要，**必须且只能在 `vllm_ascend/envs.py` 统一声明**（含类型转换与默认值），业务代码统一通过 `envs.VLLM_ASCEND_XXX` 读取，严禁在各模块散落裸 `os.getenv("VLLM_ASCEND_...")`。

### 5. 单测精炼高信噪比，拒绝充数测试（Lean & High-Signal Tests）
- **禁止充数单测**：严禁编写只测 Mock 对象返回值、只测环境变量 `if/else` 分支切换、或大量复制粘贴的低价值充数测试。
- **参数化精准覆盖**：每个算子/特性保留 **1 个精炼的 `@pytest.mark.parametrize` 测试**，集中覆盖典型形状、非 16/32 对齐尾块、最小/空 batch 边界以及相对参考实现的数值精度阈值，并在测试结束释放大张量。

### 6. 仓库规范与低级缺陷清零（Zero Low-Level Smells）
- **禁隐式设备同步**：推理热路径严禁出现 `.item()`、`.cpu()`、`np.array(tensor)`、`print(tensor)` 或无必要的 `torch.npu.synchronize()` / `aclrtSynchronizeStream()` 阻塞 PTA 异步发射流水线。
- **日志与常量规范**：严禁残留 `print()`（统一使用 `init_logger(__name__)`）；硬件对齐粒度（`16/32/64/128/256`）、UB 预算、核数必须定义为具名常量，禁止裸写魔法数字。
- **C++ / AscendC 卫生**：入口使用 `TORCH_CHECK` 做一次性紧凑契约校验；显式获取当前 `c10_npu::getCurrentNPUStream()`；核内混合模式注意空子核单缓冲生产/消费同域门控（忌在热循环滥用 `PipeBarrier<PIPE_ALL>()`）与 `SetAtomicNone()` 状态复位，杜绝跨算子状态污染。
- **静态门禁实过**：必须零告警通过仓库 `ruff check` 与 `ruff format --check`，禁止用无理由的 `# noqa` 或 `# type: ignore` 掩耳盗铃。

---

## 二、代码检视官（Code Reviewer）执行规程

检视官只读审查 `git diff <base>...HEAD`，**不直接替作者改业务代码**，按以下紧凑四段式输出检视报告（拒绝客套夸奖与正确废话）：

1. **准入裁决**：`APPROVED` 或 `CHANGES_REQUESTED`（存在任一上述六大铁律违例即判 `CHANGES_REQUESTED`）。
2. **必删冗余刀单（精确到 `文件:行号`）**：逐条列出必须删除的过度防御校验、死代码/旧路径、多余 wrapper、裸 `os.getenv` 与充数单测，并给出预期可削减行数。
3. **边界越界与正确性隐患**：指出侵入公共模块、热路径隐式同步、图捕获不安全（地址/标量固化、流未排水）或潜在内存/原子态污染点。
4. **最小化收敛方案**：用最简伪代码或三句话指明如何用更少代码实现等价功能。

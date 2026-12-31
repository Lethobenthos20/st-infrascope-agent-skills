# TA 和 TLA 的版本、源码与最小验证

## 从运行环境反查实现

[TA 中文文档](https://triton-ascend.readthedocs.io/zh-cn/latest/) 可导航至开发、迁移、编译及调试章节。[旧官方仓](https://github.com/Ascend/triton-ascend) 首页指向 [triton-lang/triton-ascend](https://github.com/triton-lang/triton-ascend)。线上镜像可能仍是旧分支或定制版，先记录来源和 commit。以下源码链接固定到 [tla-spec 首页](https://github.com/patchliu/tla-spec/blob/main/README.md) 引用的 074cf629，官方 latest 会变化。

1. 在与服务相同的解释器、容器和环境变量下运行 `python <skill>/scripts/probe.py`，需要设备信息时在已分配的卡上加 `--device`。输出只说明导入、路径、签名和可选设备查询。核对 `npu-smi info`、驱动、CANN Toolkit/Kernels、torch、torch_npu、TA backend 版本、源码 SHA、构建补丁、JIT 缓存与图缓存路径。用实际 worker 的模块路径确认无同名包遮蔽。不要把缺失的 distribution 元数据等同于模块不可用。
2. 若用户要求安装或当前任务需要构建，沿用目标版本的依赖矩阵和独立环境。核对 [旧安装指南](https://github.com/Ascend/triton-ascend/blob/main/docs/en/installation_guide.md) 与 [参考提交安装指南](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/docs/en/installation_guide.md)。前者示例在仓库根安装 `-e python`，参考提交从根安装 `-e .`，先看实际 pyproject、依赖与 LLVM 补丁。使用已有匹配 wheel 可省去重编。加载对应 CANN 的 set_env.sh 后在新进程检查 `import triton.backends.ascend`，再跑同提交的 `third_party/ascend/tutorials/01-vector-add.py`。切换版本时隔离缓存，保留原环境。
3. [TLA 亲和编程指南](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide/tla.html) 以 Ascend 950 RegBase 为例。[TLA API](https://triton-ascend.readthedocs.io/zh-cn/latest/python-api/tla.html) 查已发布签名和适用约束。规格草案用于找源码、待决项与小测试；提案、预留、待转测不代表可执行。在 A2、A3 或其他版本上逐项验证。TA 向量加法跑通也不能证明 TLA 支持。
4. 按“已导出 → 前端接受 → IR 校验和目标 lowering → 上板正确 → 实测有益”记录每项能力。只在相同芯片和编译栈有实证的范围启用。缺失时保留原 TA/原生分支；若目标就是验证 TLA，报告具体缺口，不能替换实现后宣称通过。

## 查源码的最短路径

| 需要确认 | 参考入口和核查内容 |
|---|---|
| 入口与编译 | [导出与 jit](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/language/tla/__init__.py) → [backend/compiler.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/backend/compiler.py)。查 NPUOptions、parse_options、make_tla_ttir 和 tla_to_ttadapter。此版本由前端选择 TLA，给普通 JIT 传启动开关不足以切换 |
| 搬运与内存 | [API](https://triton-ascend.readthedocs.io/zh-cn/latest/python-api/tla/memory.html) · [DMA 草案](https://github.com/patchliu/tla-spec/blob/main/spec/dma.md) · [dma.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/language/tla/dma.py) · [load_store.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/unittest/tla_ut/dma/load_store.py)。查地址空间、params、padding 和未实现分支 |
| Vector | [SIMD 访存](https://triton-ascend.readthedocs.io/zh-cn/latest/python-api/tla/simd-memory.html) · [scope.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/language/tla/scope.py) · [simd.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/language/tla/simd.py)。查寄存器宽度、谓词和地址 |
| Cube 与交接 | [API](https://triton-ascend.readthedocs.io/zh-cn/latest/python-api/tla/cube.html) · [cube.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/language/tla/cube.py) · [sync.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/language/tla/sync.py) · [nd2nz.py](https://github.com/triton-lang/triton-ascend/blob/074cf62907f815694a01e5cdc4ac78a90610ae82/third_party/ascend/unittest/tla_ut/dma/nd2nz.py)。先独测搬运往返，再测乘累加与交接 |

编译错误先保存最小复现、完整第一处诊断、输入规格和选项。沿对应版本的编译阶段比较两份 IR，定位首次分歧，例如地址宽度、向量化消失、额外转置、缓冲分配、Cube 指令或同步。使用该版本支持的 dump 开关和独立目录。只凭 Python 源码不能声称已生成特定指令。

## Vector 最小探针

以下面向上述 950 文档的整块 FP32 候选验证导入、搬运与 SIMD。保存为独立 .py 文件后在分配的目标设备运行。示例仅覆盖固定连续输入，不是通用尾块实现。

```python
import torch
import torch_npu
import triton.language as tl
from triton.language.extra import tla

@tla.jit
def square_block(X, Y):
    offset = tla.program_id(0) * 64
    with tla.scope.vector():
        src = tla.alloc((64,), tl.float32)
        dst = tla.alloc((64,), tl.float32)
        tla.load_gm_to_ub(tla.view(X, (64,), offsets=(offset,)), src)
        with tla.scope.simd():
            a = tla.simd.vlds(src[0])
            tla.simd.vsts(dst[0], tla.simd.vmul(a, a))
        tla.store_ub_to_gm(dst, tla.view(Y, (64,), offsets=(offset,)))

cpu = torch.arange(-64, 64, dtype=torch.float32)
x = cpu.to("npu")
y = torch.full_like(x, float("nan"))
square_block[(2,)](x, y)
torch.npu.synchronize()
torch.testing.assert_close(y.cpu(), cpu.square(), rtol=0, atol=0)
```

在该文档口径下，一份 64×FP32 正好 256 B。`view` 的形状和步长静态，步长按元素，offset 可动态。`subview`/`reshape` 共享存储，检查实际地址和可用空间。常规 `vlds` 的 NORM 路径要求 32 B 对齐并完整读取向量，没有 mask 参数。`vsts` 的 mask 不能修复上游越界。尾块可单独回退，或先合法搬入有效部分、按算子中性元补齐 UB，再仅写回有效元素。验证 63、64、65 元素时必须走带 guard 的包装层，不能直接运行上面的固定 grid。

## Cube 与 Vector 联调

- 先用递增值、单位阵和非对称矩阵查 ND→NZ 与转置。`load_gm_to_l1` 常规二维入口，C=32/元素字节，整块逻辑 (M,N) 对应物理 (N/C,M/16,16,C)。检查 M、N 整除、行距、偏移与 dtype。`copy_ub_to_l1` 保留已有布局，改视图无法完成物理重排。
- `scope.cube()` 内 `tla.cube.mmad` 检查 A/B 在 L1、转置后 K 相等、累加在 L0C。新输出首个 K 块显式清零，后续 K 块保留累加。所引 API 的 real_m/k/n 要求 16 的正倍数且不越界，任意残尾需补零或另走路径。单测 K=1 块和多块，识别未初始化、重复清零与重复累加。
- 用 Fixpipe 送行主序结果到 UB 时明确选 NZ2ND，核查输出 dtype、偏移和目标子块。先列出每个缓冲的生产者、完成流水、消费者、flag、方向、复用时刻。常见单目标示例为 AIC 完成 Fixpipe 后在 F 发 BLOCK 标志，AIV 在 S 等待同号标志，再由目标子块消费。UB→L1 的生产流水另查 MTE3，不照搬前一方向。
- 每个分支和迭代配平 set/wait，标志放在 SIMD 域外。检查尾块、空迭代和多子块参与者。复用槽位前证明读者已完成，必要时反向握手。先测单缓冲，再测双缓冲循环跨槽复用。限时运行，遇阻塞保留最后完成阶段和标志表。

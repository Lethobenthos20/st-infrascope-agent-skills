# 从观测选优化

先用同一输入复现热点，记录每步调用次数、并发流和依赖。优先优化关键路径上的耗时。若一个核只占串行时间比例 f，提速 s 倍的理想总加速比是 1/(1−f+f/s)。跨流重叠时回到实际时间线验证。

## 诊断表

| 观测与排除方法 | 第一轮变体 | 反证或风险 |
|---|---|---|
| 小核密集，图内比 eager 改善大 | 合并重复索引或复用步级元数据，对照完整发射链 | 图内收益消失时查主机调度，核数量下降不能证明净收益 |
| 逻辑 grid 很大，出现 mapping 被跳过的告警 | 先查任务独立性和后端自动映射，再比较每程序多行、显式循环与二维分核 | 任务过少、尾波不均、跨程序读写依赖会反转收益 |
| 非连续 gather、同一行重复取标量 | 把连续主区与短尾拆开，提取行标量广播，按行批处理 | 记录额外填充、索引生成和 pack；稀疏访问保留真实重复率、空洞、跨页 |
| 片上超限、融合后变慢 | 按生命周期缩短 live range，减小 tile 或拆出生产者 | 多轮读回、跨 tile 归约与额外 launch 可能抵消收益 |
| 标量占比高、地址计算重 | 提出循环不变量，去重复除模；证明范围后窄化局部索引 | 长序列 stride×index 可溢出，应在乘法前扩宽。不得把任意整数索引转浮点比较 |
| reduction 低效 | 比较整行、分段部分和再归并，调行数和归约宽度 | 归约顺序、尾部中性元、全空行、方差与 exp 稳定性必须独测 |
| GEMM/注意力在 AIV 上标量化 | 从有证据的 `tl.dot` 主干开始，再逐项融合后处理 | 检查实际 Cube 指令与占用，别把纯 Vector 模拟当作同等实现 |
| 频繁等待，搬运与计算串行 | 拆出独立循环迭代，比较单缓冲与多缓冲，预取下一块 | 检查 IR、流水和峰值内存；依赖未解除或开关未生效时停止加深流水 |
| 融合后单核快、全链慢 | 分段测布局转换、临时空间、同步和消费者，恢复部分物化 | 比较回退版与部分融合，验证跨流所有权和原舍入点 |

详见官方 [高性能编程](https://triton-ascend.readthedocs.io/zh-cn/latest/migration_guide/performance_guidelines.html)、[Vector](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide/vector_operator.html)、[Cube](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide/cube_operator.html) 和 [CV 融合](https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide/cv_fusion_operator.html)。

## 从一个可验算的 tile 开始

以行缩放为例。X/Y 为 shape 相同、列连续、无重叠的二维 BF16，scale 为连续 FP32 向量。语义是 FP32 乘法后按输出 dtype 写回。沿用调用方已有约束，只补快路径独有且未保证的条件。空输入直接返回，其他布局走原路径。示例仅为候选骨架，需在目标版本编译验证。

```python
import triton
import triton.language as tl

@triton.jit
def scale_rows(X, S, Y, M, N, SX, SY, BM: tl.constexpr, BN: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = (i[:, None] < M) & (j[None, :] < N)
    row = i[:, None].to(tl.int64)
    x = tl.load(X + row * SX + j[None, :], mask, other=0.)
    s = tl.load(S + i, i < M, other=0.)
    tl.store(Y + row * SY + j[None, :], x.to(tl.float32) * s[:, None], mask)

# M, N = x.shape
# grid = lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))
# scale_rows[grid](x, s, y, M, N, x.stride(0), y.stride(0), BM=8, BN=256)
```

- 先测 `(BM,BN)=(1,256)`，增 BM 检查任务合并，再增 BN 检查 scale 重读。若 N=515，BN=256 的第三块仅 3 列有效，比较 512 主块加单独处理 3 列的实现。分支需覆盖每个输出一次，不能对无效列发出未保护的 load。`tl.where` 选择结果，不能阻止两侧表达式访存。
- 有效 IO 下界约 `4MN+4M` 字节。按该实现每个列块读一次 scale，逻辑请求约 `4MN+4M·ceil(N/BN)`。两者均不能当作实测 HBM 流量。若 M=16、N=515，三列块重复读取会令 64 B 的 scale 请求变为 192 B，单靠省这部分字节难解释大幅提速。
- 片上粗估按每个时刻存活的 tile 字节求和，分 UB/L1/L0C 取峰值，加入对齐、FP32 转换、mask、临时张量和多缓冲。8×256 的 BF16 输入约 4 KiB，一份 FP32 临时约 8 KiB。以编译器分配结果为准，不把全部中间值当成能同时驻留。
- 对 8×256 的 tile，可用 (8,256) 覆盖整块、(9,515) 同时覆盖行列残尾与跨块索引。对照 `(x.float() * s[:,None]).to(x.dtype)` 并验证输出区外哨兵。改动触及布局分发时再补非连续回退。大尺寸先证明 i、j 的生成也不溢出。

## 有限搜索

1. 按 shape、实际硬件资源和对齐剪枝。初筛只改一个维度，保留精度通过且跨重复稳定的点，再搜相邻组合。对 reduction、dot 分清每次加载宽度和完整归约长度。先验证 K 尾补零与累加类型，再动 K tile 或算术顺序。
2. 参考 [TA Autotune](https://triton-ascend.readthedocs.io/zh-cn/latest/autotune_guide.html)。支持的版本可用 `@triton.autotune` 紧贴 `@triton.jit` 外层，key 选择影响最优配置的实际参数。tile 影响 grid 时用依赖 meta 的 lambda。自动生成时待搜参数不设默认值、不在启动时固定。手写候选可用 `triton.Config({"BM": 8, "BN": 256})` 等。先核版本，勿把 TA 自动搜索套到 TLA。
3. 写状态、原地累加、随机数、缓存更新的算子，给每个候选及每次重复恢复相同快照，无法保证时用外层离线循环。图捕获前完成编译和选择。按版本核对 `multibuffer`、`num_stages` 等实际 lowering，勿照搬 GPU 的 warp 经验。保留编译失败、超时与越界配置。
4. 调优集外另用真实样本复测，独立运行确认胜者。报告额外编译、缓存、显存和 guard 成本。短长桶结论相反时只在可辨认的条件下分发，并测临界点两侧。

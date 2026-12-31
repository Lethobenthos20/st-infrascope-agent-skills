# 昇腾推理精度问题 7 步白/灰盒精准分析排查 SOP

面对乱码（`` / 软乱码）、死循环复读（`!!!!` / `"Fargo"` / `1.1.1.1`）、`NaN`、并发不一致、MTP 采信率雪崩或基准掉分时，**严禁盲猜改代码、严禁用 `repetition_penalty` 掩盖错误、严禁把多个改动混跑**。按以下 7 步从外向内单次二分收敛。

---

## 第 1 步：5 分钟假阳性与评测口径甄别（先辨真假算子 Bug）

1. **提取原始 `token_ids` 与十六进制字节（`return_token_ids=True, skip_special_tokens=False`）**：
   - **切分首个 EOS**（同时核对 tokenizer EOS 与 `generation_config.json` 全部 `eos_token_id`）：若复读（如 `1.1.1.1`）、乱序或 MTP 采信率暴跌（如死磕 `<|close|>` vs `<|end_of_msg|>` 跌至 33%）/ 虚高（`!!!!` 达 85%+）**全部发生在首个 EOS 之后**，定性为 `ignore_eos=True` 越界续写伪退化（连带检查流式解析器是否因剥离特殊 token 字面量造成数十秒扣留积压）。
   - **反查词表字节（`tiktoken.model`）**：遇到局部 ``（`U+FFFD`），反查对应位置前后 token 的原始字节——若前一个 token 末尾含半截 UTF-8 多字节首字节（如 `0x20 0xC3`），后一个 token 因临界浮点扰动选了 `" ("`（`0x20 0x28`）而非续字节 `0xB7`，属于多字节词表边界选词现象，而非 SSE 传输或算子内存踩踏。
2. **核查评测器与脚本防呆**：
   - 运行 `python <skill>/scripts/audit_eval_outputs.py <jsonl> --expected <总题数>`：检查是否读错空字段（`prediction` vs `response`）、是否漏剥离 `</think>` 导致思考尾数黏连答案（`"42." + "42" -> "42.42"`）、是否 `max_tokens`（如 32K）不足截断了长思考链、是否 `{}` 题面被模板引擎替换或 `U+2028` 切碎 JSONL、是否中途节点断连却返回 `exit_code=0`、是否误用减层/减专家权重测采信率或将 CI 设成了 `baseline: 0`。
3. **P 侧 Teacher-Forced 裸 Logprob 审计（一锤定音区分“浮点微扰”与“真实损坏”）**：
   - 将异常请求的完整 `prompt_ids + generated_ids` 喂给已知正常的纯 P（`--enforce-eager`，关 MTP/RecoverSSM）一次性重算逐位置 logprobs：
   - 若分叉点线上所选 token 与纯 P 首选的 logprob 差 **`< 0.1 ~ 0.5`**（且纯 P 从分叉点自己贪心也会进入同一循环或半字节），属**临界平局下的浮点非结合律/量化微扰**；
   - 若某位置 logprob 分差突然跳变 **`> 2.0`（甚至 `15~30+`）**，或 `pos=0` 首 token 即吐 ID 0 (`!`) / `logprob=null`，100% 存在**算子/状态/缓存/图绑定真实损坏**，立即进入第 2 步！

---

## 第 2 步：锁定二进制执行身份与揭开“二次异常伪装”

1. **进程级二进制指纹核验**：切勿轻信 `git status` 或镜像 tag！检查运行进程 `/proc/<pid>/maps` 中 `libcust_opapi.so`、`libopmaster/op_tiling.so`、`_C_ascend.so`、TileLang/Triton JIT `.so` 的真实路径与 SHA-256；核查工作树相对软链是否失效回退到了旧内置算子，以及 `ASCEND_CUSTOM_OPP_PATH` 是否在 `import torch_npu` 前生效，清理 4 项编译缓存。
2. **向前翻查首个真实底层报错**：看到 `Graph already captured` 或其他 rank `HCCL 507014` 超时，**绝不要停在表面**——监控/度量 hook（如 `ms_service_metric`）捕获异常自动重试 warmup 会把首个 `161002`（如 Draft BF16 写入 INT8 KV Cache，或 `GetWorkspaceSize` 参数校验失败）伪装成二次捕图错误。在报错同线程紧贴失败点（任何后续 ACL 调用前）打印 `aclGetRecentErrMsg()` 与输入 descriptor（format/stride/storage_offset），或用只调 `aclnn*GetWorkspaceSize` 的 Host-Only 探针无损复现。

---

## 第 3 步：5 分钟正交故障域二分（不动源码快速缩圈）

固定同一 P 实例、同一输入 `token_ids` SHA-256 与 `temperature=0`，仅单变量切换：

| 二分实验 | 观测判据与直接锁定的根因域 |
|---|---|
| **① PD 分离交接 vs D 直连** | 状态模型 Mooncake 交接中 PD 比 D 直连早 1 个末 prompt token 进 D Verify：**若 PD 第 1 token 错、D 直连第 2 token 错** → 直接排除 Mooncake 传输，100% 锁定 **D 本地解码步**！若仅 PD 首 token 错且 D 直连全对 → 查 PD KV/Scale/Mamba 状态传输与块大小对齐。 |
| **② 绑定 `X-data-parallel-rank: 0..N-1`** | 仅特定 DP rank 必现首 token `!` / `NaN` → 查该卡捕获期竞态、局部静态缓冲污染或混插了异构核数物理卡（如 `9362` 20 核混入 `9382` 24 核）。 |
| **③ `ACLGraph` vs `--enforce-eager` vs 禁 `VLLM_COMPILE`** | 仅开 Dynamo 编译必现全 `!!!!` → 查 Python 层读 `metadata=None` 把 `0` 固化进 FX 图；仅 `ACLGraph` 复现而 Eager 正常 → 查静态缓冲重分配失绑、缩桶尾行 `[actual, T)` 未清零、或下发流竞态。 |
| **④ `TASK_QUEUE_ENABLE=0` vs `1`** | `=1` 偶发/必发首步 `NaN` 或 `!`，`=0` 立即 100% 消失 → 100% 锁定 **`torch_npu` 异步 `TaskQueue` 与外部 `ctypes`/裸流直调乱序竞态**（缺 `_npu_getCurrentRawStream` 排空）！ |
| **⑤ `1+3` 环境变量单开关短路矩阵** | 多优化合流复读时，在 **P、D 双侧显式 export 全部开关**（禁靠默认值），每次仅翻转 1 个开关并同时跑 **`warmup + measure`**（防止只看 `measure` 漏掉 P 侧 `M>512` 辅流把 `warmup` 首 token 搞坏）。 |

---

## 第 4 步：固定前缀单步探针（剥离“合批矩阵形状敏感”与“自回归状态累积”）

当单发（C1）正确而并发（C16/C32）答错或分叉时：
1. **同前缀 1 vs 16 合批单步探测**：将 prompt IDs + 分叉前 `k` 个正确生成 IDs 拼成固定整数前缀，清空缓存后发 `max_tokens=1, logprobs=5` 的 **1 条单发 vs 16 条完全相同前缀合批**（或暂停调度器精确控批 `1×512`、`2×512`、`3×512`）。
2. **精确判据**：
   - **首次状态提交前同批 16 条内部即分裂出不同 token**（或 `1×512` 与 `2×512` 首步不同）：证明是无状态算子的**批次形状敏感或并发竞态**！立即把同批激活在进程内按单行切块重算、将 BF16 AllReduce 升 FP32 重算，并检查闭源算子分块跳变点（如 C8 GBSA `1~3` 行偏差、W8A8 GEMM `256→257` 行双 scale 乘法顺序翻转、融合 GMM 多核 UB 竞态）。
   - **固定前缀单发/合批重算一致，但连续多步自回归到第 `k` 步才分叉**：证明是**跨步状态（SSM/GDN/KDA recurrent state、PLE 历史缓冲、KV 槽位、MTP 回退长度、PP 延迟 `block_table`）微差累积或串写**！

---

## 第 5 步：零扰动首步（Decode Step 0）逐层 Tap 与“连续 Decode vs 重 Prefill”裸 Logits 对拍

**不从全量多步海量 dump 开始**，只抓尚未因采样不同而分化的临界单步：
1. **多轮长对话中途崩坏（如工具调用突变为乱格式）**：
   - 关 MTP/图/语法约束，在 `lm_head` 后、任何 mask/sampler 前对比**「连续自回归 Decode 到该步」vs「拼完整历史一次性重 Prefill」**的全词表裸 logits ΔRMS；
   - 挂载逐层只读 Hook（先验证“无钩子 → 有钩子 → 无钩子”输出完全不变；**注意在模块 `__init__` 冻结采集配置，勿在 `forward` 调 `get_current_vllm_config()` 导致静默空采**），计算每层末 token 的 `RMS(Decode - Prefill) / RMS(Prefill)`，直接锁定**首个相对误差跳变层**（如 L0 `0.38%` → L1 PLE 暴涨至 `34%` 抓获 Host UVA `IndexAiCpu` 错读 `[-1, -1]`）。
2. **双臂（好基线 Arm-1 vs 坏候选 Arm-2）Decode Step 0 对称 Tap**：
   - 先按层二分锁定首个跳变层（如 L0 GDN `0.00% → 16.38%`，或 L5 首现 `non-finite`）；
   - 再在该层内部按数据流逐段比对：`传输后 conv/checkpoint 状态 → 卷积后 Q/K/V → StepMeta 物理页 slot → 派生权重 exp(A_log)/packed_conv → 归一化/门控视图 stride → 核心算子输出 → 融合 Norm/Gate 输出`。

---

## 第 6 步：线上真实张量 `.pt` 落盘 + 单卡独立进程“等参反事实回放” + 分层 Math Oracle

**定案率最高的核心手段——无需反复冷启 20 分钟的大模型服务**：
1. **原样保留物理布局落盘**：在故障步把进入嫌疑算子前的全部真实张量（**必须包含底层大池物理 storage/stride、非连续切片视图如 `stride=8192`、页表 `slot`、`FRACTAL_NZ` 权重与辅助矩阵**）保存为 `.pt`（随机紧凑合成张量极易漏掉 stride/slot/稀疏分布 Bug！）。
2. **单 Die 反事实替换（Counterfactual Replay）与多模式拆解**：
   - 在单张 NPU 独立脚本中恢复完全相同的 stride/view，每次**仅替换一个可疑因子**（如仅对 `z` 做 `.contiguous()`、仅按本层真实 slot 重建 `StepMeta`、仅原地刷真 `exp(A_log)`、或把单行复制为 `1..64` / `255..258` 行测分块阈值、正反序跑 30 轮查随机竞态）；
   - 涉及 16 卡 DCP 稀疏注意力归并时，可在 **1 张物理卡上按交织公式串行模拟 16 个虚拟 owner** + 真实 `pack/combine` 算子，零 HCCL 隔离本地核与归并位编码；
   - 涉及框架复杂 metadata / 拒绝回退长度逻辑时，用 Python `ast` 抠出生产函数体在纯 CPU 沙盒秒级枚举上万组分段边界，并结合**业务可达性漏斗**筛除当前拓扑根本不可能生成的人工伪反例。
3. **CPU 逐舍入点仿真破译算子内部精度契约**：
   - 对每个中间变量（如 `INT8 QK → FP16`、`exp(S-m) → BF16`、`l2norm/sigmoid → BF16`、`int32 * scale1 * scale2` 顺序）在 CPU 逐点插入类型转换仿真，区分“超越 `1 ULP` 的真算子缺陷”与“精确等距中点 RNE 合法舍入”。

---

## 第 7 步：CANN 底层硬件取证与 `A → B → A` 因果闭环签收

1. **底层三维铁证**：
   - **`msprof` 时间线与核名审计**：核查故障窗口实际执行核序列（如首 token 前根本无 `Commit` 直接排除 Commit；确认 `aclnnIndex` 落入了 `IndexAiCpu` 还是 `GatherV3AiCore`；核对 SSE 停顿与 `/tmp` JIT 编译时间戳）；
   - **反汇编与硬件能力查询**：检查 `.asm` 指令（如 TLA `LD_DEV.b32` 绕过 DCache）、调 `aclrtHostMemMapCapabilities` 查硬件单元访存权限；
   - **`msSanitizer` 三进程独立检测**：确认插桩 OPP 命中 tiling key 的 `.o` SHA-256 后，**分三个独立新进程分别运行 `memcheck`、`racecheck`、`synccheck`**，对报出的 `PIPE_V / MTE2_V / V_MTE3` 偏移做二分验证。
2. **`A → B → A` 回切定案红线**：
   - 实施最小可回滚代码修复，将该故障转化为一条修复前必败、修复后必过的 `L0/L1` 回归单测；
   - 在冻结全部二进制、权重、输入 IDs 与种子的同机环境下完成 **故障态 A → 单变量修复态 B（原异常消失且目标门禁通过）→ 回切态 A（原故障精准重现）**，方可标记为**「已解决」**。

---

## 附：深水区十五大高阶精度定位“杀手锏”（专克偶发、长文、混批、符号劫持与编译器静默错算）

当常规单步 dump 遇上 128K 长文数十 GB 磁盘爆炸、混批微差、采样分叉污染或编译器静默删指令时，启用以下实战工具箱：

1. **全网逐行 `CRC32` 零膨胀筛首差 + 调度器 `cu_seqlens` 定界法（10 分钟从 500 万行锁首差）**
   - 在每层 `post_attn` 与 `post_moe` 仅输出逐行 `CRC32` 摘要（几 MB 替代 49+ GiB 全量落盘；先自证挂/卸探针首步 logits 逐位全等）。**注意切分混批请求边界必须读调度器真实 CPU 请求偏移 `cu_seqlens`，严禁靠 `position_ids` 跳变猜测**（防两条请求首尾长度恰好衔接被误合并），锁定首次 CRC 跳变的第 `L` 层第 `r` 行后再定向落盘 `.pt`。

2. **进程内张量“外科手术式交叉嫁接”与多分支代数消元反解（Causal Swap & Branch Zeroing）**
   - **缓存双向互换**：主干 40 层全对齐仍漂移时，在进程内把配置 A/B 写好的 MTP `主 KV+Scale` 与 `压缩索引` 分别交叉互换——换谁结果跟着变，谁就是 100% 唯一致因；
   - **稀疏集合 vs 顺序剥离**：对比「仅把候选集改为参考顺序」vs「替换入选候选集合」（前者 `KL` 不变、后者 `KL→0`，直接坐实是末尾第 512 名入选成员翻转而非排序乱序）；
   - **代数消元探针**：对未落盘中间值的多路融合核（如 `Norm + Down + Gate + SiLU + Up + Mix`），通过置 `up=0`（令 `sigmoid(0)=0.5`）、关闭旁路通道，从最终输出精确代数反解核内隐式 `Norm` 值分段验真。

3. **“NPU 真实前缀中间值 + CPU FP64 两级舍入后半段”逐级代入（反杀“错误旧基线假阳性”）**
   - 新融合核与旧 Triton/C++ 基线对拍出现少量超差时，**绝不盲信旧基线为真**！将 NPU 前半段真实中间输出代入遵循 `FP64 → FP32 → RNE BF16/INT8` 两级舍入的 CPU Oracle 后半段：曾一举证明 5 处超差全部是新 AscendC 核 100% 命中真值，反而是旧 Triton 基线因近似开方多偏了 1 ULP（判 `INVALID_TEST` 升级真值，避免把正确新核改坏）。

4. **末尾补零等前缀 M-Tiling 隔离探针（Zero-Padded M-Tiling Probe）**
   - 怀疑混批变化来自 GEMM 行数 `M` 切换分块，但真混批会污染 KV/页表时：冻结单发真实 `127` 行激活与页表，**仅在输入末尾拼零扩成 `254 / 8190` 行送入算子，只切片对比前 `127` 行输出**，零外部干扰定量剥离纯 Cube M-Tiling 1-ULP 翻转。

5. **同题配对翻转双侧二项精确检验（科学区分“对称 1-ULP 非结合律噪声”与“单向真缺陷”）**
   - ① 对比差异元素相对 `FP64` 真值的胜率（正常 Tiling 接近 `50:50`，路径分裂真 Bug 则是 `4.3×` 单向劣化）；② 在业务集统计同题**「A 对 B 错」vs「A 错 B 对」**做双侧二项检验（如 `20 vs 15, p=0.50`），坚决叫停为抹平对称浮点噪声而用按请求 Python 循环破坏 `DP+EP` 并发安全的危险补丁。

6. **固定前缀 Logit-Boost 轨迹锁定 + SQLite 微秒级到达偏移回放（剥离采样分叉与流量扎堆干扰）**
   - 哪怕第 15 步仅改 1 个 token，后续自然生成文本全变会污染总步数与 MTP 采信率（`-2.88%` 假退化）：重放时**仅在最终采样前按绝对位置给录好的基线目标 token 加 logit 偏置**，原样保留草稿生成与 Verify 拒绝回退轨迹测纯算子耗时与采信率；压测抖动时从 AISBench SQLite 提取微秒级请求真实到达偏移重放，剥离随机流量扎堆假退化。

7. **免 NPU `bishengir-compile` 跨 Pass MLIR 写读守恒离线审计**
   - Triton-Ascend 核输出全零或诡异错值时，导出 `.ttadapter` 在无卡环境运行 `bishengir-compile` 对比 `SplitMixKernel` 等 Pass 前后的 `before.mlir / after.mlir` 并用 `llvm-objdump -d` 反汇编，审计 `alloc_workspace` 上 `hivm.hir.store` 与 `hivm.hir.load` 配对数是否守恒（秒抓 `3 写 3 读 → 0 写 3 读` 编译器静默删写 Bug）。

8. **线上真实选块轨迹 `trace.bin` 录制 + 单卡多代次 BlockPool 投毒回放**
   - 稀疏注意力 / HiSparse 严禁只用均匀随机选块测试（真实 128K 冷页补块率 `11.17%` vs 合成 `2%`）：先用带越界保护的轻量诊断核在线录制真实多轮选块轨迹 `trace.bin`，再在单卡独立进程组合真实 `BlockPool` 多代次回收（验块数守恒）、`B1..B42` 跨图桶切换与每次 `NaN` 投毒回放上千轮。

9. **四类代数病态对抗输入（击穿 `torch.randn` 正交白噪声盲区）**
   - 高斯白噪声正交性太好，L0 单测强制补充：① **共线相同行**（`K_i == K_j, beta -> 1`，专杀 GDN Euler 级数求逆相消）；② **相邻 `0.9` 高相关长链**（抓递推累积发散）；③ **距 BF16 中点 `1~4` FP32 ULP 及 `63.5` 量化中点样本**（抓 Double Rounding 与 `Sqrt` 1-ULP）；④ **跨 Attention Group 物理池复槽 `NaN` 毒化样本**（抓共享 `data_ptr()` 别名残留）。

10. **满载双锁窗 `msprof` 核表 X 光三验 + 定长 Token 守恒对账**
    - 采集起止双锁 `D_running == target` 并在 `kernel_details.csv` 核验：① 高批主核命中 `>0` 且尾波小核 `==0`（防采到排空窗）；② 真实 `Stream ID`、`Block Dim`、全网层命中次数（抓 `83/84` 层漏开、洁净树漏编 `.so` 自动 fallback `0` 命中与脚本硬编码覆写流配置）及 `Accelerator Core` 列零意外 `AI_CPU`；③ 双口径吞吐（`stable_stage` + Prometheus `ServerSteady`）与定长 `sum(tokens) == N * L` 对账（抓 `preempt==0` 下的隐蔽回 P 重算早停）。

11. **`Z=0` 零门控物理探针与 `dlopen/dlsym` `DT_NEEDED` 符号劫持透视仪（10 秒戳穿假加载与第三方 OPP 污染）**
    - **区分 `SiLU` vs `Sigmoid` 内置同名 Vendor 遮蔽**：克隆首层权重将门控 `Z` 行清零跑一次前向——利用 `SiLU(0) = 0` 而 `Sigmoid(0) = 0.5`，若输出范数为 `0` 立即坐实被镜像内置 `SiLU` vendor 劫持或漏改模板特化分支（正常范数 `>0`，可直接做成模型绑定自检门禁）！
    - **排查“服务内原生算子必吐 `!!!!`、独立脚本同输入重放却正常”**：遍历进程实际 `ASCEND_CUSTOM_OPP_PATH` 模拟 `dlopen/dlsym`（配 `dladdr`）打印目标 ACLNN 符号真实绑定的物理 `.so`——秒抓第三方 `libcust_opapi.so` 因 `DT_NEEDED` 链接基础 `libopapi.so` 递归抢注架空 `libopapi_transformer.so` 的隐蔽污染。

12. **同进程 `A1 → B → A2` 热切三明治 + 基线自洽散列（剥离基线第 0 层固有非确定性）**
    - 切勿跑一次开补丁 `B` 与一次关补丁 `A` 不同就断定新核有 Bug！先在同进程连续清前缀跑 6 次未打补丁原版（`A1..A6`）记录逐层张量 SHA-256，标定基线自身因异步拼批/底层并发归约从第 0 层起固有的抖动幅度，再用 `RedRSI` 秒级热切做 **`A1（关）→ B（开）→ A2（回关）`** 同切片对拍，精准分离新算子真实首差。

13. **「变异者 ≠ 评判者」异构盲审四大破坏性反例套件（专杀作者常规测试盲区）**
    - 独立物理卡从源码重编 `.so` 后强制执行：① **`reuse=False` 动态变换路由权重重捕图**（抓 `ACLGraph` 捕图期未排空 PTA 队列致直发核插队读旧权重，同时核验最终 `combine` 输出与 `msprof` 图内核序）；② **`1` 行与 `15` 行专家 tile 密集交替 + 128 个非整 16 尾块 720 轮投毒回放**（专抓 `MIX_AIC_1_2` `my_rows==0` 分支外未配平单缓冲 `MTE2` 同址 WAW 跨轮漂移）；③ **质数尾行（`T=273, L=16381`）+ `randperm` 全乱序物理页表 600 轮单发重投毒**（专抓被连续页突发掩盖的 `V → MTE2` WAR 屏障缺失）；④ **`2^k` vs `2^k + 1`（如 `4096` vs `4097` 压缩块）成对扫描 + MTP 草稿 `G=1` 全并发档矩阵**。

14. **Chunked Prefill 当前块 BF16 `NaN` 投毒不变性测试（专杀 C8 双轨混合覆盖）**
    - 验证分块 INT8-C8 缓存还原核时，先让输入写入 C8 页，**随后将传入还原核的当前块原始 BF16 张量全填 `NaN`**，并在 `8192` token 上切换 `2048 / 4096 / 6144` 切块边界：若任何路径偷用未量化的 fresh BF16 `_scatter_current` 覆盖当前块，当场被 `NaN` 引爆。

15. **评测抽取器格式假阴性剥离与长链随机 Agent 同题配对 McNemar 检验**
    - 对 GSM8K / GPQA 错题强制导出原文复核：剥离抽取器把 LaTeX 千分位 `$276{,}000` 截成 `000`、把 Unicode 负号 `−10` 抽成 `10`、把附句时间误抽为答案的格式假阴性（官方榜单保留官方原分不私改正则刷分，报告分列“抽取器假阴性 vs 真推理错误”）；对 `temperature=1` 的百轮 Agent 评测（如 DeepSWE）严禁拿半程子集外推（前段短题排序常在后段长题翻转），必须按完整同题做精确双侧 McNemar 检验并用 `temperature=0` 固定历史单并发回放隔离块大小与外部存储异常。

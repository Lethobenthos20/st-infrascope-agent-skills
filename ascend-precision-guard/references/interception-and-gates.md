# 精度测试拦截用例设计与 L0~L4 分级短路验证流程

常规单测之所以漏掉 90% 的历史精度故障，根源在于：**对称 2 的幂次形状、全零/随机紧凑输入、单次 Eager 调用、未投毒的同输入图回放、单条串行 `curl`、以及未切分 EOS 的粗放统计**。

按变更影响面选择以下分级门禁，遵循**「短路推进」**原则：前一级未 100% 绿灯，严禁推分支或启动下一级重型实验。

---

## 一、变更类型 → 必跑门禁快速路由表

| 变更类型 | 必跑层级 | 必选专项拦截用例（见第二节） |
|---|---|---|
| **自定义算子 / Triton / TileLang / AscendC / TLA** | `L0 + L1`（若涉整网关键路径补 `L2/L3`） | 专项 1（非对称几何与哨兵）、专项 2（NaN 投毒三重图回放）、专项 3（非确定性 30 轮正反序重放） |
| **权重加载 / `FRACTAL_NZ` / W8A8 / W4A8 / FP4 KV 量化** | `L0 + L1 + L2 + L3 + L4` | 专项 1、专项 2、专项 4（NZ 4-Seed 压力 & 低比特 KV A/B/C 三组归因）、专项 6（并发一致性） |
| **ACLGraph / Dynamo 编译 / 多流重叠 (`multistream`)** | `L0 + L1 + L2 + L3` | 专项 2、专项 5（`warmup + measure` 双复读门禁）、专项 6 |
| **MTP / DSpark 投机解码 / GDN·KDA·Mamba·QSA·PLE 状态** | `L0 + L1 + L3 + L4` | 专项 1（跨页与负/零槽位）、专项 2（Reject-Resume）、专项 5、专项 7（跨块前缀续写 & DP Rank 遍历） |
| **TP / DP / EP / PP / PCP / DCP 并行通信或 PD 传输** | `L0 + L2 + L3 + L4` | 专项 5、专项 6、专项 7（含 PP 跨 Align 边界交错与不等 TP 传输断言） |
| **Tokenizer / Chat Template / Reasoning·Tool Parser** | `L0 + L3`（涉评测提取补 `L4`） | 专项 8（7 项协议冒烟、离线流式 Token 回放与四分类评测对账） |

---

## 二、L0 ~ L4 五级短路验证门禁规范

### L0：零 NPU 静态契约、环境预检与真实加载核验（~3 min，每次必跑）
1. **静态风险与规范扫描**：运行 `python <skill>/scripts/scan_precision_risks.py <diff或目录>`，配合 `ruff check`、`mypy`、`git diff --check`。
2. **零 NPU CPU 真实逻辑回归（杜绝 `100% skipped` 盲区）**：
   - Triton 算子在无卡 CI 必须跑 **`TRITON_INTERPRET=1`** 验证数值与掩码分支；
   - **生命周期与元数据纯 CPU 探针**：① `process_weights_after_loading` + `reload_weights` 后派生权重值刷新且 `data_ptr()` 不变；② 投机解码 `r > 0` 拒绝后 CPU/GPU 有效长度与 DCP history 边界严格一致；③ `splitting_ops` 注册断言及高危函数 AST 守卫（如多流预入队禁止调用共享 `expert_gate`）。
3. **上机前四缓存隔离与 HCCL 预检**：
   - 每次实验独立指定 `TORCHINDUCTOR_CACHE_DIR`、`ASCEND_CACHE_PATH`、`TRITON_CACHE_DIR`、`VLLM_CACHE_ROOT`（根除 `GraphEx` 脏缓存）；
   - 图模式拉起前核算 P/D 各自的 `HCCL_BUFFSIZE` 与 `HCCL_BUFFSIZE_EP` 下限（禁用试错拉起）；
   - `import torch_npu` 前确认 `ASCEND_CUSTOM_OPP_PATH` 与 `LD_LIBRARY_PATH` 已在进程启动前导出，且无失效相对软链。
4. **物理加载与 Profiler 命中铁证**：
   - 记录 `/proc/<pid>/maps` 实际加载 `.so` / `.o` 的 SHA-256；
   - 采集 20 步 Profiler Trace，确认**目标新核实际调用次数 `== expected_hits > 0`** 且旧核消退（命中为 `0` 判 `INVALID_TEST`，严禁宣称通过）。

---

### L1：单芯片（1 Die）算子对拍与 Poisoned `NPUGraph` 三重回放门禁（~10 min）
1. **三重回放协议（缺一不可）**：
   - **Step 1 — Eager vs 分层独立 Math Oracle**：不用被测后端自身生成预期值，也不用粗放全 FP32 算式盲放 epsilon；每次调用从固定源**独立新建/重新量化输入**（防 W4A8 GMM 原地篡改 INT8 输入）。
   - **Step 2 — `NaN` 哨兵投毒 + 同输入首次 `NPUGraph.replay()`**：录图后、`replay()` 前，将输出张量、状态写回区及 `[actual, capacity)` 尾部 padding **全部预填 `NaN`（整数索引填 `-999`）**；回放后要求有效区与 Eager **逐位一致（`rtol=0, atol=0`）**，且尾行/无效槽位按契约清零或保持哨兵零越界（直接拦截 CV 混核 50% 错写与尾块 `NaN` 击穿 FIA bool 掩码）。
   - **Step 3 — 原地 `.copy_()` 动态切换 `A → B → A` 连续回放（≥30~100 次）**：不重捕图，每次投毒输出后原地切换 `A（常规有效行）→ B（缩桶如 128→64、0 有效行、反转非连续页表、0 可见候选）→ A（切回原输入）`，验证 B 生效、旁路 checkpoint 未污染、切回 A 逐位恢复。
2. **精度红线与零同步/JIT 约束**：
   - **无损路径**（RoPE/索引打包/NaN-safe ArgMax/掩码 Norm/动态窗口寻址）：**`rtol=0, atol=0`（SHA-256 相等）**；
   - **重排/融合量化核**：`cosine >= 0.9999`、`max_abs_err <= 2e-3`（或相对精确混合精度模型 `<= 1 ULP`），同时分别校验量化码与 scale；
   - **零隐式 D2H 同步**：跟踪 `aten::item` / `_local_scalar_dense` / `aclrtSynchronizeStream` 次数 **`== 0`**；
   - **O(1) 编译缓存与 192KB UB**：扫描 `rows ∈ [1..32]` 断言 JIT cache misses `<= 2`，A3 单 AIV UB 无溢出。

---

### L2：多芯片真实 HCCL（TP2/EP）+ 逐层哈希 / 全词表 KL / 单开关消融门禁（~15 min）
1. **双芯片真 HCCL + `NPUGraph` 对拍**：用 `torchrun --nproc_per_node=2` 跑真实 `AllReduce / AllToAll / AllGather` + 图回放（覆盖奇数行如 `1, 13` 回退与分片归约），严禁用单卡 `torch.cat` 代替多卡通信验收。
2. **整网 Prefill 逐层哈希与首步全词表 KL 门禁**：
   - 无损优化：8K/128K 请求遍历全层激活与物理 KV/Scale/Indexer 块哈希一致，16K/64K/128K 冷暖请求首步全词表（如 248K 维）logits **`KL == 0`**（有损融合/近似红线 **`KL < 1e-4`**，单发前 16 题 Top-1 token `16/16` 一致）。
   - 低比特 KV（如 FP4/INT8）三组同路径归因：同前向融合路径下对比 `A（BF16）`、`B（BF16 + 写入前伪量化往返）`、`C（实存低比特）`，要求 **`C` 与 `B` 逐层 `cosine >= 0.9999` 且首步 `KL(B||C) < 1e-4`**（将“存储搬运实现 Bug”与“算法固有量化损分”彻底分离）。
3. **One-Switch-at-a-Time 消融铁律**：多优化包合流前，每个开关必须在 P/D 双侧显式导出环境变量独立验收；单开关精度超标或净收益不达门槛立即淘汰，严禁带病混入组合栈。

---

### L3：服务级专项高压拦截门禁（专杀单发 `curl` 漏网之鱼）
1. **`warmup + measure` 双复读与首 Token `!!!!` 硬门禁**（用 `scripts/audit_eval_outputs.py` 审计）：
   - 同时检查 `warmup` 与 `measure` 阶段 JSONL（兼容 `prediction` 与 `response` 字段），**仅统计首个 EOS 之前**：
   - 硬红线：**`pos0_bang == 0` 且 `start_bang == 0`**（首 token 即 `!` 100% 为算子/门控/图常量 0 损坏）、**`bang32 == 0`**（连续两轮 C128 复测 `0/256`）、**`garble_ufffd` 无新增**。
2. **并发批次切换与跨块续写组合冒烟**：
   - **C4/C16 并发确定性数列探针**：`temperature=0` 并发请求输出 `1..20` 序列与短数学题，拦截 `"Fargo"` / 软乱码 / 异常 `finish_reason=length`；
   - **跨状态块边界生成 + Prefix Cache 精确续写**：如 16K 输入连续贪心生成 `1,088` tokens（跨 `block_size=384/512/1024` 边界），再拼前 `1,025` 个输出 token 触发 Prefix Cache 命中完整块/非整页续写后 `63` 个 token，要求与未中断生成 **`63/63` ID 逐位一致**；
   - **非定长混长 + 自然停止 (`ignore_eos=False`) 长短交错动态流门禁**（详见 `references/variable-length-and-npu-rounding.md`）：严禁仅用等长 `in=2048/16K, out=1024, ignore_eos=True` 合成压测代替精度签收！必须用长度横跨 `128 ~ 32K`（含 `1-token` Prefill 尾段、`4095` 非 64 对齐混批、`<TopK` 短题）的真实题集在 `ignore_eos=False` 下随机并发压入，专门诱发**动态缩桶（`128→13` 暴露尾行 `NaN` / 未初始化跨桶缓冲）、中途释放槽位跨组 `block_id` 重用与部分块缓存命中**；
   - **固定 DP Rank 遍历 + 黄金敏感错题集**：通过 `X-data-parallel-rank: 0..N-1` 遍历全部 D 实例，跑 4~16 道历史临界/敏感错题（单发 C1 + 并发 C16 对照）及 Level-2 Sleep 热重载回归。

---

### L4：完整权重基准评测与双指标终验门禁
1. **完整权重与充足思考预算**：**严禁用减层/减专家模型验收精度或 MTP 采信率**；长思考模型在 GPQA Diamond（198 题）给足 `max_tokens=128K`（防 32K 截断导致 `parse_failed`），128K NIAH 10 深度红线 **`10/10`**，GSM8K 256 题快速门禁相对同机基线波动 `<= 1` 题、全量 1319 题 `0` 请求失败。
2. **四分类严格对账（拒绝 `exit_code=0` 假绿）**：校验总完成题数 `== expected_total` 及题面 SHA-256（防 `{}` 模板替换与 `U+2028` 断行），将 `correct`、`wrong_answer`、`parse_failed`（未闭合 `</think>` 或无答案）、`inference_failed`（HTTP 500/断连）严格分列。
3. **D 侧去重并发与自然停止 MTP 采信率双报**：在稳态窗口按 D engine 去重求和报告实际并发（中点明细 + 峰值），并单独在**自然停止（`ignore_eos=False`）**下统计 `sum(accepted_delta) / sum(drafted_delta)`（保留分子分母，无损优化偏差 `<= ±0.5%`）。

---

## 三、八大高命中专项拦截用例构造清单（写 UT 必查）

1. **真实非对称几何与非零非对称初态**：必含非 2 幂局部头（如 TP16 `H_local=6→8 pad`）、`N > K` 与 `N <= K`、非对齐行数 `B ∈ {1, 3, 15, 16, 17, 21, 25, 56, 256, 257}`、非零非对称初态 `H0`（抓 VK/KV 意外转置）、非零真实 ABI Scale（严禁 `randint(0,1)` 全 0 scale 假单测！）。
2. **负/零/越界槽位 + 前后内存哨兵（Canary Guard）**：覆盖 `PAD_SLOT_ID = -1`、`null_block_id = 0`、`slot = num_pages`、`accepted = 0`；在状态池张量紧邻前后分配哨兵内存，断言核执行后哨兵 0 字节被改写（专抓 `ptr + (-1)*stride` 负偏移踩邻接张量）。
3. **非确定性融合核 30 轮正反序交错重放 + 行倒序不变性**：对真实派发行数 `{10, 560, 5120, 10240, 15360}` 正反序交错跑 30 轮（抓 UB 流水竞态），同时校验专家内行倒序输出一致 + 独立 CPU 精确量化标杆（防“30 次稳定算错同一结果”漏检）。
4. **`FRACTAL_NZ` 多种子临界舍入压力**：对 `rows ∈ {1, 13, 20, 40, 80, 128} × seeds {42, 137, 521, 991}` 测 ND vs NZ + `NPUGraph` 回放，抓靠近 FP16/BF16 舍入中点的累加翻转与 `npu_linear` 无法录图问题。
5. **稀疏候选空洞与全掩码 Causal 边界**：覆盖 `0（全 -1）, 1, 31, 32, 33, 255, 256, 257, 2048` 有效候选、**中间含 `-1` 空洞**（抓双核 `mid` 平分点漏数据）、**索引非负但全 `>= causal_threshold`**（抓 `MAX/SUM` 与跨卡 DCP 归并 `0*NaN`）。
6. **投机解码两轮 Reject-Resume 与跨页 Commit 探针**：① 页长 `896`、起点 `894`、`accepted=1..4` 跨页写回（`correction` 与 `key` 用非零可手算值，禁填全 0）；② Round A 跑 4 步后故意用极大值污染被拒后缀，Round B 按 `accepted=[1,2,3]` 续算，断言与逐步单 token 重算仅接受前缀严格一致。
7. **ArgMax 与 Embedding 极值边界**：ArgMax 显式注入 `NaN`、全 `-inf`、`+0.0` 与 `-0.0` 并存、`±30000`、跨 TP 分片同分平局；Embedding 测 `rows=0`、分片边界 `start / end-1` 与越界 ID `0 / start-1 / end / vocab-1`。
8. **7 项前端协议与离线流式解析回放**：覆盖 `</think>` 剥离后算术抽取、SSE 流式、`thinking=False`/`reasoning_effort="off"`、Tool Call `auto`+`named`+`role="tool"` 多段回传、多模态图像语义识别、`ignore_eos=True` 含特殊终止符的离线 `StreamingParserEngine` 零扣留回放。
9. **四类代数病态对抗样本与共享物理池跨组复槽毒化**：① 共线相同 Key（`K_i == K_j, beta -> 1`）与 `0.9` 高相关长链（拦截三角求逆/递推灾难性相消 `C39`）；② 距 BF16 中点 `1~4` 个 FP32 ULP 及 `63.5` 量化边界样本 + 多片非对称 `M=192`（同时校验量化码与 scale，拦截双重舍入 `C46` 与 2D `insert_slice` 重复片 `C34`）；③ 混合 KV 池先在 Group 0 留 `pending_acc > 0` 并向 `replay_cache` 填 `NaN`，释放 `block_id` 重分配给 Group 2 新请求，断言 `0` `NaN` 泄漏（拦截共享 `data_ptr()` 别名 `C40`）。
10. **跨图桶惰性缓冲切换、`total_tasks > 48` 子核碰撞与业务可达性四分类漏斗**：① 捕获多桶后执行 `T=256 ↔ T=4` 跨桶交替 50 轮投毒回放（拦截首次 `forward` 惰性初始化全局 `_WORKSPACE` `C43`）；② 纯 AIV 原地状态核必测 `total_tasks = 64 > 48`（拦截误用 `dav-c220` 96 子核双倍衰减 `C31`）及 HiSparse 侧池满槽 `1..LIMIT` 写入（拦截 `slot > 32u -> 0` 静默丢槽 `C42`）；③ 从生产故障构造单算子复现时区分「原始线上实参回放 / 业务可达等价边界 / ABI 合法极端输入 / 人工改坏 `cu_seqlens` 负控」，严禁用业务不可达的人工改坏负控冒充线上根因。

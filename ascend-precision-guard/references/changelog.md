# ascend-precision-guard 版本记录

## 0.4.1 · 2026-12-29

### 变更动机

经对 `E212` `msd_decode_moe_kernel` 源码与 `diagv1.log` 微架构二次复盘，明确单行专家空子核漂移的真实根因是“条件分支外无条件发射单缓冲 `DataCopy(sc/sb)`、分支内才消费配锁”引发的多通道 `PIPE_MTE2` 同址 WAW 乱序覆盖，而非常规需要 `PipeBarrier<PIPE_ALL>()` 刹停全流水；据此收紧 `PIPE_ALL` 使用边界并升级静态扫描规则。

### 修改点

- 修订 `code-review-checklist.md`、`historical-case-ledger.md` (`C51`)、`variable-length-and-npu-rounding.md` 与 `debugging-playbook.md`：确立**「生产/消费同域门控（将单缓冲 `DataCopy` 移入 `if (my_rows > 0)` 零 Barrier 根治且省带宽）→ 次选定向 `PipeBarrier<PIPE_MTE2>()` → 严禁将 `PipeBarrier<PIPE_ALL>()` 留作热循环常规同步（仅限排障二分探针或核退出边界）」**分级规范。
- 升级 `scripts/scan_precision_risks.py`：将原 `ASCENDC_IDLE_SUBCORE_NO_BARRIER` 替换为更精准的 `ASCENDC_UNCONSUMED_DMA_ON_EMPTY_BRANCH`，对同域门控的零 Barrier 正确代码零误报。

### 影响与兼容性

完全兼容既有 CLI 接口，消除引导开发者在循环内滥用 `PipeBarrier<PIPE_ALL>()` 的风险。

### 验证

通过 `test_scripts.py` 正例（分支外裸发 `DataCopy` 命中）与反例（同域门控零 Barrier 不误报）单测及 `skillctl.py validate --release`。

## 0.4.0 · 2026-12-29

### 变更动机

将 Qwen-4 Wave 9 ~ Wave 13 全栈攻关、异构交叉盲审（`E124/E132/E134/E141/E155/E167/E189/E199/E208/E212/E217`）及 DeepSWE C8 长上下文评测（`A41`）中拦截并根治的 PTA 队列死锁/捕图乱序、动态库 `dlsym` 递归符号劫持、AscendC 空子核跨轮漂移与 NPU 舍入/溢出新机理全面纳入防线。

### 修改点

- **`references/variable-length-and-npu-rounding.md` 双扩编**：
  - 非定长数据专属陷阱从 9 类扩至 **13 类**（新增 Chunked Prefill C8 `union_cache` BF16/C8 双轨撕裂、16K+ 同分块 QLI 边界反排、偏斜单行专家空子核与乱序页 WAR 幽灵竞态、`4096→4097` 块尾页 `0` 号页同址冲突与盲缩 `Mmad` 漏选）。
  - 昇腾 NPU 特有舍入机理从 `R01~R10` 扩至 **`R01~R13`**（新增 `R11` `AscendC::RoundMode::CAST_ROUND` ≠ IEEE RNE 须用 `CAST_RINT`、`R12` 真权重离群通道击穿 `Fixpipe DEQF16=1.0` `65504` 上限、`R13` 路由/QLI 打分/门控中间标量过早 `BF16` 截断翻转）。
- **历史病灶台账扩编至 60 类（`C01`~`C60`）与排障杀手锏扩至 15 项**：新增 `Z=0` 零门控物理探针与 `dlopen/dlsym` `DT_NEEDED` 递归劫持透视仪、同进程 `A1→B→A2` 基线自洽散列、异构盲审四大破坏性反例套件（`reuse=False`、`1/15` 行交替、质数尾行+乱序页表、`2^k` vs `2^k+1`）、当前块 BF16 `NaN` 投毒不变性测试、以及 GSM8K/GPQA 抽取器假阴性剥离与配对 McNemar 检验。
- **`scripts/scan_precision_risks.py` 自动化扫描增强**：新增 5 条高危代码静态拦截规则（`PTA_OPCOMMAND_CAPTURES_TENSOR`、`PTA_CAPTURE_DIRECT_LAUNCH_NO_DRAIN`、`ASCENDC_CAST_ROUND_NOT_RNE`、`ASCENDC_IDLE_SUBCORE_NO_BARRIER`、`TRITON_UNCLAMPED_SIGNED_SLOT_OFFSET`）及配套单测。

### 影响与兼容性

完全兼容既有 CLI 参数与内网工作台 `self_update.py` 自更新协议，零第三方依赖。

### 验证

通过 `test_scripts.py` 全套单测、`skillctl.py validate --release` 与脱敏扫描。

## 0.3.1 · 2026-12-26

### 变更动机

针对研发实践中“定长合成压测全绿、一上非定长真实数据集才暴雷”的高频漏检盲区，以及昇腾 NPU 微架构（Cube `FRACTAL_NZ` / Split-K、AIV `Sqrt/vrec`、Fixpipe 两级舍入、HCCL `BF16 AllReduce`、量化 GEMM 双 Scale 顺序）特有的数值舍入疑问，新增独立专题手册系统收口。

### 修改点

- 新增 `references/variable-length-and-npu-rounding.md`：
  - 系统归纳 **9 类仅在非定长（变长/混长/自然停止/部分块缓存）测试数据下触发的精度暴雷机理**（`1-token` 尾段量化分裂、混批 `4095` 非 64 对齐、短尾块 Split-K 跳变、自然早退动态缩桶尾行 `NaN`/惰性缓冲失绑、长短交错跨组 `block_id` 复槽串写、TND `cu_seqlens` 与 `slot=-1` 负偏移、短题不满 Tile 掩码与哑行同分截断、非整页 Prefix Cache 命中取整、自然停止思考链与工具接管）及 L1/L3 非定长反制门禁。
  - 系统建立 **昇腾 NPU 硬件与 CANN 算子 10 大特有精度舍入机理图谱（`R01`~`R10`）**（涵盖 `ND` vs `FRACTAL_NZ` 等距中点翻转、行数 `M` 触发 `Split-K`、`FP64→FP32→BF16/INT8` 双重舍入、AIV `Sqrt/Rsqrt/vrec` 1-ULP 与牛顿残差一步补偿、W8A8 `256→257` 行双 Scale 乘法顺序、C8 `p_scale=127` 台阶、`TP8 BF16 AllReduce` 分段折半 118 万元素漂移、批量 NZ 静默吞 `FP32` 返回 `BF16`、融合核省去中间 `BF16` 落盘舍入点、BiShengIR `vcadd` 2D vs 1D 归约树差异）。
- 更新 `SKILL.md` 与 `references/interception-and-gates.md` 接入该专题与 L3 非定长混长动态流门禁。

### 影响与兼容性

按需渐进加载，不改变现有 CLI 脚本参数，零第三方依赖。

### 验证

通过 `test_scripts.py` 全套单测、`skillctl.py validate --release` 与脱敏扫描。

## 0.3.0 · 2026-12-26

### 变更动机

将 2026 年 12 月中下旬在 Qwen-4（Wave 1~8 域级 Mega 算子、C8-HiSparse 冷热分层卸载、双 Die Fabric Lite-EP2、分片采样）与 Qwen-3.8-Next（S12/S13 分块 Prefill `1-token` 尾段路径分裂、C8 Union 表示断层、QLI 行数敏感、GDN/MoE 混批与 `DP+EP` 死锁拦截）中攻克的 18 类深水区隐蔽精度场景与 10 大高阶定位方法沉淀入库，正式纳入 `st-workbench-skills` 统一目录。

### 修改点

- **历史病灶台账扩容至 48 类（`C01`~`C48`）**：新增 `dav-c220` vs `dav-c220-vec` 96 子核双倍执行、Triton 显式 `cube` scope 混 `insert_slice` 被 `SplitMixKernel` 静默删写（0 写 3 读）、2D 动态 `insert_slice` 重复片、批量 NZ MatMul 静默忽略 `FP32` 输出与 16-align 83/84 层漏开、`1-token` Prefill 尾段 4.3× 量化分裂、C8 Union 当前页 BF16 覆盖断层、QLI 批行数敏感与 `MRV2 max_seq_len` 容量误判、`shared_expert_gate` `N=1` Split-K 失真与按请求循环 `DP+EP` 死锁、高相关长文 GDN BF16 Euler 求逆灾难性相消、混合 KV 池多 Group 共享 `data_ptr()` 别名致 Lazy Commit 偶发 `NaN`、混批 `4095` 非 64 对齐检查点失锁、HiSparse 块生命周期耦合与侧池 `slot>32u->0` 丢槽、ACLGraph 惰性首次分配 `_WORKSPACE` 跨桶脏读、双 Die P2P `512B` 伪共享、定长 `preempt==0` 隐蔽回 P 重算早停、`Sqrt` 1-ULP + `FP64→FP32→BF16` 双重舍入中点翻转、非贪心词表分片 `K'+1` 平局探针与 `int32 argsort` 回退 `AI_CPU` 等。
- **排障手册新增 10 大深水区杀手锏**：逐行 `CRC32` + `cu_seqlens` 零膨胀筛首差、进程内张量外科交叉互换与代数消元反解、NPU 前缀+CPU FP64 两级舍入反杀错误旧基线、补零 M-Tiling 隔离探针、配对翻转双侧二项精确检验、固定前缀 Logit-Boost + SQLite 微秒级到达回放、免 NPU `bishengir-compile` MLIR 写读守恒离线审计、线上 `trace.bin` + 多代次 BlockPool 投毒回放、4 类代数病态对抗输入、满载双锁窗 `msprof` X 光三验。
- **自动化脚本增强**：`scan_precision_risks.py` 新增 8 条编译标志/IR/图惰性缓冲/EP 循环死锁/整数排序/硬编码槽截断检测规则（支持 `.sh`/`.cmake`）；`audit_eval_outputs.py` 新增 `--expected-len` 定长总 token 守恒与隐蔽早停截断拦截。

### 影响与兼容性

完全兼容既有 `scan_precision_risks.py`、`audit_eval_outputs.py` 与 `self_update.py` 参数，仅使用 Python 3.10+ 标准库。

### 验证

`test_scripts.py` 全量单测（含新增 v0.3.0 静态扫描规则与定长回 P 重算早停审计单测）通过，并通过 `skillctl.py validate`。

## 0.2.6 · 2026-12-22

### 变更动机

建立覆盖代码检视、L0~L4 分级门禁与 7 步白/灰盒排障的全生命周期精度防线，支持内网工作台免私仓权限自更新。

### 修改点

- 收录 7 大检视域、L0~L4 门禁、7 步 SOP 与 `C01`~`C30` 跨项目案例台账，提供 `scan_precision_risks.py`、`audit_eval_outputs.py`、`self_update.py`。

### 影响与兼容性

零第三方依赖，支持离线与内网工作台双模式。

### 验证

`test_scripts.py` 单测通过。

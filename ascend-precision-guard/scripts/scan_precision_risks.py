#!/usr/bin/env python3
"""Static scanner for historical Ascend LLM inference precision risk patterns.

Supports scanning:
  - Unified diff / patch files (.diff, .patch, or `-` from stdin)
  - Source files or directories (.py, .h, .hpp, .cpp, .cc, .cu, .yaml, .yml)
  - Working tree git diff via `--git-diff [REF]`

Zero third-party dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

SCAN_EXTS = {".py", ".h", ".hpp", ".cpp", ".cc", ".c", ".cu", ".yaml", ".yml", ".sh", ".cmake"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "build", "dist"}


@dataclass
class Finding:
    rule_id: str
    severity: str  # CRITICAL | HIGH | MEDIUM
    case_ref: str
    gate: str
    file: str
    line: int
    title: str
    detail: str
    snippet: str


def _iter_added_lines_from_diff(diff_text: str) -> Iterable[tuple[str, int, str]]:
    cur_file = "<diff>"
    cur_line = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in diff_text.split("\n"):
        if raw.startswith("+++ "):
            path = raw[4:].strip()
            if path.startswith("b/"):
                path = path[2:]
            cur_file = path
            continue
        m = hunk_re.match(raw)
        if m:
            cur_line = int(m.group(1)) - 1
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            cur_line += 1
            yield cur_file, cur_line, raw[1:]
        elif not raw.startswith("-"):
            cur_line += 1


def _scan_lines(file_path: str, numbered_lines: list[tuple[int, str]]) -> list[Finding]:
    findings: list[Finding] = []
    ext = Path(file_path).suffix.lower()
    full_text = "\n".join(text for _, text in numbered_lines)

    def add(rule_id: str, sev: str, case_ref: str, gate: str, ln: int, title: str, detail: str, snip: str) -> None:
        findings.append(
            Finding(
                rule_id=rule_id,
                severity=sev,
                case_ref=case_ref,
                gate=gate,
                file=file_path,
                line=ln,
                title=title,
                detail=detail,
                snippet=snip.strip()[:160],
            )
        )

    # Whole-block / multi-line structural checks for Python files
    if ext == ".py":
        if "@triton.jit" in full_text and "tl.dot(" in full_text and re.search(r"\btl\.(?:exp|sum)\s*\(", full_text):
            ln = next((n for n, t in numbered_lines if "tl.dot(" in t), numbered_lines[0][0] if numbered_lines else 1)
            add(
                "TRITON_CV_MIXED_KERNEL",
                "CRITICAL",
                "C14",
                "L1 (NaN-poisoned NPUGraph triple-replay)",
                ln,
                "Triton 单核混编 Cube (tl.dot) 与 Vector 归约/指数",
                "BiShengIR 单核混用 AIC tl.dot 与 AIV Softmax 在 NPUGraph.replay() 下曾发生 50% 元素半块污染；若涉 int8 tl.trans 还会触发 L0B zN 分形错位。",
                "tl.dot(...) + tl.exp/tl.sum(...) in @triton.jit",
            )

        if "ctypes" in full_text and ("stream" in full_text.lower() or "launch" in full_text.lower()):
            if "_npu_getCurrentRawStream" not in full_text:
                ln = next((n for n, t in numbered_lines if "ctypes" in t), 1)
                add(
                    "RAW_STREAM_CTYPES_NO_DRAIN",
                    "CRITICAL",
                    "C05",
                    "L1 + L3 (TASK_QUEUE_ENABLE=1 ACLGraph & all-DP-rank probe)",
                    ln,
                    "外部 ctypes 内核发射疑似未排空 torch_npu TaskQueue",
                    "前置算子走异步 TaskQueue 而后置 ctypes 直发底层流会在 ACLGraph 录图时发生主机乱序竞态（首 token 吐 `!` / NaN），须通过 _npu_getCurrentRawStream 排空。",
                    "ctypes launch without _npu_getCurrentRawStream",
                )

        if re.search(r'core_mode\s*=\s*["\']cube["\']|scope\.cube\s*\(', full_text) and re.search(
            r"\b(?:insert_slice|tl\.join)\s*\(", full_text
        ):
            ln = next((n for n, t in numbered_lines if "insert_slice" in t or "tl.join" in t), 1)
            add(
                "TRITON_CUBE_SCOPE_VECTOR_SLICE",
                "CRITICAL",
                "C32",
                "L0/L1 (bishengir-compile MLIR SplitMixKernel store==load audit & non-zero output gate)",
                ln,
                "显式 Cube 作用域内混入 insert_slice / tl.join 向量拼接原语",
                "BiShengIR SplitMixKernel Pass 拆分显式 cube scope 时会静默丢弃全部跨核 workspace hivm.hir.store（变成 0 写 3 读，编译运行 0 报错但输出全 0/垃圾值）。",
                "core_mode='cube' + insert_slice/tl.join",
            )

    if ext in {".h", ".hpp", ".cpp", ".cc", ".c", ".cu"}:
        if re.search(r"\b(?:CrossCoreSetFlag|CrossCoreWaitFlag|SyncAll)\b", full_text) and "SetSyncBaseAddr" not in full_text:
            ln = next(
                (n for n, t in numbered_lines if re.search(r"\b(?:CrossCoreSetFlag|CrossCoreWaitFlag|SyncAll)\b", t)),
                1,
            )
            add(
                "ASCENDC_CROSS_CORE_NO_SYNC_BASE",
                "CRITICAL",
                "C31",
                "L1 (bare MIX kernel rtGetC2cCtrlAddr + SetSyncBaseAddr & 30x NPUGraph replay)",
                ln,
                "AscendC 跨核同步核内未见 SetSyncBaseAddr(ffts_addr)",
                "裸 MIX 核独立 .so 启动时默认 ffts_base_addr=0，未在入口调 SetSyncBaseAddr 即执行 CrossCoreSetFlag/SyncAll 会触发 0x8000 非法 GM 访问。",
                "CrossCoreSetFlag/WaitFlag/SyncAll without SetSyncBaseAddr",
            )

        if "currentStreamCaptureStatus" in full_text and not re.search(r"\.stream\s*\(\s*true\s*\)", full_text):
            ln = next((n for n, t in numbered_lines if "currentStreamCaptureStatus" in t), 1)
            add(
                "PTA_CAPTURE_DIRECT_LAUNCH_NO_DRAIN",
                "CRITICAL",
                "C50",
                "L1 (reuse=False route-mutated ACLGraph recapture + msprof kernel order check)",
                ln,
                "ACLGraph 捕图直发分支疑似未先调用 getCurrentNPUStream().stream(true) 排空 PTA 主机队列",
                "TASK_QUEUE_ENABLE=1 下前序 PTA 算子滞留主机队列，捕图期绕过 OpCommand 直发底层流会导致自定义核“插队”早于生产者入图读到旧值（事后查返回张量还看似全对）。",
                "currentStreamCaptureStatus without .stream(true) drain",
            )

    for idx, (ln, line) in enumerate(numbered_lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue

        window_prev = "\n".join(t for _, t in numbered_lines[max(0, idx - 4) : idx + 1])
        window_next = "\n".join(t for _, t in numbered_lines[idx : min(len(numbered_lines), idx + 5)])

        if ext == ".py":
            # 1. Host UVA 2D advanced indexing
            if re.search(r"(?:all_token_ids\.gpu|uva|host_register|\bregistered\w*)\s*\[[^\[\]]+,[^\[\]]+\]", line):
                add(
                    "UVA_2D_BROADCAST_INDEX",
                    "CRITICAL",
                    "C01",
                    "L1 (UVA dual-request slot swap & GatherV3AiCore check)",
                    ln,
                    "Host UVA 映射张量使用多维索引",
                    "昇腾 A3 AI CPU 不支持解引用映射 Host 内存；多维广播索引会静默回退 IndexAiCpu，返回 SUCCESS 却全填 0xffffffff (-1/NaN)，必须展平为一维调 index_select。",
                    line,
                )

            # 2. Pad / view -> FRACTAL_NZ without .clone()
            if ("ACL_FORMAT_FRACTAL_NZ" in line or "FRACTAL_NZ" in line) and "npu_format_cast" in window_prev:
                if re.search(r"\b(?:pad|view|reshape| permute|transpose)\b", window_prev) and ".clone()" not in window_prev:
                    add(
                        "PAD_VIEW_TO_FRACTAL_NZ",
                        "CRITICAL",
                        "C03",
                        "L1 (H_local=6->8 non-power-of-2 shard & 4-seed NZ replay)",
                        ln,
                        "Pad/Transpose 降维视图转 FRACTAL_NZ 前疑似缺少 .clone()",
                        "3D padded/sliced base 的 2D view（即使 .contiguous()）仍可能保留跨度污染 FRACTAL_NZ 分块（曾致 TP16 采信率跌至 1.5%），转 NZ 前须 .clone() 物化。",
                        line,
                    )

            # 3. Triton dynamic CV pipeline or unmasked tl.exp
            if "enable_dynamic_cv_pipeline" in line and "True" in line:
                add(
                    "A3_DYNAMIC_CV_PIPELINE",
                    "CRITICAL",
                    "C14",
                    "L1 (A3 vs A5 SoC target gate)",
                    ln,
                    "开启 enable_dynamic_cv_pipeline=True 在 A3 上存在切片同步失效风险",
                    "动态 CV 流水仅 91095 (A5) 支持，A3 (910_93) 开启曾导致 32/48 组切片输出全部算错。",
                    line,
                )

            if "tl.exp(" in line and "tl.where" not in window_prev and "tl.where" not in window_next:
                add(
                    "TRITON_UNMASKED_EXP",
                    "HIGH",
                    "C14/C24",
                    "L1 (empty-tile / pad-mask NaN-poisoned test)",
                    ln,
                    "tl.exp 调用附近未见 tl.where 掩码或上限截断",
                    "空候选块 (-inf) 或强衰减未加 tl.where(keep, ..., 0.0) 与上限 clip 会产生 NaN 击穿整行累加器。",
                    line,
                )

            # 4. Dynamo warmup metadata=None constant folding 0 / implicit D2H sync
            if re.search(r"\battn_metadata\b.*\bif\b.*\battn_metadata\b.*\belse\s+0\b", line):
                add(
                    "DYNAMO_METADATA_ZERO_FOLD",
                    "CRITICAL",
                    "C04",
                    "L1 + L3 (torch.compile warmup -> decode non-zero assertion)",
                    ln,
                    "Python 层三元表达式在 attn_metadata=None 时返回 0",
                    "Dynamo 预热期 attn_metadata=None 会将常量 0 焊死进 FX 图，线上真实 Decode 把整层输出全写零；应在 opaque custom op 内从 forward_context 动态读取。",
                    line,
                )

            if re.search(r"\.(?:item|cpu)\(\)", line) and not re.search(r"(?:test|bench|debug|log|print|init)", file_path.lower()):
                add(
                    "IMPLICIT_D2H_IN_GRAPH_PATH",
                    "HIGH",
                    "C13",
                    "L1 (NPUGraph capture & zero aten::item sync counter)",
                    ln,
                    "运行路径出现 .item() / .cpu() 隐式主机同步",
                    "在模型前向或元数据热路径调用 .item()/.cpu() 会打断 ACLGraph 捕获或引入高频流同步，建议改为设备侧布尔掩码或张量参数。",
                    line,
                )

            # 5. Speculative decode stale seq_lens_cpu
            if "seq_lens_cpu" in line and re.search(r"(?:draft|dspark|mtp|spec_decode|dcp)", file_path.lower() + " " + window_prev.lower()):
                add(
                    "STALE_SEQ_LENS_CPU_IN_SPEC",
                    "CRITICAL",
                    "C12",
                    "L0/L1 (r>0 Reject-Resume metadata length contract test)",
                    ln,
                    "投机解码路径读取 seq_lens_cpu 存在未扣减 num_rejected 风险",
                    "MRV2 propose 阶段 GPU 已扣减 r 个被拒草稿 token，但 seq_lens_cpu 尚未刷新；用于推导无掩码 history FIA 边界会导致偷看未来草稿 KV 并双重计入。",
                    line,
                )

            # 6. Strided KV / Scale cache Python advanced indexing write
            if re.search(r"(?:kv_cache|k_cache|v_cache|scale\w*)\s*\[[^\]]*(?:slot|idx|indices)[^\]]*\]\s*=", line):
                add(
                    "STRIDED_CACHE_INDEX_PUT",
                    "CRITICAL",
                    "C16",
                    "L3 (concurrent PD KV transfer + C8 scale integrity check)",
                    ln,
                    "对 KV/Scale 缓存视图使用 Python 高级索引赋值",
                    "NPU 上对 strided 页面视图做高级索引赋值会触发 IndexPutV2/ViewCopy 整页读改写，踩坏并发 SDMA 传输页的 E8M0 scale（引发 NaN / `!!!!`），须改用 stride-aware Triton scatter。",
                    line,
                )

            # 7. Out-of-place rotary_emb ignored / tuple unpack overwriting gate / empty_like(initial_state)
            if re.match(r"^\s*(?:self\.)?rotary_emb\s*\(", line):
                add(
                    "OUT_OF_PLACE_ROPE_IGNORED",
                    "CRITICAL",
                    "C21",
                    "L1 (RoPE output non-identity assertion & MTP acceptance check)",
                    ln,
                    "调用 rotary_emb 未接收返回值",
                    "不同于 CUDA 原地修改，Ascend rotary_emb 返回新 (q, k) 元组；丢弃返回值会导致写入未旋转 K 使采信率崩盘。",
                    line,
                )

            if re.search(r",\s*gate\s*=\s*\w*preprocess\w*\(", line) and "gate" in "\n".join(
                t for _, t in numbered_lines[max(0, idx - 8) : idx]
            ):
                add(
                    "GATE_OVERWRITTEN_BY_NONE_UNPACK",
                    "CRITICAL",
                    "C11",
                    "L1/L4 (unfused path standalone gate non-None assertion)",
                    ln,
                    "解包 preprocess 返回值疑似覆盖已计算的独立 gate 变量",
                    "未融合路径返回 None 会静默抹掉独立 g_proj 算出的 gate（曾致 Kimi-K3 GPQA 跌至 53.33%），应解包到临时变量 fused_gate 判非空后再赋值。",
                    line,
                )

            if re.search(r"empty_like\s*\(\s*initial_state", line) and ".copy_(" not in window_next:
                add(
                    "UNINITIALIZED_INITIAL_STATE_SCRATCH",
                    "CRITICAL",
                    "C21",
                    "L1 (non-zero initial_state inplace=False parity test)",
                    ln,
                    "empty_like(initial_state) 分配临时缓冲后未见 .copy_(initial_state)",
                    "当 inplace_final_state=False 时直接把未初始化 empty_like 缓冲传给底层核会彻底丢失历史初态或读入垃圾 NaN。",
                    line,
                )

            # 8. Dynamic batch rows in @lru_cache or tl.constexpr / hardcoded single SKU
            if "tl.constexpr" in line and re.search(r"\b(?:rows|num_tokens|batch_size|seq_len|n_rows)\s*:\s*tl\.constexpr", line):
                add(
                    "DYNAMIC_DIM_IN_CONSTEXPR",
                    "HIGH",
                    "C30",
                    "L1 (rows=1..32 O(1) JIT cache miss <= 2 assertion)",
                    ln,
                    "动态批次/序列维度被声明为 tl.constexpr",
                    "动态 unpadded 行数进入编译 key 会冲垮缓存并在稳态服务中触发秒级在线同步编译停顿。",
                    line,
                )

            if re.search(r'["\']Ascend910_93\d{2}["\']', line):
                add(
                    "HARDCODED_SINGLE_A3_SKU",
                    "HIGH",
                    "C28",
                    "L0 (HardwareCapability multi-SKU unit test)",
                    ln,
                    "硬编码单一 A3 SoC SKU 字符串",
                    "A3 含 9382/9362 等多款 SKU，硬编码单一字符串会漏掉同代芯片或混入异构核数假设，应统一使用 HardwareProfile / HardwareCapability。",
                    line,
                )

            if "tl.split(" in line:
                add(
                    "TRITON_TL_SPLIT_REGRESSION",
                    "HIGH",
                    "C34",
                    "L1 (micro-benchmark latency gate vs 1D strided load)",
                    ln,
                    "Triton 核内调用 tl.split 存在栈/UB 标量拆解性能雪崩风险",
                    "昇腾后端对多步打包向量调 tl.split 曾导致核耗时暴涨 34.9 倍（1.6ms -> 56ms），建议改用固定步长/一维偏移直接加载。",
                    line,
                )

            if re.search(r"if\s+_[A-Z0-9_]*(?:WORKSPACE|BUF|ARANGE|SCRATCH)[A-Z0-9_]*\s+is\s+None\s*:", line):
                add(
                    "LAZY_GLOBAL_WORKSPACE_IN_GRAPH",
                    "CRITICAL",
                    "C43",
                    "L1 (multi-bucket T=256 <-> T=4 alternating 50x poisoned ACLGraph replay)",
                    ln,
                    "疑似在运行期惰性首次分配全局 Workspace / 常量缓冲",
                    "ACLGraph 多桶捕获时惰性初始化只会被录进第 1 个触发的图桶，其余图桶跨桶回放将读取未初始化脏内存或悬空指针；必须在捕图前按最大容量一次性 eager 预分配。",
                    line,
                )

            if re.search(r"\b(?:self\.mlp|self\.experts|fused_moe)\s*\(", line) and re.search(
                r"^\s*for\s+\w+.*:\s*$", window_prev, re.MULTILINE
            ):
                add(
                    "PER_REQ_LOOP_AROUND_EP_MOE",
                    "CRITICAL",
                    "C38",
                    "L2/L3 (DP>1 + EP unequal request count per rank collective test)",
                    ln,
                    "Python for 循环内疑似按请求逐条调用 MoE / EP 模块",
                    "在 DP>1 + EP 下各 DP rank 混批请求数不等时，按请求循环调用含 EP 集合通信的模块会导致跨卡集合通信次数失配，瞬间触发 HCCL 507014 死锁。",
                    line,
                )

            if "argsort(" in line and re.search(r"(?:int32|int64|token_id|ids|idx)", line.lower()) and "float" not in line.lower():
                add(
                    "NPU_INT_ARGSORT_AICPU",
                    "HIGH",
                    "C47",
                    "L1 (msprof Accelerator Core == 0 AI_CPU check)",
                    ln,
                    "对整数 ID 调用 argsort 在昇腾上存在静默回退 AI_CPU 风险",
                    "A3 上 int32/int64 argsort 易回退 AI_CPU 拖垮延迟；词表或候选 ID <= 2^24 (16,777,216) 时可先转 FP32 精确整数承载排序以 100% 留驻 AI Core。",
                    line,
                )

            if "--cce-aicore-arch=dav-c220" in line and not re.search(r"dav-c220-(?:vec|cube)", line):
                if re.search(r"(?:vec|aiv|commit|prep|gather|union|norm|rope)", (file_path + " " + full_text).lower()):
                    add(
                        "ASCENDC_AIV_WRONG_ARCH_FLAG",
                        "CRITICAL",
                        "C31",
                        "L0/L1 (total_tasks=64 > 48 in-place idempotency & block count check)",
                        ln,
                        "纯 Vector 算子编译疑似误用 --cce-aicore-arch=dav-c220（缺少 -vec）",
                        "dav-c220 为 1:2 MIX 模式，<<<48>>> 实际拉起 96 个 AIV 子核而 GetBlockNum() 仍返 48，导致 task>=48 被双核并发重复执行（二次原地衰减或越界）！纯 AIV 核必须用 dav-c220-vec。",
                        line,
                    )

            if "@triton.jit" in full_text and re.search(r"\+\s*\bslot\w*\s*\*\s*\w*stride", line):
                if not re.search(r"(?:tl\.where|tl\.maximum|>=?\s*0|>\s*0|valid|safe_slot)", window_prev + "\n" + line):
                    add(
                        "TRITON_UNCLAMPED_SIGNED_SLOT_OFFSET",
                        "CRITICAL",
                        "C54",
                        "L0/L1 (slot=[-2147483648, -1, 0, num_slots] sentinel canary boundary test)",
                        ln,
                        "Triton 核内疑似将未钳位的有符号 slot 直接乘以大步长计算 GM 地址",
                        "传入 padding 负槽 (slot=-1) 或越界槽时即使下游 load 带 mask，未钳位的有符号 64 位偏移仍可能触发越界寻址；须先钳位至安全地址 0 且写回侧用标量 if 整块跳过。",
                        line,
                    )

        elif ext in {".h", ".hpp", ".cpp", ".cc", ".c", ".cu"}:
            # C++ / AscendC / TileLang checks
            if re.search(r"(?:uint32_t|size_t|unsigned)\s*\(\s*\([^)]*stride[^)]*-\s*[^)]*(?:width|cols|dim)", line) or re.search(
                r"\bstride\w*\s*-\s*(?:width|cols|head_dim|hidden)", line
            ):
                if "uint" in line or "size_t" in line:
                    add(
                        "UNSIGNED_DMA_STRIDE_UNDERFLOW",
                        "CRITICAL",
                        "C10",
                        "L1 (broadcast stride=0 & narrow slice stride < width rejection test)",
                        ln,
                        "无符号 DMA 行间距 (stride - width) 存在下溢越界风险",
                        "当传入广播张量 (stride=0) 或窄步长视图 (stride < width) 时无符号减法会下溢为巨型偏移，准入层须显式校验 stride >= width。",
                        line,
                    )

            if re.search(r"if\s*\(\s*false\s*\)", line) and re.search(r"WaitFlag|PipeBarrier|Sync", window_next):
                add(
                    "DISABLED_SYNC_IF_FALSE",
                    "CRITICAL",
                    "C08",
                    "L1 + msSanitizer synccheck/racecheck",
                    ln,
                    "检测到 if (false) 屏蔽硬件流水同步指令",
                    "屏蔽 WaitFlag/PipeBarrier 会造成多核/双缓冲间歇性数据竞争，必须恢复真实同步或彻底移除死分支。",
                    line,
                )

            if re.search(r"if\s*\(\s*!\s*(?:eligible|supported|valid)\w*\s*\)\s*return\s*;", line):
                add(
                    "SILENT_NOOP_KERNEL_RETURN",
                    "CRITICAL",
                    "C08",
                    "L1 (ineligible shape fail-closed exception test)",
                    ln,
                    "算子不满足条件时静默 return 吐出未初始化 GM 内存",
                    "C++/内核层静默无操作返回会让下游消费全垃圾/NaN 输出，应显式返回错误码、TORCH_CHECK 抛错或路由完整 fallback。",
                    line,
                )

            if "Duplicate(" in line and "DataCopy(" in window_next and "PipeBarrier" not in window_next and "SetFlag" not in window_next:
                add(
                    "ASCENDC_UB_REUSE_WITHOUT_BARRIER",
                    "HIGH",
                    "C08/C15",
                    "L1 (30x interleaved replay + msSanitizer racecheck/synccheck)",
                    ln,
                    "AscendC Duplicate + DataCopy 邻近窗口未见显式流水屏障",
                    "若连续复用同一片局部/栈上 UB 发起异步 MTE3 搬出而未加 PipeBarrier/Flag，下一次 Duplicate 会踩坏尚未搬完的数据（如 QSFA 空行 output/SUM/MAX 串写）。",
                    line,
                )

            if re.search(r"if\s*\((?:[^()]|\([^()]*\))*\bslot\w*\s*>\s*\d+u?\s*\)\s*slot\w*\s*=\s*0", line):
                add(
                    "HARDCODED_SLOT_UPPER_CLAMP",
                    "CRITICAL",
                    "C42",
                    "L1 (full concurrency 1..LIMIT slot write & readback test)",
                    ln,
                    "内核存在硬编码槽上限超界静默归零 (slot > N -> slot = 0)",
                    "并发扩容越过硬编码常量后会将高槽位请求的数据静默写进 0 号槽导致自身索引全丢且污染 0 槽，应改由编译宏统一注入并显式越界报错。",
                    line,
                )

            if "SetCustomHandler" in line and "is_trivially_copyable" not in full_text:
                handler_win = "\n".join(t for _, t in numbered_lines[max(0, idx - 2) : min(len(numbered_lines), idx + 6)])
                if re.search(r"SetCustomHandler\s*\(\s*\[\s*=\s*\]", handler_win) or re.search(
                    r"SetCustomHandler\s*\(\s*\[[^\]]*\b(?:tensor|weight|input|output|out|x|y)\w*",
                    handler_win,
                    re.IGNORECASE,
                ):
                    add(
                        "PTA_OPCOMMAND_CAPTURES_TENSOR",
                        "CRITICAL",
                        "C49",
                        "L3 (high-concurrency TaskQueue stress + static_assert(is_trivially_copyable_v<Pod>))",
                        ln,
                        "OpCommand::SetCustomHandler 闭包疑似按值捕获 at::Tensor（未见纯 POD 静态断言）",
                        "后台异步队列线程析构 at::Tensor 调 THPVariable_clear 会反向争抢 Python GIL，与主线程 OpCommand::Run 争抢队列锁形成 AB-BA 永久死锁；必须提取裸指针封装纯 POD + recordStream。",
                        line,
                    )

            if "RoundMode::CAST_ROUND" in line:
                add(
                    "ASCENDC_CAST_ROUND_NOT_RNE",
                    "HIGH",
                    "C55/R11",
                    "L0 (FP64->FP32->RNE BF16 tie-midpoint 100% 0-ULP parity test)",
                    ln,
                    "AscendC 使用 RoundMode::CAST_ROUND（四舍五入远离零）而非 IEEE-754 RNE",
                    "昇腾 ISA 中 CAST_ROUND 在 0.5 ULP 偶数下界中点会与 PyTorch 默认 RNE 产生约 0.16% 的 1-ULP 偏差；需严格 0-ULP 对齐时应改用 RoundMode::CAST_RINT。",
                    line,
                )

            if "CrossCoreWaitFlag" in line:
                pre_win = "\n".join(t for _, t in numbered_lines[max(0, idx - 12) : idx])
                post_win = "\n".join(t for _, t in numbered_lines[idx : min(len(numbered_lines), idx + 8)])
                has_unawaited_dma = (
                    re.search(r"\bDataCopy(?:Pad)?\s*\(", pre_win) is not None
                    and "WaitFlag" not in pre_win.split("DataCopy")[-1]
                    and not re.search(r"if\s*\([^)]*(?:rows|count|num|len)\w*\s*>\s*0", pre_win)
                )
                skips_on_empty = (
                    re.search(r"if\s*\([^)]*(?:rows|count|num|len)\w*\s*(?:>\s*0|==\s*0)[^)]*\)", post_win) is not None
                    and "PipeBarrier<PIPE_MTE2>" not in post_win
                    and "PipeBarrier<PIPE_ALL>" not in post_win
                )
                if has_unawaited_dma and skips_on_empty:
                    add(
                        "ASCENDC_UNCONSUMED_DMA_ON_EMPTY_BRANCH",
                        "CRITICAL",
                        "C51",
                        "L1 (1-row / 15-row alternating skewed-expert 720x replay gate)",
                        ln,
                        "条件分支外无条件发射 DataCopy 而消费同步在有效行分支内（空子核单缓冲 UB 同址 WAW 风险）",
                        "当 my_rows == 0 跳过消费侧 WaitFlag 时，本拍未消费的在途 PIPE_MTE2 会与下一拍同址 DataCopy 发生多通道乱序 WAW 覆盖（局部 128 列漂移）；首选将 DataCopy 移入 if (my_rows > 0) 同域门控（零 Barrier 省带宽），次选用定向 PipeBarrier<PIPE_MTE2>()，慎用 PipeBarrier<PIPE_ALL>()（仅作排障二分探针）。",
                        line,
                    )

        elif ext in {".sh", ".cmake"}:
            if "--cce-aicore-arch=dav-c220" in line and not re.search(r"dav-c220-(?:vec|cube)", line):
                if re.search(r"(?:vec|aiv|commit|prep|gather|union|lite_ep)", (file_path + " " + line).lower()):
                    add(
                        "ASCENDC_AIV_WRONG_ARCH_FLAG",
                        "CRITICAL",
                        "C31",
                        "L0/L1 (total_tasks=64 > 48 in-place idempotency & block count check)",
                        ln,
                        "构建脚本对疑似纯 AIV 算子使用 --cce-aicore-arch=dav-c220（缺少 -vec）",
                        "纯 AIV 核用 dav-c220 编译会按 MIX 1:2 拉起双倍 AIV 子核导致 task>=48 双核重复执行或挂死，必须显式传 --cce-aicore-arch=dav-c220-vec。",
                        line,
                    )

        elif ext in {".yaml", ".yml"}:
            if re.search(r"^\s*baseline\s*:\s*0(?:\.0+)?\s*$", line) or re.search(r"^\s*threshold\s*:\s*100(?:\.0+)?\s*$", line):
                add(
                    "CI_FALSE_GREEN_THRESHOLD",
                    "CRITICAL",
                    "C11",
                    "L4 (CI accuracy baseline enforcement)",
                    ln,
                    "评测配置存在 baseline: 0 或 threshold: 100 假绿门禁",
                    "曾导致 Kimi-K3 Nightly GPQA 暴跌至 53.33% 仍被标为 pass，必须设置真实基线与严格容差（如 <= 1~3%）。",
                    line,
                )

    return findings


def scan_target(path_str: str) -> list[Finding]:
    if path_str == "-":
        diff_text = sys.stdin.read()
        return _scan_diff_text(diff_text)

    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {path_str}")

    if p.is_file():
        if p.suffix.lower() in {".diff", ".patch"}:
            return _scan_diff_text(p.read_text(encoding="utf-8", errors="replace"))
        lines = p.read_text(encoding="utf-8", errors="replace").split("\n")
        return _scan_lines(str(p), [(i + 1, t) for i, t in enumerate(lines)])

    results: list[Finding] = []
    for root, dirs, files in os.walk(p):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fname in sorted(files):
            fpath = Path(root) / fname
            if fpath.suffix.lower() in SCAN_EXTS:
                lines = fpath.read_text(encoding="utf-8", errors="replace").split("\n")
                results.extend(_scan_lines(str(fpath), [(i + 1, t) for i, t in enumerate(lines)]))
    return results


def _scan_diff_text(diff_text: str) -> list[Finding]:
    by_file: dict[str, list[tuple[int, str]]] = {}
    for fname, ln, text in _iter_added_lines_from_diff(diff_text):
        by_file.setdefault(fname, []).append((ln, text))
    results: list[Finding] = []
    for fname, numbered in by_file.items():
        results.extend(_scan_lines(fname, numbered))
    return results


def _normalize_severity_arg(raw: str) -> str:
    up = raw.strip().upper()
    if up in ("NONE", ""):
        return "NONE"
    if up in ("CRITICAL", "HIGH", "MEDIUM"):
        return up
    if len(up) == 2 and up[0] == "P" and up[1] in "012":
        idx = int(up[1])
        return ("CRITICAL", "HIGH", "MEDIUM")[idx]
    raise argparse.ArgumentTypeError(f"Unsupported severity level: {raw}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan diffs or source files for Ascend LLM precision bug patterns.")
    parser.add_argument("targets", nargs="*", help="Files, directories, .diff/.patch files, or '-' for stdin diff.")
    parser.add_argument("--git-diff", nargs="?", const="HEAD", default=None, help="Scan `git diff <REF>` in current repo.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    parser.add_argument(
        "--fail-on",
        type=_normalize_severity_arg,
        default="NONE",
        help="Exit 1 if severity >= level found (CRITICAL/P0, HIGH/P1, MEDIUM/P2, none).",
    )
    parser.add_argument("--auto-update", action="store_true", help="Auto self-update from KernelScope if outdated.")
    parser.add_argument("--no-update-check", action="store_true", help="Skip non-blocking KernelScope version check.")
    args = parser.parse_args(argv)

    try:
        import self_update  # type: ignore

        self_update.maybe_notify_or_auto_update(auto_update=args.auto_update, no_update_check=args.no_update_check)
    except Exception:
        pass

    findings: list[Finding] = []
    if args.git_diff is not None:
        proc = subprocess.run(
            ["git", "diff", "--unified=3", args.git_diff],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            print(f"git diff failed: {proc.stderr.strip()}", file=sys.stderr)
            return 2
        findings.extend(_scan_diff_text(proc.stdout))

    for target in args.targets:
        findings.extend(scan_target(target))

    if not args.targets and args.git_diff is None:
        parser.print_help()
        return 2

    sev_rank = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1}
    findings.sort(key=lambda f: (-sev_rank.get(f.severity, 0), f.file, f.line))

    if args.json:
        print(json.dumps({"total": len(findings), "findings": [asdict(f) for f in findings]}, ensure_ascii=False, indent=2))
    else:
        if not findings:
            print("[OK] 未检出已知静态高危精度代码模式（仍须按 references/code-review-checklist.md 人工核查上下文语义契约）。")
        else:
            print(f"检出 {len(findings)} 处疑似高危精度代码模式：")
            for f in findings:
                print(f"\n[{f.severity}] {f.rule_id} ({f.case_ref}) @ {f.file}:{f.line}")
                print(f"  风险: {f.title}")
                print(f"  机理: {f.detail}")
                print(f"  必补门禁: {f.gate}")
                print(f"  代码: {f.snippet}")

    if args.fail_on != "NONE":
        threshold = sev_rank[args.fail_on]
        if any(sev_rank.get(f.severity, 0) >= threshold for f in findings):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

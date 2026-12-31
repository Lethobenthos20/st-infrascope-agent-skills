#!/usr/bin/env python3
"""Static micro-architecture preflight checker for Ascend NPU operator tiling & fusion plans.

Diagnoses high-frequency negative-optimization cliffs before hardware runs:
  1. AIC / AIV wave tail cliff (e.g., N=3072 -> 3088 hitting a 25th block on 24-AIC A3).
  2. Non-16-aligned M rows on FRACTAL_NZ MatMul (e.g., M=40 triggering 86.9% Scalar tail stall).
  3. Per-step active UB budget vs hardware double-buffering (multibuffer <= 50% UB) & spill limits.
  4. Multi-layer / multi-chunk working-set L2 self-eviction risk (> L2 capacity FIFO thrashing).
  5. Ultra-narrow inner K (K <= 4) forced Cubeization warning (MAC < 5%, packing/sync tax > 60%).

Zero third-party dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass

PROFILES: dict[str, dict[str, int]] = {
    "a2": {"aic": 24, "aiv": 48, "ub_kib": 192, "l1_kib": 512, "l2_mib": 192},
    "a3": {"aic": 24, "aiv": 48, "ub_kib": 192, "l1_kib": 512, "l2_mib": 192},
    "a3_20c": {"aic": 20, "aiv": 40, "ub_kib": 192, "l1_kib": 512, "l2_mib": 192},
    "a5": {"aic": 36, "aiv": 72, "ub_kib": 216, "l1_kib": 512, "l2_mib": 256},
}


@dataclass
class Advisory:
    code: str
    severity: str  # CRITICAL | HIGH | INFO
    message: str
    remedy: str


def analyze_plan(
    hw: str,
    core_kind: str,
    m: int,
    n: int,
    k: int,
    tile_m: int,
    tile_n: int,
    active_ub_kib: float,
    working_set_mib: float,
    nz_matmul: bool = False,
    explicit_blocks: int | None = None,
    cross_core_sync: bool = False,
) -> dict[str, object]:
    spec = PROFILES[hw]
    num_cores = spec["aic"] if core_kind == "aic" else spec["aiv"]
    ub_max = float(spec["ub_kib"])
    ub_safe_explicit = ub_max - 16.0  # Reserve 8~16 KiB top stack / compiler spill slots (E155 180.75 KiB overflow)
    ub_half = ub_max * 0.5
    l2_max = float(spec["l2_mib"])

    grid_m = math.ceil(m / tile_m) if tile_m > 0 and m > 0 else 1
    grid_n = math.ceil(n / tile_n) if tile_n > 0 and n > 0 else 1
    blocks = explicit_blocks if explicit_blocks is not None else (grid_m * grid_n)

    waves = math.ceil(blocks / num_cores) if blocks > 0 else 0
    rem = blocks % num_cores
    last_wave_util = 1.0 if (blocks > 0 and rem == 0) else (rem / num_cores if blocks > 0 else 0.0)
    overall_wave_efficiency = (blocks / (waves * num_cores)) if waves > 0 else 0.0

    advisories: list[Advisory] = []

    # 1. Wave cliff check (especially 1..25% occupied tail wave right after full wave)
    if waves >= 2 and 0 < rem <= max(2, num_cores // 4):
        advisories.append(
            Advisory(
                code="WAVE_TAIL_CLIFF",
                severity="HIGH",
                message=(
                    f"分核块数 blocks={blocks} 在 {num_cores} 个 {core_kind.upper()} 上需跑 {waves} 波，"
                    f"末波仅激活 {rem}/{num_cores} 核（利用率 {last_wave_util:.1%}，整体波效率 {overall_wave_efficiency:.1%}）。"
                ),
                remedy=(
                    "检查是否因拼入窄门控/padding 刚越过整波边界（如 A3 24-AIC 下 N=3072->3088 跌入第 25 块悬崖）；"
                    "考虑拆回独立单流投影、调整 tile 尺寸，或对余数块启用 Split-K 拆尾（如 SK3）。"
                ),
            )
        )
    elif waves == 1 and 0 < blocks < int(num_cores * 0.75):
        advisories.append(
            Advisory(
                code="UNDER_OCCUPIED_SINGLE_WAVE",
                severity="HIGH",
                message=(
                    f"单波仅唤醒 {blocks}/{num_cores} 个 {core_kind.upper()}（活跃核比例 {blocks / num_cores:.1%}），"
                    "会损失 MTE2 HBM 通道并发度（如 N=288->256 从 18 核跌至 16 核反慢）。"
                ),
                remedy="对小 Batch/窄列采用二维网格切分、1D 展平跨头/跨层任务，或启用 Split-K 铺满物理核。",
            )
        )

    # 1b. Uneven wave rounds + cross-core sync deadlock check (E180: 32 tasks on 24 AIC -> 8 cores 2 rounds vs 16 cores 1 round)
    if cross_core_sync and waves >= 2 and rem != 0:
        advisories.append(
            Advisory(
                code="UNEVEN_WAVE_CROSS_CORE_SYNC_DEADLOCK",
                severity="CRITICAL",
                message=(
                    f"开启跨核同步 (cross_core_sync) 下 blocks={blocks} 不能被 {num_cores} 核整除："
                    f"{rem} 个核跑 {waves} 轮、{num_cores - rem} 个核仅跑 {waves - 1} 轮，极易在轮次边界触发永久同步挂死（如 32 任务分 24 AIC 超时）。"
                ),
                remedy="跨核同步核必须令持久 blockDim <= physical_cores 由核内对齐循环，或补齐空轮哑同步分支保证全核参与相同同步次数。",
            )
        )

    # 2. FRACTAL_NZ MatMul non-16-aligned M scalar stall / T%16==8 regression
    if nz_matmul and 16 < m < 256 and (m % 16 != 0):
        m_pad = ((m + 15) // 16) * 16
        advisories.append(
            Advisory(
                code="NZ_MATMUL_M_SCALAR_STALL",
                severity="CRITICAL",
                message=(
                    f"FRACTAL_NZ 矩阵乘 M={m} 非 16 整数倍（余 {m % 16}），在 16<M<256 区间易触发标量残尾停顿或分形填充负收益"
                    "（实测 M=40 Scalar 占 86.9%，M=56/152 GDN out_proj 转 NZ 反比 ND 慢 3.3%~3.7%）。"
                ),
                remedy=(
                    f"方案 A：前置归一化核零拷贝写出补零对齐的 [M_pad={m_pad}, K]；"
                    f"方案 B：按 M % 16 == 0 静态形状门控选路，非整 16 档位零成本回退 ND 权重路径。"
                ),
            )
        )

    # 3. UB budget, compiler top-stack reserve & hardware double-buffering check
    if active_ub_kib > ub_max:
        advisories.append(
            Advisory(
                code="UB_OVERFLOW",
                severity="CRITICAL",
                message=f"单步活跃 UB {active_ub_kib:.1f} KiB 超过 {hw.upper()} 硬上限 {ub_max:.0f} KiB，将编译失败或触发寄存器/GM 溢出暴退。",
                remedy="缩窄单步通道数、用 tl.static_range 分块（如 BLOCK_W<=2048），或用原地 Axpy 合并缓冲省去独立初态副本。",
            )
        )
    elif active_ub_kib > ub_safe_explicit:
        advisories.append(
            Advisory(
                code="UB_COMPILER_STACK_RESERVE_RISK",
                severity="CRITICAL",
                message=(
                    f"显式活跃 UB {active_ub_kib:.1f} KiB 逼近物理上限 {ub_max:.0f} KiB（超出安全水位 {ub_safe_explicit:.0f} KiB）："
                    "编译器需在 UB 顶部预留 8~16 KiB 寄存器溢出栈与同步槽（实测显式 180.75 KiB < 192 KiB 仍触发运行期爆栈越界）。"
                ),
                remedy=f"将大元数据表改为分段滑动窗口流式搬运（如 4160 块拆 2048 块滑窗），确保显式 TBuf 总额 <= {ub_safe_explicit:.0f} KiB。",
            )
        )
    elif active_ub_kib > ub_half:
        advisories.append(
            Advisory(
                code="UB_BLOCKS_MULTIBUFFER",
                severity="HIGH",
                message=(
                    f"单步活跃 UB {active_ub_kib:.1f} KiB > 半 UB 红线 {ub_half:.0f} KiB："
                    "编译器无法分配物理 ping-pong 双缓冲，MTE2 与 PIPE_V/MTE3 将退化为串行（强塞尾部整行量化曾暴退 +86%）。"
                ),
                remedy=f"若该核受访存/计算串行限制，将单步驻留压至 <= {ub_half:.0f} KiB 并剥离常驻零张量以激活硬件 multibuffer。",
            )
        )

    # 4. L2 capacity self-eviction check
    if working_set_mib > l2_max:
        advisories.append(
            Advisory(
                code="L2_SELF_EVICTION_RISK",
                severity="HIGH",
                message=(
                    f"跨核/多层排队活跃工作集 {working_set_mib:.1f} MiB > 片上 L2 容量 {l2_max:.0f} MiB："
                    "正序 FIFO 或大双流缓冲（如 CHUNK=2048 3 槽延迟退休）会触发 100% L2 自驱逐跌落 HBM。"
                ),
                remedy=(
                    "收紧双流分块（如 CHUNK=1024 2 槽紧退休使驻留 < 50 MiB）、外层按宏窗口原地复用 L2 Arena，"
                    "采用交错 ORD0 或逆序 LIFO 优先消费热尾条带，并用 >=1.28 GiB 冷环 + 8 层排队基准验收。"
                ),
            )
        )

    # 5. Ultra-narrow K forced Cubeization check
    if core_kind == "aic" and 0 < k <= 4:
        advisories.append(
            Advisory(
                code="NARROW_K_FORCED_CUBE",
                severity="CRITICAL",
                message=(
                    f"内积维 K={k} <= 4 极窄（补零至 Cube 分形 16 后有效 MAC 利用率不足 25%，实测秩-1 外积强上 Cube 反慢 +30%~8.75x）。"
                ),
                remedy=f"此类低算术强度操作严禁强搬 AIC Cube 跨核往返，优先改用纯 {spec['aiv']}-AIV 1D 展平均衡向量流水。",
            )
        )

    if not advisories:
        advisories.append(
            Advisory(
                code="GEOMETRY_CLEAN",
                severity="INFO",
                message="当前分核波次、对齐度、UB 双缓冲预算与 L2 工作集均处于健康区间。",
                remedy="继续执行 L1 NaN 投毒图回放与 >=1.28 GiB 冷 L2 配对计时。",
            )
        )

    return {
        "hardware": hw,
        "core_kind": core_kind,
        "physical_cores": num_cores,
        "blocks": blocks,
        "waves": waves,
        "last_wave_active_cores": num_cores if (blocks > 0 and rem == 0) else rem,
        "wave_efficiency": round(overall_wave_efficiency, 4),
        "ub_budget": {
            "active_kib": active_ub_kib,
            "half_kib": ub_half,
            "safe_explicit_kib": ub_safe_explicit,
            "max_kib": ub_max,
        },
        "l2_budget": {"working_set_mib": working_set_mib, "max_mib": l2_max},
        "advisories": [asdict(a) for a in advisories],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight Ascend operator tiling & fusion cliffs.")
    parser.add_argument("--hw", choices=sorted(PROFILES), default="a3", help="Target Ascend SoC profile")
    parser.add_argument("--core", choices=["aic", "aiv"], default="aic", help="Primary execution unit")
    parser.add_argument("--m", type=int, default=0, help="Logical M rows")
    parser.add_argument("--n", type=int, default=0, help="Logical N cols")
    parser.add_argument("--k", type=int, default=0, help="Inner K dim (0 if N/A)")
    parser.add_argument("--tile-m", type=int, default=0, help="Tile M (0 if 1D/explicit blocks)")
    parser.add_argument("--tile-n", type=int, default=0, help="Tile N")
    parser.add_argument("--blocks", type=int, default=None, help="Explicit launched block count")
    parser.add_argument("--ub-kib", type=float, default=0.0, help="Estimated per-step active UB in KiB")
    parser.add_argument("--ws-mib", type=float, default=0.0, help="Active multi-stage working set in MiB")
    parser.add_argument("--nz-matmul", action="store_true", help="Check FRACTAL_NZ MatMul M%%16 scalar cliff")
    parser.add_argument("--cross-core-sync", action="store_true", help="Check uneven multi-wave cross-core sync deadlock")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    report = analyze_plan(
        hw=args.hw,
        core_kind=args.core,
        m=args.m,
        n=args.n,
        k=args.k,
        tile_m=args.tile_m,
        tile_n=args.tile_n,
        active_ub_kib=args.ub_kib,
        working_set_mib=args.ws_mib,
        nz_matmul=args.nz_matmul,
        explicit_blocks=args.blocks,
        cross_core_sync=args.cross_core_sync,
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"[{report['hardware'].upper()} {report['core_kind'].upper()}={report['physical_cores']}] "
            f"blocks={report['blocks']}, waves={report['waves']}, "
            f"wave_eff={report['wave_efficiency']:.1%}"
        )
        for adv in report["advisories"]:
            print(f"  - [{adv['severity']}] {adv['code']}: {adv['message']}")
            print(f"    建议: {adv['remedy']}")

    has_crit = any(a["severity"] == "CRITICAL" for a in report["advisories"])
    return 1 if has_crit else 0


if __name__ == "__main__":
    sys.exit(main())

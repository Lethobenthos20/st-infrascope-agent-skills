#!/usr/bin/env python3
"""Portable offline accounting for normalized Ascend events (Python stdlib only)."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import statistics
import tempfile

CATEGORIES = {'compute', 'layout', 'comm', 'transfer', 'mixed', 'scheduler', 'unknown'}
PIPELINES = {
    'aic_mac_ratio': ('aicore_time(us)', 'Cube'),
    'aiv_vec_ratio': ('aiv_time(us)', 'Vector'),
    'aic_mte1_ratio': ('aicore_time(us)', '其他搬运'),
    'aic_mte2_ratio': ('aicore_time(us)', 'MTE2'),
    'aic_mte3_ratio': ('aicore_time(us)', '其他搬运'),
    'aiv_mte2_ratio': ('aiv_time(us)', 'MTE2'),
    'aiv_mte3_ratio': ('aiv_time(us)', '其他搬运'),
    'aic_scalar_ratio': ('aicore_time(us)', 'Scalar'),
    'aiv_scalar_ratio': ('aiv_time(us)', 'Scalar'),
    'aic_fixpipe_ratio': ('aicore_time(us)', 'Fixpipe'),
}


def number(value):
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def to_ns(value, unit='ns'):
    """Never accept a float epoch or silently round sub-nanosecond data."""
    if isinstance(value, (float, bool)) or unit not in {'ns', 'us', 'ms', 's'}:
        raise ValueError('timestamp must be an integer/decimal string with a known unit')
    parsed = number(value)
    if parsed is None:
        raise ValueError('invalid timestamp')
    scaled = parsed * {'ns': 1, 'us': 1000, 'ms': 1000000, 's': 1000000000}[unit]
    if scaled != scaled.to_integral_value():
        raise ValueError('sub-nanosecond timestamp: supply an explicit upstream conversion policy')
    return int(scaled)


def union_ns(intervals):
    total, right = 0, None
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError('negative interval')
        if right is None or start >= right:
            total += end - start
        elif end > right:
            total += end - right
        right = max(right, end) if right is not None else end
    return total


def metric(rows, key, side):
    """Weight only valid, active, uncropped samples by their same-side time."""
    weight = weighted = Decimal(0)
    valid_count = valid_duration = 0
    reasons = Counter()
    for row in rows:
        pmu = row.get('pmu', {})
        ratio, time = number(pmu.get(key)), number(pmu.get(side))
        if row.get('partial'):
            reasons['clipped_task'] += 1
        elif ratio is None or not Decimal(0) <= ratio <= Decimal(1):
            reasons['missing_or_invalid_ratio'] += 1
        elif time is None or time <= 0:
            reasons['missing_or_inactive_side'] += 1
        else:
            weight += time
            weighted += ratio * time
            valid_count += 1
            valid_duration += row['duration_ns']
    total_duration = sum(row['duration_ns'] for row in rows)
    return {
        'value': float(weighted / weight) if weight else None,
        'valid_count': valid_count, 'total_count': len(rows),
        'coverage_pct': 100 * valid_count / len(rows) if rows else 0,
        'duration_coverage_pct': 100 * valid_duration / total_duration if total_duration else 0,
        'weight_us': str(weight), 'excluded': dict(reasons),
    }


def bound_candidate(row):
    category = row['category']
    if category in {'comm', 'transfer'}:
        return '通信/传输路径'
    if category == 'mixed':
        return '融合未拆分'
    if row.get('partial'):
        return '窗口裁剪，PMU 不适用'
    sides = [number(row.get('pmu', {}).get(k)) for k in ('aicore_time(us)', 'aiv_time(us)')]
    sides = [v for v in sides if v is not None and v > 0]
    if sides and row['duration_ns'] >= 20000 and Decimal(row['duration_ns']) / (max(sides) * 1000) >= 5:
        return 'task/侧时间差异待核验'
    values = {}
    for key, (side, kind) in PIPELINES.items():
        ratio = metric([row], key, side)['value']
        if ratio is not None:
            values[kind] = max(values.get(kind, 0), ratio)
    ranked = sorted(values.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return 'PMU 不足'
    if ranked[0][1] < .6:
        return '活跃比例证据弱'
    if len(ranked) > 1 and ranked[1][1] >= .6 and ranked[0][1] - ranked[1][1] < .15:
        return '混合资源候选'
    return ranked[0][0] + '相关候选'


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def effective(row):
    return row.get('semantic', True) and row['category'] != 'scheduler'


def merged_intervals(rows):
    result = []
    for a, b in sorted((r['start_ns'], r['start_ns'] + r['duration_ns']) for r in rows):
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def analyze_chunk_series(chunks, warmup_span_factor=2.1, warmup_compute_factor=1.45):
    """Model-agnostic chunk/microbatch series analyzer (for chunked prefill or multi-step runs).

    Each item in ``chunks`` is a dict with integer ``tokens`` (>0), ``span_ns`` (>=0),
    ``compute_ns`` (>=0), optional ``history_dep_ns`` (e.g. attention/indexer), and
    optional ``history_indep_ns`` (e.g. projections/FFN/SSM).
    """
    if not chunks:
        raise ValueError('chunks must be non-empty')
    normalized = []
    token_counts = Counter()
    for idx, item in enumerate(chunks):
        tokens = int(item['tokens'])
        span_ns = to_ns(item['span_ns'])
        compute_ns = to_ns(item['compute_ns'])
        if tokens <= 0 or span_ns < 0 or compute_ns < 0:
            raise ValueError(f'invalid chunk metrics at index {idx}')
        hist_dep = to_ns(item.get('history_dep_ns', '0'))
        hist_indep = to_ns(item.get('history_indep_ns', str(max(0, compute_ns - hist_dep))))
        token_counts[tokens] += 1
        normalized.append({
            'index': idx,
            'chunk': idx + 1,
            'tokens': tokens,
            'span_ns': span_ns,
            'compute_ns': compute_ns,
            'history_dep_ns': hist_dep,
            'history_indep_ns': hist_indep,
        })

    modal_tokens = sorted(token_counts.items(), key=lambda kv: (-kv[1], -kv[0]))[0][0]
    full_chunks = [c for c in normalized if c['tokens'] == modal_tokens]
    med_span = statistics.median(c['span_ns'] for c in full_chunks)
    med_comp = statistics.median(c['compute_ns'] for c in full_chunks)

    for c in normalized:
        c['is_tail'] = (c['tokens'] != modal_tokens and c['index'] == len(normalized) - 1)
        if c['is_tail']:
            c['is_warmup'] = c['span_ns'] > max(500_000_000, med_span * 2.2)
        else:
            c['is_warmup'] = (c['span_ns'] > med_span * warmup_span_factor or
                              c['compute_ns'] > med_comp * warmup_compute_factor)

    steady_full = [c for c in normalized if not c['is_tail'] and not c['is_warmup'] and c['tokens'] == modal_tokens]
    candidates = steady_full if steady_full else full_chunks
    steady_med_comp = statistics.median(c['compute_ns'] for c in candidates)
    representative = min(candidates, key=lambda c: (abs(c['compute_ns'] - steady_med_comp), abs(c['index'] - len(normalized) // 2)))

    first_steady = candidates[0]
    mid_steady = candidates[len(candidates) // 2]
    last_steady = candidates[-1]
    scaling_delta_ns = last_steady['history_dep_ns'] - first_steady['history_dep_ns']

    return {
        'total_chunks': len(normalized),
        'total_tokens': sum(c['tokens'] for c in normalized),
        'modal_tokens': modal_tokens,
        'warmup_indices': [c['index'] for c in normalized if c['is_warmup']],
        'tail_index': normalized[-1]['index'] if normalized[-1]['is_tail'] else None,
        'steady_indices': [c['index'] for c in steady_full],
        'representative_index': representative['index'],
        'representative_chunk': representative['chunk'],
        'context_scaling': {
            'first_chunk': first_steady['chunk'],
            'mid_chunk': mid_steady['chunk'],
            'last_chunk': last_steady['chunk'],
            'first_history_dep_ns': first_steady['history_dep_ns'],
            'mid_history_dep_ns': mid_steady['history_dep_ns'],
            'last_history_dep_ns': last_steady['history_dep_ns'],
            'history_dep_growth_ns': scaling_delta_ns,
            'first_history_indep_ns': first_steady['history_indep_ns'],
            'last_history_indep_ns': last_steady['history_indep_ns'],
        },
        'chunks': normalized,
    }


def simulate_pipeline_schedule(stage_durations_ns, stage_scale_factors=None):
    """Model-agnostic S-stage, M-microbatch pipeline recurrence calculator.

    ``stage_durations_ns`` is a 2D sequence ``[S][M]`` of clean intra-stage durations
    (compute + intra-stage collective comm, excluding inter-stage p2p send/recv wait).
    Optional ``stage_scale_factors`` of length ``S`` (e.g. ``[1 - saved_ratio_s]``)
    recomputes end-to-end span under per-stage independent optimizations.
    """
    if not stage_durations_ns or not stage_durations_ns[0]:
        raise ValueError('stage_durations_ns must be non-empty 2D matrix [num_stages][num_chunks]')
    num_stages = len(stage_durations_ns)
    num_chunks = len(stage_durations_ns[0])
    if any(len(row) != num_chunks for row in stage_durations_ns):
        raise ValueError('all pipeline stages must have identical microbatch count')
    scales = [Decimal(1)] * num_stages if stage_scale_factors is None else [Decimal(str(x)) for x in stage_scale_factors]
    if len(scales) != num_stages or any(s < 0 for s in scales):
        raise ValueError('stage_scale_factors must provide one non-negative factor per stage')

    finish = [[0] * num_chunks for _ in range(num_stages)]
    tracks = [[] for _ in range(num_stages)]
    stage_totals = [0] * num_stages

    for i in range(num_chunks):
        for s in range(num_stages):
            raw_d = to_ns(stage_durations_ns[s][i])
            if raw_d < 0:
                raise ValueError('stage duration cannot be negative')
            dur = int((Decimal(raw_d) * scales[s]).to_integral_value())
            prev_chunk_done = finish[s][i - 1] if i > 0 else 0
            upstream_done = finish[s - 1][i] if s > 0 else 0
            start = max(prev_chunk_done, upstream_done)
            end = start + dur
            finish[s][i] = end
            stage_totals[s] += dur
            tracks[s].append({
                'chunk': i + 1,
                'start_ns': start,
                'end_ns': end,
                'duration_ns': dur,
                'upstream_wait_ns': max(0, upstream_done - prev_chunk_done),
                'downstream_backpressure_ns': 0,
            })

    for s in range(num_stages - 1):
        for i in range(num_chunks):
            tracks[s][i]['downstream_backpressure_ns'] = max(0, tracks[s + 1][i]['start_ns'] - tracks[s][i]['end_ns'])

    min_total = min(stage_totals)
    max_total = max(stage_totals)
    bottleneck_stage = stage_totals.index(max_total)
    imbalance_pct = [float(100 * (t - min_total) / min_total) if min_total > 0 else 0.0 for t in stage_totals]

    return {
        'num_stages': num_stages,
        'num_chunks': num_chunks,
        'total_span_ns': finish[-1][-1],
        'stage_work_sum_ns': stage_totals,
        'bottleneck_stage': bottleneck_stage,
        'stage_imbalance_pct': imbalance_pct,
        'tracks': tracks,
    }


def analyze_cross_rank_skew(events, expected_ranks, window_ns, unit='ns'):
    """Clock-aligned cross-rank collective sync skew & upstream straggler wait analyzer.

    Groups collective calls across ranks by ``(step, sync_id, role, name)`` using exact
    integer nanosecond timestamps. Never subtracts ``start_span_ns`` from ``duration_ns``:
    when ``last_enter_rank == shortest_duration_rank`` and ``start_span_ns > end_span_ns``,
    flags ``upstream_straggler_wait`` so callers trace upstream compute/MAC on ``last_enter_rank``.
    """
    ranks = {str(r).strip() for r in expected_ranks if str(r).strip()}
    if len(ranks) < 2:
        raise ValueError('expected_ranks must contain at least 2 distinct rank labels')
    limit_ns = to_ns(window_ns, unit)
    if limit_ns <= 0:
        raise ValueError('window_ns must be positive')

    groups = defaultdict(list)
    for idx, ev in enumerate(events):
        rank = str(ev.get('rank', '')).strip()
        step = str(ev.get('step', '')).strip()
        sync_id = str(ev.get('sync_id', '')).strip()
        role = str(ev.get('role') or ev.get('type') or '').strip()
        name = str(ev.get('name') or ev.get('Name') or role).strip()
        if not rank or not step or not sync_id or not role:
            raise ValueError(f'missing rank/step/sync_id/role at event index {idx}')
        start = to_ns(ev['start_ns'] if 'start_ns' in ev else ev['Start Time(us)'], 'ns' if 'start_ns' in ev else 'us')
        dur = to_ns(ev['duration_ns'] if 'duration_ns' in ev else ev['Duration(us)'], 'ns' if 'duration_ns' in ev else 'us')
        if dur <= 0:
            raise ValueError(f'duration must be positive at event index {idx}')
        x_val = int(ev.get('x', 1))
        if x_val <= 0:
            raise ValueError(f'x must be positive integer at event index {idx}')
        groups[(x_val, step, sync_id, role, name)].append((rank, start, dur))

    if not groups:
        raise ValueError('events cannot be empty')

    records = []
    status_counts = Counter()
    matched_spans = defaultdict(list)
    for (x_val, step, sync_id, role, name), items in sorted(groups.items()):
        starts = [s for _, s, _ in items]
        ends = [s + d for _, s, d in items]
        start_span = max(starts) - min(starts)
        end_span = max(ends) - min(ends)
        seen_ranks = [r for r, _, _ in items]
        if len(items) != len(ranks) or set(seen_ranks) != ranks:
            status = 'missing_or_duplicate'
        elif start_span > limit_ns:
            status = 'outside_window'
        else:
            status = 'matched'
        status_counts[status] += 1

        first_enter = min(items, key=lambda z: (z[1], z[0]))[0]
        last_enter = max(items, key=lambda z: (z[1], z[0]))[0]
        shortest = min(items, key=lambda z: (z[2], z[0]))[0]
        longest = max(items, key=lambda z: (z[2], z[0]))[0]

        if status == 'matched' and last_enter == shortest and start_span > end_span:
            wait_hint = 'upstream_straggler_wait'
        elif status == 'matched':
            wait_hint = 'balanced_or_in_collective'
        else:
            wait_hint = 'unmatched_check_step_or_clock'

        if status == 'matched':
            matched_spans[(x_val, role)].append(start_span)

        records.append({
            'x': x_val,
            'step': step,
            'sync_id': sync_id,
            'role': role,
            'kernel': name,
            'status': status,
            'start_span_ns': start_span,
            'end_span_ns': end_span,
            'first_enter_rank': first_enter,
            'last_enter_rank': last_enter,
            'shortest_duration_rank': shortest,
            'longest_duration_rank': longest,
            'wait_skew_hint': wait_hint,
        })

    role_summaries = []
    for (x_val, role), spans in sorted(matched_spans.items()):
        role_summaries.append({
            'x': x_val,
            'role': role,
            'matched_groups': len(spans),
            'p50_start_span_ns': percentile(spans, 0.5),
            'p90_start_span_ns': percentile(spans, 0.9),
            'max_start_span_ns': max(spans),
        })

    return {
        'expected_ranks': sorted(ranks),
        'window_ns': limit_ns,
        'status_counts': dict(status_counts),
        'records': records,
        'role_summaries': role_summaries,
        'note': 'Do not subtract start_span_ns from Duration; trace upstream compute/MAC dependencies on last_enter_rank when wait_skew_hint == upstream_straggler_wait.',
    }


def account_fused_moe_comm(
    local_tokens,
    hidden_size,
    up_gate_cols,
    down_inner_dim,
    local_experts,
    top_k,
    *,
    ep_degree=1,
    active_experts=None,
    routed_rows=None,
    weight_elem_bytes=Decimal('0.5'),
    gmm_act_elem_bytes=1,
    io_act_elem_bytes=2,
    scale_group=32,
    router_slot_bytes=8,
    metadata_bytes=0,
    dedup_mode=None,
    return_mode=None,
    weights_prefetch=None,
    dispatch_slot_bytes=None,
    prefetch_header_bytes=64,
    combine_slot_bytes=None,
    duration_us=None,
    hbm_gbps=None,
    cube_tflops=None,
    comm_gbps=None,
):
    """Model-agnostic triple-layer accounting for fused Dispatch+GMM1+Act+GMM2+Combine MoE kernels."""
    h = int(local_tokens)
    H = int(hidden_size)
    N1 = int(up_gate_cols)
    K2 = int(down_inner_dim)
    E_local = int(local_experts)
    K_top = int(top_k)
    sg = int(scale_group)
    if min(h, H, N1, K2, E_local, K_top, sg) <= 0:
        raise ValueError('all fused MoE dimensions must be positive integers')

    M_eff = int(routed_rows) if routed_rows is not None else h * K_top
    E_act = int(active_experts) if active_experts is not None else E_local
    if M_eff <= 0 or E_act <= 0 or E_act > E_local:
        raise ValueError('invalid routed_rows or active_experts')

    per_expert_elems = H * N1 + K2 * H
    w_bytes = int(Decimal(E_act * per_expert_elems) * Decimal(str(weight_elem_bytes)))
    w_scale_bytes = (E_act * per_expert_elems + sg - 1) // sg
    act_io_bytes = 2 * h * H * int(io_act_elem_bytes)
    router_bytes = h * K_top * int(router_slot_bytes)
    meta_bytes = int(metadata_bytes)

    logical_bytes = act_io_bytes + router_bytes + w_bytes + w_scale_bytes + meta_bytes
    cube_flops = 2 * M_eff * per_expert_elems

    gmm1_in_row = H * int(gmm_act_elem_bytes) + (H + sg - 1) // sg
    gmm1_out_row = N1 * int(io_act_elem_bytes)
    gmm2_in_row = K2 * int(gmm_act_elem_bytes) + (K2 + sg - 1) // sg
    gmm2_out_row = H * int(io_act_elem_bytes)
    gm_scenario_bytes = logical_bytes + 2 * M_eff * (gmm1_in_row + gmm1_out_row + gmm2_in_row + gmm2_out_row)

    dispatch_bytes = combine_bytes = remote_tx_bytes = None
    if dedup_mode is not None:
        if type(dedup_mode) is not int or dedup_mode not in (0, 1, 2, 3):
            raise ValueError('dedup_mode must be int in 0..3')
        if return_mode not in ('MTE_BF16', 'MTE_FP16') or type(weights_prefetch) is not bool:
            raise ValueError('explicit return_mode (MTE_BF16/MTE_FP16) and bool weights_prefetch required')
        ep = int(ep_degree)
        if ep < 2:
            raise ValueError('ep_degree >= 2 required for cross-rank dedup accounting')
        non_dedup_rows = (M_eff * (ep - 1)) // ep
        dedup_rows = (ep - 1) * h
        d_base = int(dispatch_slot_bytes) if dispatch_slot_bytes is not None else (gmm1_in_row + 16)
        c_slot = int(combine_slot_bytes) if combine_slot_bytes is not None else (H * 2)
        d_rows = dedup_rows if (dedup_mode & 2) else non_dedup_rows
        c_rows = dedup_rows if (dedup_mode & 1) else non_dedup_rows
        d_extra = int(prefetch_header_bytes) if ((dedup_mode & 1) or weights_prefetch) else 0
        dispatch_bytes = d_rows * (d_base + d_extra)
        combine_bytes = c_rows * c_slot
        remote_tx_bytes = dispatch_bytes + combine_bytes

    out = {
        'logical_bytes': logical_bytes,
        'effective_cube_flops': cube_flops,
        'gm_scenario_bytes': gm_scenario_bytes,
        'dispatch_bytes': dispatch_bytes,
        'combine_bytes': combine_bytes,
        'remote_tx_bytes': remote_tx_bytes,
        'logical_mbu_pct': None,
        'gm_scenario_pct': None,
        'cube_mfu_pct': None,
        'effective_remote_tx_gbps': None,
        'comm_utilization_pct': None,
    }
    if duration_us is not None:
        dur = float(duration_us)
        if dur <= 0:
            raise ValueError('duration_us must be positive')
        if hbm_gbps is not None and float(hbm_gbps) > 0:
            bw = float(hbm_gbps)
            out['logical_mbu_pct'] = 100.0 * logical_bytes / (dur * 1000.0 * bw)
            out['gm_scenario_pct'] = 100.0 * gm_scenario_bytes / (dur * 1000.0 * bw)
        if cube_tflops is not None and float(cube_tflops) > 0:
            out['cube_mfu_pct'] = 100.0 * cube_flops / (dur * 1e6 * float(cube_tflops))
        if remote_tx_bytes is not None:
            out['effective_remote_tx_gbps'] = remote_tx_bytes / (dur * 1000.0)
            if comm_gbps is not None and float(comm_gbps) > 0:
                out['comm_utilization_pct'] = 100.0 * out['effective_remote_tx_gbps'] / float(comm_gbps)
    return out


def summarize_rows(rows, view_sum, cycle_sum):
    durations = [r['duration_ns'] for r in rows]
    total = sum(durations)
    candidates = Counter()
    counts = Counter()
    for row in rows:
        candidates[row['bound_candidate']] += row['duration_ns']
        counts[row['bound_candidate']] += 1
    candidate, candidate_ns = candidates.most_common(1)[0]
    return dict(n=len(rows), count=len(rows), sum_ns=total, rows=[r['id'] for r in rows],
                mean_ns=statistics.mean(durations), p50_ns=percentile(durations,.5),
                p95_ns=percentile(durations,.95), max_ns=max(durations),
                longest_row=max(rows, key=lambda r:r['duration_ns'])['id'],
                union_ns=union_ns(merged_intervals(rows)),
                share_pct=100*total/view_sum if view_sum else 0,
                cycle_share_pct=100*total/cycle_sum if cycle_sum else 0,
                candidate=candidate if candidate_ns/total >= .7 else '类型内异质，按 shape 深挖',
                candidate_statistics=[dict(candidate=k, count=counts[k], sum_ns=v, share_pct=100*v/total)
                                      for k,v in candidates.most_common()],
                metrics={key:metric(rows,key,side) for key,(side,_) in PIPELINES.items()})


def build_view(view_id, label, kind, rows, cycle_sum, window_duration, threshold, **selection):
    """Independent query views; never add parent, child and cycle view totals together."""
    total = sum(r['duration_ns'] for r in rows)
    type_groups, shape_groups = defaultdict(list), defaultdict(list)
    for row in rows:
        type_groups[(row['type'],row['category'])].append(row)
        # Preserve arbitrary shape fields, nested values and absent-vs-null identity.
        signature = {'type':row['type'], 'category':row['category'],
                     'name':{'present':'name' in row,'value':row.get('name')},
                     'shape':{'present':'shape' in row,'value':row.get('shape')},
                     'model_id':{'present':'model_id' in row.get('source',{}),
                                 'value':row.get('source',{}).get('model_id')}}
        shape_groups[json.dumps(signature,sort_keys=True,ensure_ascii=False,separators=(',',':'))].append(row)
    hotspots = [dict(type=t,category=c,**summarize_rows(rs,total,cycle_sum))
                for (t,c),rs in sorted(type_groups.items())]
    hotspots.sort(key=lambda h:h['sum_ns'],reverse=True)
    shapes = []
    required = ('input','output','input_dtype','output_dtype','input_format','output_format','core','block','mix_block')
    for index,(signature,rs) in enumerate(sorted(shape_groups.items())):
        row=rs[0]; shape=row.get('shape') or {}
        missing = [f'shape.{key}' for key in required if key not in shape or shape[key] in (None,'') or
                   isinstance(shape[key],str) and shape[key].strip().lower() in {'n/a','na','unknown','null'}]
        if not row.get('name'): missing.append('name')
        if row.get('source',{}).get('model_id') in (None,''): missing.append('source.model_id')
        item=dict(id=f'shape-{index}',signature=json.loads(signature),name=row.get('name'),
                  type=row['type'],category=row['category'],shape=shape,
                  model_id=row.get('source',{}).get('model_id'),missing_fields=missing,
                  **summarize_rows(rs,total,cycle_sum))
        eligible=len(rs)>=20 and not missing
        tails=[r for r in rs if eligible and r['duration_ns']>item['p95_ns'] and r['duration_ns']>1.5*item['p50_ns']]
        item['eligible_shape_tail']=dict(eligible=eligible, reason='missing signature fields' if missing else ('insufficient samples' if len(rs)<20 else 'complete signature and sufficient samples'),minimum_n=20,p95_comparison='>',p50_multiplier=1.5,
                                        rows=[r['id'] for r in tails],count=len(tails),sum_ns=sum(r['duration_ns'] for r in tails))
        shapes.append(item)
    def concentration(items):
        value=sum(h['sum_ns'] for h in items)
        return dict(hotspot_count=len(items),sum_ns=value,denominator_ns=total,share_pct=100*value/total if total else 0)
    pareto=[]; accumulated=0
    for h in hotspots:
        if accumulated*5>=total*4: break
        pareto.append(h);accumulated+=h['sum_ns']
    comm=merged_intervals([r for r in rows if r['category']=='comm'])
    noncomm=merged_intervals([r for r in rows if r['category']!='comm'])
    cu,nu=union_ns(comm),union_ns(noncomm)
    covered=union_ns(comm+noncomm);overlap=cu+nu-covered
    short=[r for r in rows if r['duration_ns']<threshold]
    confirmed=[r for r in rows if r.get('cache',{}).get('access') in {'R','W','RW'}]
    uncertain=[r for r in rows if r.get('cache',{}).get('access')=='?']
    diagnostics=dict(
        concentration=dict(grouping='type+category',top5=concentration(hotspots[:5]),top10=concentration(hotspots[:10]),pareto80=concentration(pareto)),
        short_kernels=dict(threshold_ns=threshold,comparison='<',count=len(short),rows=[r['id'] for r in short],
                           sum_ns=sum(r['duration_ns'] for r in short),denominator_ns=total,count_denominator=len(rows)),
        communication=dict(comm_union_ns=cu,noncomm_union_ns=nu,overlap_ns=overlap,comm_exposed_ns=cu-overlap,
                           noncomm_exposed_ns=nu-overlap,window_uncovered_ns=window_duration-covered,
                           window_denominator_ns=window_duration,comm_overlap_denominator_ns=cu,
                           noncomm_definition='all effective categories except comm; mixed is not decomposed'),
        cache=dict(confirmed_sum_ns=sum(r['duration_ns'] for r in confirmed),uncertain_sum_ns=sum(r['duration_ns'] for r in uncertain),
                   confirmed_rows=[r['id'] for r in confirmed],uncertain_rows=[r['id'] for r in uncertain],denominator_ns=total,independent_tag=True),
        eligible_shape_tail=dict(eligible_group_count=sum(g['eligible_shape_tail']['eligible'] for g in shapes),
                                 rows=[i for g in shapes for i in g['eligible_shape_tail']['rows']],
                                 count=sum(g['eligible_shape_tail']['count'] for g in shapes),
                                 sum_ns=sum(g['eligible_shape_tail']['sum_ns'] for g in shapes)))
    return dict(id=view_id,label=label,kind=kind,rows=[r['id'] for r in rows],denominator_ns=cycle_sum,
                view_sum_ns=total,hotspots=hotspots,shape_groups=shapes,diagnostics=diagnostics,**selection)


def analyze(capture):
    if not capture.get('id'):
        raise ValueError('capture id is required')
    short_threshold = to_ns(capture.get('analysis_options',{}).get('short_kernel_threshold_ns','10000'))
    if short_threshold < 0:
        raise ValueError('short kernel threshold must be nonnegative')
    start, end = map(to_ns, capture['window_ns'])
    if end <= start or end - start > 2**53 - 1:
        raise ValueError('window must be positive and safe for relative browser coordinates')
    raw, visible = {}, {}
    for original in capture['events']:
        row = dict(original)
        key = str(row['id'])
        if key in raw:
            raise ValueError('duplicate event id: ' + key)
        if row.get('category') not in CATEGORIES or not row.get('type'):
            raise ValueError('event type and explicit category are required')
        if not isinstance(row.get('semantic', True), bool):
            raise ValueError('semantic must be boolean')
        cache = row.get('cache', {})
        if cache and cache.get('access') not in {'R', 'W', 'RW', '?'}:
            raise ValueError('invalid cache access')
        if cache.get('access') in {'R', 'W', 'RW'} and not all(cache.get(k) for k in ('object', 'evidence')):
            raise ValueError('cache R/W requires object and evidence')
        a, duration = to_ns(row['start_ns']), to_ns(row['duration_ns'])
        if duration < 0:
            raise ValueError('negative duration')
        b = a + duration
        raw[key] = (row, a, b)
        if a >= end or b <= start or duration == 0:
            continue
        row.update(start_ns=max(a, start) - start, duration_ns=min(b, end) - max(a, start),
                   raw_start_ns=str(a), raw_duration_ns=str(duration), partial=a < start or b > end)
        row['bound_candidate'] = bound_candidate(row)
        visible[key] = row

    def members(block):
        ids = [str(i) for i in block['rows']]
        if not ids or len(ids) != len(set(ids)) or any(i not in raw for i in ids):
            raise ValueError('nonempty unique row references must exist: ' + str(block.get('id')))
        return ids

    owners, layer_ids, layer_rows, full_layers, partial_layers = {}, set(), {}, [], []
    for layer in capture.get('layers', []):
        layer_id = str(layer['id'])
        if layer_id in layer_ids or not layer.get('type'):
            raise ValueError('unique layer id and type required')
        layer_ids.add(layer_id)
        ids = members(layer)
        layer_rows[layer_id] = set(ids)
        for key in ids:
            if key in owners or not effective(raw[key][0]):
                raise ValueError('duplicate ownership or nonsemantic layer member: ' + key)
            owners[key] = layer_id
            if key in visible:
                scope = layer.get('scope', 'main')
                if visible[key].get('scope', scope) != scope:
                    raise ValueError('event/layer scope conflict: ' + key)
                visible[key]['layer_id'] = layer['id']
                visible[key]['scope'] = scope
        if not any(key in visible for key in ids):
            continue
        a = min(raw[key][1] for key in ids)
        b = max(raw[key][2] for key in ids)
        detail = dict(layer, start_ns=max(a, start) - start, duration_ns=min(b, end) - max(a, start), scope=layer.get('scope', 'main'))
        if a < start or b > end or not layer.get('complete', True):
            partial_layers.append(detail)
        else:
            full_layers.append(detail)

    stages, stage_owners, stage_ids = [], {}, set()
    for stage in capture.get('stages', []):
        if str(stage['id']) in stage_ids or not stage.get('name') or not stage.get('evidence'):
            raise ValueError('stage requires unique id, name and evidence')
        stage_ids.add(str(stage['id']))
        ids = members(stage)
        if 'layer_id' in stage and not set(ids) <= layer_rows.get(str(stage['layer_id']), set()):
            raise ValueError('stage rows must belong to its declared layer')
        for key in ids:
            if key in stage_owners or not effective(raw[key][0]):
                raise ValueError('duplicate stage ownership or nonsemantic stage member')
            stage_owners[key] = stage['id']
            if key in visible:
                visible[key]['stage'] = stage['name']
        rows = [visible[key] for key in ids if key in visible]
        if rows:
            a = min(row['start_ns'] for row in rows)
            b = max(row['start_ns'] + row['duration_ns'] for row in rows)
            intervals = merged_intervals(rows)
            covered = union_ns(intervals)
            stages.append(dict(stage, start_ns=a, duration_ns=b-a, active_intervals_ns=intervals,
                               union_ns=covered,span_ns=b-a,gap_ns=b-a-covered,
                               kernel_sum_ns=sum(row['duration_ns'] for row in rows)))

    events = sorted(visible.values(), key=lambda row: (row['start_ns'], str(row['id'])))
    for row in events:
        row.setdefault('scope', 'unassigned')
    active = [row for row in events if effective(row)]
    kernel_sum = sum(row['duration_ns'] for row in active)
    interval = lambda row: (row['start_ns'], row['start_ns'] + row['duration_ns'])
    layer_groups = defaultdict(list)
    for layer in full_layers:
        layer_groups[(layer['scope'], layer['type'], False)].append(layer)
        if layer.get('parent_type') and layer['parent_type'] != layer['type']:
            layer_groups[(layer['scope'], layer['parent_type'], True)].append(layer)
    layer_types = []
    for (scope, kind, parent), layers in sorted(layer_groups.items()):
        total = sum(layer['duration_ns'] for layer in layers)
        median = statistics.median(layer['duration_ns'] for layer in layers)
        representative = min(layers,key=lambda layer:(abs(layer['duration_ns']-median),str(layer['id'])))
        keys = {str(i) for layer in layers for i in layer['rows']}
        rows = [visible[key] for key in keys if key in visible]
        layer_types.append(dict(scope=scope, type=kind, is_parent=parent, count=len(layers),
                                representative_layer_id=representative['id'],median_span_ns=median,
                                child_types=sorted({layer['type'] for layer in layers}),
                                parent_types=sorted({layer['parent_type'] for layer in layers if layer.get('parent_type')}),
                                total_span_ns=total, mean_span_ns=total/len(layers), cycle_pct=100*total/(end-start),
                                kernel_sum_ns=sum(row['duration_ns'] for row in rows),
                                kernel_union_ns=union_ns([interval(row) for row in rows])))
    groups = defaultdict(list)
    scope_sums = Counter()
    for row in active:
        groups[(row['scope'], row['type'], row['category'])].append(row)
        scope_sums[row['scope']] += row['duration_ns']
    hotspots = []
    for (scope, kind, category), rows in groups.items():
        durations = [row['duration_ns'] for row in rows]
        candidates = Counter()
        for row in rows:
            candidates[row['bound_candidate']] += row['duration_ns']
        candidate, candidate_ns = candidates.most_common(1)[0]
        total = sum(durations)
        hotspots.append(dict(scope=scope, type=kind, category=category, count=len(rows), sum_ns=total,
                             share_pct=100*total/scope_sums[scope], scope_kernel_sum_ns=scope_sums[scope],
                             cycle_kernel_share_pct=100*total/kernel_sum if kernel_sum else 0,
                             mean_ns=statistics.mean(durations), p50_ns=percentile(durations,.5),
                             p95_ns=percentile(durations,.95), max_ns=max(durations),
                             union_ns=union_ns([interval(row) for row in rows]), rows=[row['id'] for row in rows],
                             candidate=candidate if candidate_ns/total >= .7 else '类型内异质，按 shape 深挖',
                             metrics={key: metric(rows,key,side) for key,(side,_) in PIPELINES.items()}))
    hotspots.sort(key=lambda item: item['sum_ns'], reverse=True)
    categories = {kind: sum(row['duration_ns'] for row in active if row['category'] == kind) for kind in sorted(CATEGORIES) if kind != 'scheduler'}
    views = [build_view('cycle','完整窗口','cycle',active,kernel_sum,end-start,short_threshold)]
    for scope in sorted(scope_sums):
        rows=[r for r in active if r['scope']==scope]
        views.append(build_view(json.dumps(['scope',scope],ensure_ascii=False),scope,'scope',rows,kernel_sum,end-start,short_threshold,scope=scope))
    selections=defaultdict(set)
    for layer in full_layers+partial_layers:
        selections[(layer['scope'],layer['type'],'layer_type')].update(str(i) for i in layer['rows'])
        if layer.get('parent_type') and layer['parent_type']!=layer['type']:
            selections[(layer['scope'],layer['parent_type'],'parent_type')].update(str(i) for i in layer['rows'])
    for (scope,kind,view_kind),keys in sorted(selections.items()):
        rows=[r for r in active if str(r['id']) in keys]
        views.append(build_view(json.dumps([view_kind,scope,kind],ensure_ascii=False),f'{scope} / {kind}',view_kind,
                                rows,kernel_sum,end-start,short_threshold,scope=scope,layer_type=kind,is_parent=view_kind=='parent_type'))
    return dict(schema_version='1.0', id=capture['id'], metadata=capture.get('metadata', {}),report=capture.get('report',{}),
                window_ns=[str(start),str(end)], window_duration_ns=end-start,
                events=events, layers=full_layers, partial_layers=partial_layers,
                partial_layer_count=len(partial_layers), stages=stages, layer_types=layer_types,
                kernel_sum_ns=kernel_sum, kernel_union_ns=union_ns([interval(row) for row in active]),
                context_sum_ns=sum(row['duration_ns'] for row in events if not effective(row)),
                categories_ns=categories, scope_kernel_sum_ns=dict(scope_sums), hotspots=hotspots,
                hotspot_views=views,
                notes=['层类型累计=各完整层跨度之和；父行与子行勿重复相加。',
                       '热点按 scope 分开；scope 占比以对应 scope 有效 kernel Σduration 为分母，全窗口核时占比另列。排除 scheduler 与 semantic:false。',
                       'PMU 为同侧时间加权；缺失/不活跃/裁剪任务排除，0 是有效值；管线比例不相加。',
                       'Bound 为启发式候选：0.6 活跃阈值，0.15 混合差值，70% 核时同候选；task≥20 μs 且 task/最大有效侧时间≥5× 时优先核验时长差异。非确认瓶颈。'])


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix='profile-output-', suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
    try:
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='normalized JSON, see references/data-contract.md')
    parser.add_argument('--output', type=Path, required=True, help='accounted JSON output')
    parser.add_argument('--overwrite', action='store_true', help='replace existing outputs after making your own backup')
    args = parser.parse_args()
    outputs = [args.output.resolve()]
    if args.output.resolve() == args.input.resolve():
        parser.error("The output cannot overwrite its input")
    if not args.overwrite and any(p.exists() for p in outputs):
        parser.error('output exists; back it up before --overwrite')
    result = analyze(json.loads(args.input.read_text(encoding='utf-8-sig')))
    payload = json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)
    write_text(args.output,payload+'\n')
    print(json.dumps({'id':result['id'],'visible_events':len(result['events']),
                      'complete_layers':len(result['layers']),'partial_layers':result['partial_layer_count'],
                      'kernel_sum_ns':result['kernel_sum_ns'],'output':str(args.output)},ensure_ascii=False))


if __name__ == '__main__':
    main()

"""Explicit tensor ledger arithmetic. This is not a model parser or HBM estimator."""
import argparse
import json
from math import prod
from pathlib import Path


def integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{label} must be an integer >= {minimum}')
    return value


def dimensions(shape, label='shape'):
    if not isinstance(shape, list):
        raise ValueError(f'{label} must be a list (empty list means scalar)')
    return [integer(n, label) for n in shape]


def delta_readout_shape(state, query):
    """S=[B,Hv,Dk,Dv], Q=[B,T,Hq,Dk]; uniform Q-head expansion only."""
    dimensions(state, 'state')
    dimensions(query, 'query')
    if len(state) != 4 or len(query) != 4:
        raise ValueError('state and query must have four axes')
    b, hv, dk, dv = state
    qb, t, hq, qdk = query
    if b != qb or dk != qdk or hv % hq:
        raise ValueError('batch/key width mismatch or non-integral head grouping')
    return [b, t, hv, dv]


def compression_steps(past, current, ratio):
    """Non-overlapping blocks starting at token 1; no partial-block pooling."""
    integer(past, 'past', 0)
    integer(current, 'current')
    integer(ratio, 'ratio')
    return [{'position': p, 'completed_blocks': p // ratio, 'tail_tokens': p % ratio,
             'new_block': [p - ratio + 1, p] if p % ratio == 0 else None}
            for p in range(past + 1, past + current + 1)]


def tensor_storage(shape, bits, count=1, overhead_bytes=0):
    """Each of count identical tensors is packed independently, then overhead added."""
    elements = prod(dimensions(shape))
    integer(bits, 'bits')
    if bits > 64:
        raise ValueError('bits must be <= 64')
    integer(count, 'count')
    integer(overhead_bytes, 'overhead_bytes', 0)
    payload = (elements * bits + 7) // 8
    return {'elements': elements * count, 'payload_bytes': payload * count,
            'storage_bytes': (payload + overhead_bytes) * count}


def audit(data):
    if data.get('schema_version') != 1 or not isinstance(data.get('entries'), list):
        raise ValueError('expected schema_version=1 and an entries list')
    seen, groups, rows = {}, {}, []
    for entry in data['entries']:
        for field in ('name', 'storage_id', 'scope'):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f'entry requires nonempty {field}')
        if entry.get('kind') not in ('weight', 'cache', 'buffer'):
            raise ValueError('kind must be weight, cache, or buffer')
        if entry.get('placement') not in ('cpu', 'npu', 'unknown'):
            raise ValueError('placement must be cpu, npu, or unknown')
        if 'shape' not in entry or 'bits' not in entry:
            raise ValueError('shape and bits required; use null for unknown')
        count = integer(entry.get('count', 1), 'count')
        overhead = integer(entry.get('overhead_bytes', 0), 'overhead_bytes', 0)
        shape, bits = entry['shape'], entry['bits']
        if shape is not None:
            dimensions(shape)
        if bits is not None:
            tensor_storage([], bits)
        signature = (entry['scope'], entry['placement'], entry['kind'], shape, bits, count, overhead)
        identity = entry['storage_id']
        if identity in seen:
            if seen[identity] != signature:
                raise ValueError(f'conflicting definitions for storage_id={identity}')
            rows.append({'name': entry['name'], 'storage_id': identity, 'alias': True})
            continue
        seen[identity] = signature
        elements = prod(shape) * count if shape is not None else None
        storage = tensor_storage(shape, bits, count, overhead) if shape is not None and bits is not None else None
        row = {'name': entry['name'], 'storage_id': identity, 'kind': entry['kind'],
               'scope': entry['scope'], 'placement': entry['placement'], 'elements': elements,
               'storage_bytes': storage['storage_bytes'] if storage else None}
        rows.append(row)
        key = (entry['scope'], entry['placement'])
        group = groups.setdefault(key, {'scope': key[0], 'placement': key[1],
            'known_storage_bytes': 0, 'storage_complete': True,
            'known_weight_parameters': 0, 'weight_parameters_complete': True, 'unknown_storage': []})
        if storage is None:
            group['storage_complete'] = False
            group['unknown_storage'].append(identity)
        else:
            group['known_storage_bytes'] += storage['storage_bytes']
        if entry['kind'] == 'weight':
            if elements is None:
                group['weight_parameters_complete'] = False
            else:
                group['known_weight_parameters'] += elements
    for group in groups.values():
        group['known_storage_GB'] = group['known_storage_bytes'] / 10**9
        group['known_storage_GiB'] = group['known_storage_bytes'] / 2**30
    return {'schema_version': 1, 'entries': rows, 'groups': list(groups.values()),
            'delta_cases': [{'name': c['name'], 'output_shape': delta_readout_shape(c['state'], c['query'])}
                            for c in data.get('delta_cases', [])],
            'compression_cases': [{'name': c['name'], 'steps': compression_steps(c['past'], c['current'], c['ratio'])}
                                  for c in data.get('compression_cases', [])],
            'limits': ['Explicit ledger only; no inferred TP/EP, allocation, peak HBM or throughput.',
                       'Groups cover supplied entries only; completeness does not prove model coverage.',
                       'Compression assumes non-overlapping complete blocks; physical raw capacity is not inferred.',
                       'Delta check validates dimensions, not recurrence, causality or numerical equivalence.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    try:
        source, target = args.input.resolve(), args.output.resolve()
        if source == target or (target.exists() and source.samefile(target)):
            raise ValueError('output cannot overwrite input')
        if target.exists() and not args.overwrite:
            raise ValueError('output exists; back it up before using --overwrite')
        result = audit(json.loads(source.read_text(encoding='utf-8-sig')))
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('w' if args.overwrite else 'x', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        print(f'Wrote {len(result["entries"])} ledger rows: {target}')
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f'Error: {error}\n')


if __name__ == '__main__':
    main()

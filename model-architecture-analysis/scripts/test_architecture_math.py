"""Synthetic invariants; no model downloads or device required."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from architecture_math import audit, delta_readout_shape, compression_steps, tensor_storage


class ArchitectureMathTests(unittest.TestCase):
    def test_non_square_state_and_grouped_query(self):
        self.assertEqual(delta_readout_shape([2, 6, 96, 128], [2, 3, 2, 96]), [2, 3, 6, 128])
        with self.assertRaises(ValueError):
            delta_readout_shape([2, 6, 96, 128], [2, 3, 2, 128])
        with self.assertRaises(ValueError):
            delta_readout_shape([2, 6, 96, 128], [2, 3, 4, 96])

    def test_completed_block_visibility(self):
        steps = compression_steps(6, 4, 4)
        self.assertEqual([(s['position'], s['completed_blocks'], s['tail_tokens']) for s in steps],
                         [(7, 1, 3), (8, 2, 0), (9, 2, 1), (10, 2, 2)])
        self.assertIsNone(steps[0]['new_block'])
        self.assertEqual(steps[1]['new_block'], [5, 8])

    def test_payload_rounding_and_per_tensor_overhead(self):
        self.assertEqual(tensor_storage([3], 4, count=2, overhead_bytes=8),
                         {'elements': 6, 'payload_bytes': 4, 'storage_bytes': 20})
        self.assertEqual(tensor_storage([2, 10, 2, 64], 16, count=2)['storage_bytes'], 10240)

    def test_unknown_is_not_zero_and_cpu_is_separate(self):
        result = audit({'schema_version': 1, 'entries': [
            {'name': 'PLE', 'storage_id': 'ple', 'kind': 'weight', 'scope': 'unique',
             'placement': 'cpu', 'shape': [1000, 32], 'bits': 16},
            {'name': 'raw ring', 'storage_id': 'ring', 'kind': 'cache', 'scope': 'per_rank',
             'placement': 'npu', 'shape': None, 'bits': 16},
            {'name': 'expert', 'storage_id': 'exp', 'kind': 'weight', 'scope': 'unique',
             'placement': 'npu', 'shape': [128, 64], 'bits': None}]})
        groups = {(g['scope'], g['placement']): g for g in result['groups']}
        self.assertEqual(groups[('unique', 'cpu')]['known_storage_bytes'], 64000)
        self.assertFalse(groups[('per_rank', 'npu')]['storage_complete'])
        self.assertEqual(groups[('unique', 'npu')]['known_weight_parameters'], 8192)
        self.assertIsNone(result['entries'][1]['storage_bytes'])

    def test_aliases_are_deduplicated_but_conflicts_rejected(self):
        entry = {'name': 'embedding', 'storage_id': 'tied', 'kind': 'weight',
                 'scope': 'unique', 'placement': 'npu', 'shape': [100, 64], 'bits': 16}
        alias = dict(entry, name='lm_head')
        result = audit({'schema_version': 1, 'entries': [entry, alias]})
        self.assertEqual(result['groups'][0]['known_weight_parameters'], 6400)
        self.assertEqual(result['groups'][0]['known_storage_bytes'], 12800)
        with self.assertRaises(ValueError):
            audit({'schema_version': 1, 'entries': [entry, dict(alias, shape=[100, 32])]})

    def test_explicit_rank_copies_not_topk_or_ep_division(self):
        result = tensor_storage([128, 64], 16, count=3 * (12 // 3 + 1))
        self.assertEqual(result['elements'], 122880)
        self.assertEqual(result['storage_bytes'], 245760)

    def test_invalid_numeric_inputs(self):
        for shape in ([2, 0], [True, 3], [2, 1.5]):
            with self.assertRaises(ValueError):
                tensor_storage(shape, 16)
        for args in ((-1, 4, 4), (6, 0, 4), (6, 4, 0)):
            with self.assertRaises(ValueError):
                compression_steps(*args)

    def test_cli_protects_inputs_and_existing_output(self):
        script = Path(__file__).with_name('architecture_math.py')
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'input.json'
            target = Path(tmp) / 'output.json'
            original = json.dumps({'schema_version': 1, 'entries': []})
            source.write_text(original, encoding='utf-8')
            def run(output, *extra):
                return subprocess.run([sys.executable, str(script), '--input', str(source),
                                       '--output', str(output), *extra], capture_output=True)
            self.assertEqual(run(target).returncode, 0)
            first = target.read_bytes()
            self.assertNotEqual(run(target).returncode, 0)
            self.assertEqual(target.read_bytes(), first)
            self.assertNotEqual(run(source, '--overwrite').returncode, 0)
            self.assertEqual(source.read_text(encoding='utf-8'), original)


if __name__ == '__main__':
    unittest.main()

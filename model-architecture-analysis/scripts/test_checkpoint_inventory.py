import struct
import tempfile
import unittest
import json
from pathlib import Path
from checkpoint_inventory import inspect_headers, read_header


class InventoryTests(unittest.TestCase):
    def test_physical_packed_values_are_not_logical_parameters(self):
        raw = {"weight_packed": {"dtype": "U8", "shape": [2, 4], "data_offsets": [0, 8]}}
        out = inspect_headers({"shard.safetensors": raw})
        self.assertEqual(out["physical_elements"], 8)
        self.assertEqual(out["payload_bytes"], 8)
        self.assertIsNone(out["logical_parameters"])

    def test_shape_bytes_and_overlap_errors(self):
        raw = {"a": {"dtype": "BF16", "shape": [3, 4], "data_offsets": [0, 12]},
               "b": {"dtype": "U8", "shape": [4], "data_offsets": [8, 12]}}
        out = inspect_headers({"s": raw})
        self.assertEqual(out["status"], "fail")
        self.assertTrue(any("byte mismatch" in e for e in out["errors"]))
        self.assertTrue(any("overlap" in e for e in out["errors"]))

    def test_index_requires_exact_names_and_shards(self):
        raw = {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
        out = inspect_headers({"x": raw}, {"weight_map": {"a": "y", "b": "x"}})
        self.assertEqual(out["status"], "fail")

    def test_read_header_does_not_load_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "sample.safetensors"
            raw = {"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}
            encoded = json.dumps(raw).encode()
            p.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\x00" * 4)
            self.assertEqual(read_header(p), raw)

    def test_scalar_and_empty_tensor(self):
        raw = {"scalar": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
               "empty": {"dtype": "F16", "shape": [0, 3], "data_offsets": [4, 4]}}
        self.assertEqual(inspect_headers({"s": raw})["payload_bytes"], 4)

    def test_index_metadata_total_must_match(self):
        raw = {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
        index = {"weight_map":{"a":"s"},"metadata":{"total_size":999}}
        self.assertEqual(inspect_headers({"s":raw},index)["status"],"fail")

    def test_payload_gap_fails(self):
        raw = {"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}
        self.assertEqual(inspect_headers({"s":raw})["status"],"fail")

    def test_file_payload_tail_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/"tail.safetensors"
            raw = {"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}
            encoded = json.dumps(raw).encode()
            p.write_bytes(struct.pack("<Q", len(encoded))+encoded+b"\x00"*8)
            with self.assertRaisesRegex(ValueError,"tail"): read_header(p)


if __name__ == "__main__": unittest.main()

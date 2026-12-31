"""Behavioral regression tests for semantic architecture evidence, not prose length."""
import copy
import unittest
from validate_report import validate


def port(tensor, shape=None, dtype="BF16"):
    return {"tensor": tensor, "shape": shape or ["B", "T", 8], "dtype": dtype, "layout": "BTH"}


def sample():
    return {
        "schema_version": 2,
        "sources": [{"id": "S1", "kind": "code", "location": "source.py:1-12", "revision": "fixture-v1"}],
        "variants": [{"id": "dense", "layer_indices": [0, 1], "graph": "layer", "evidence": ["S1"]}],
        "graphs": [{"id": "layer", "scope": "decoder", "nodes": [
            {"id": "X", "kind": "input", "op": "input", "inputs": {}, "outputs": {"x": port("x")}, "evidence": ["S1"]},
            {"id": "F", "kind": "operator", "op": "function", "formula": "f(x)", "inputs": {"x": port("x")}, "outputs": {"y": port("f")}, "evidence": ["S1"]},
            {"id": "A", "kind": "operator", "op": "residual add", "formula": "x+f(x)", "inputs": {"skip": port("x"), "branch": port("f")}, "outputs": {"y": port("y")}, "evidence": ["S1"]},
            {"id": "Y", "kind": "output", "op": "return", "inputs": {"y": port("y")}, "outputs": {}, "evidence": ["S1"]},
        ], "edges": [
            {"from": "X:x", "to": "F:x"}, {"from": "X:x", "to": "A:skip", "role": "residual"},
            {"from": "F:y", "to": "A:branch"}, {"from": "A:y", "to": "Y:y"},
        ]}],
        "tensor_checks": [{"name": "qkv", "expected_shape": [24, 8], "observed_shape": [24, 8], "evidence": ["S1"]}],
    }


class ContractTests(unittest.TestCase):
    def test_connected_graph_passes(self):
        self.assertEqual(validate(sample())["status"], "pass")

    def test_previous_geometry_only_format_fails(self):
        result = validate([{"name": "old", "nodes": [{"id": "R1", "box": [1, 2, 3, 4], "lines": ["shape"]}]}])
        self.assertEqual(result["status"], "fail")

    def test_missing_residual_is_reported(self):
        data = sample(); del data["graphs"][0]["edges"][1]
        self.assertIn("unconnected input A:skip", "\n".join(validate(data)["errors"]))

    def test_edge_shape_mismatch_fails(self):
        data = sample(); data["graphs"][0]["nodes"][2]["inputs"]["branch"]["shape"][-1] = 4
        self.assertEqual(validate(data)["status"], "fail")

    def test_unknown_dimension_is_partial_not_pass(self):
        data = sample()
        for node in data["graphs"][0]["nodes"]:
            for group in ["inputs", "outputs"]:
                for value in node[group].values(): value["shape"] = None
        self.assertEqual(validate(data)["status"], "partial")

    def test_packed_qkv_discrepancy_fails(self):
        data = sample(); data["tensor_checks"][0].update(expected_shape=[1536, 1024], observed_shape=[4608, 1024])
        self.assertEqual(validate(data)["status"], "fail")

    def test_unknown_source_fails(self):
        data = sample(); data["graphs"][0]["nodes"][1]["evidence"] = ["missing"]
        self.assertEqual(validate(data)["status"], "fail")

    def test_unexpanded_composite_fails(self):
        data = sample(); data["graphs"][0]["nodes"][1]["kind"] = "composite"
        self.assertEqual(validate(data)["status"], "fail")

    def test_dtype_conversion_requires_explicit_node(self):
        data = sample(); data["graphs"][0]["nodes"][1]["inputs"]["x"]["dtype"] = "FP32"
        self.assertEqual(validate(data)["status"], "fail")

    def test_duplicate_layer_assignment_fails(self):
        data = sample(); data["variants"].append(copy.deepcopy(data["variants"][0]))
        self.assertEqual(validate(data)["status"], "fail")

    def test_zero_time_cycle_fails(self):
        data = sample()
        nodes = data["graphs"][0]["nodes"]
        nodes[0]["kind"] = "operator"; nodes[0]["formula"] = "loop"; nodes[0]["inputs"] = {"z": port("y")}
        data["graphs"][0]["edges"].append({"from": "A:y", "to": "X:z"})
        self.assertEqual(validate(data)["status"], "fail")

    def test_incomplete_expected_layer_count_fails(self):
        data = sample(); data["expected_layer_count"] = 3
        self.assertEqual(validate(data)["status"], "fail")

    def test_empty_operator_is_not_a_graph(self):
        data = sample(); data["graphs"][0]["nodes"] = [{"id":"F","kind":"operator","op":"fake","formula":"fake","inputs":{},"outputs":{},"evidence":["S1"]}]
        data["graphs"][0]["edges"] = []
        self.assertEqual(validate(data)["status"], "fail")

    def test_empty_type_is_error(self):
        data = sample()
        for node in data["graphs"][0]["nodes"]:
            for key in ["inputs", "outputs"]:
                for value in node[key].values(): value["dtype"] = ""; value["layout"] = ""
        self.assertEqual(validate(data)["status"], "fail")

    def test_composite_requires_interface_bindings(self):
        data = sample(); sub = copy.deepcopy(data["graphs"][0]); sub["id"] = "child"; data["graphs"].append(sub)
        data["graphs"][0]["nodes"][1].update(kind="composite", subgraph="child")
        self.assertEqual(validate(data)["status"], "fail")

    def test_composite_binding_checks_dimensions(self):
        data = sample(); sub = copy.deepcopy(data["graphs"][0]); sub["id"] = "child"
        for node in sub["nodes"]:
            for key in ["inputs", "outputs"]:
                for value in node[key].values(): value["shape"][-1] = 16
        data["graphs"].append(sub)
        data["graphs"][0]["nodes"][1].update(kind="composite", subgraph="child", bindings={"inputs":{"x":"X:x"},"outputs":{"y":"Y:y"}})
        self.assertEqual(validate(data)["status"], "fail")

    def test_valid_composite_bindings_pass(self):
        data = sample(); sub = copy.deepcopy(data["graphs"][0]); sub["id"] = "child"; data["graphs"].append(sub)
        data["graphs"][0]["nodes"][1].update(kind="composite", subgraph="child", bindings={"inputs":{"x":"X:x"},"outputs":{"y":"Y:y"}})
        self.assertEqual(validate(data)["status"], "pass")

    def test_unknown_weight_and_state_mode_fail(self):
        data = sample(); data["graphs"][0]["nodes"][1].update(weights=["missing"], state_access=[{"object":"K","mode":"banana","version":"prev"}])
        self.assertEqual(validate(data)["status"], "fail")

    def test_no_shape_assertions_is_explicit_partial(self):
        data = sample(); data["tensor_checks"] = []
        self.assertEqual(validate(data)["status"], "partial")

    def test_non_string_port_type_fails(self):
        data = sample()
        for node in data["graphs"][0]["nodes"]:
            for key in ["inputs", "outputs"]:
                for value in node[key].values(): value["dtype"] = 42; value["layout"] = 42
        self.assertEqual(validate(data)["status"], "fail")

    def test_malformed_weight_catalog_fails(self):
        data = sample(); data["weight_catalog"] = {"W":{"shape":"not-a-shape","dtype":"","evidence":["S1"]}}
        data["graphs"][0]["nodes"][1]["weights"] = ["W"]
        self.assertEqual(validate(data)["status"], "fail")

    def test_unknown_dtype_does_not_hide_invalid_shape(self):
        data = sample()
        for node in data["graphs"][0]["nodes"]:
            for group in ["inputs", "outputs"]:
                for value in node[group].values(): value.update(dtype=None,shape="not-a-shape")
        self.assertEqual(validate(data)["status"], "fail")


if __name__ == "__main__": unittest.main()

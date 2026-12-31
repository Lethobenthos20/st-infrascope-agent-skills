"""Validate semantic graph structure and explicit shape assertions (stdlib only).

This does not prove source truth, full operator coverage, memory accounting, or
visual quality. Those require the separate evidence and human review gates.
"""
import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path


def validate(data):
    errors, unknowns = [], []
    scope = ["typed ports", "edge compatibility", "input/output connectivity", "composite interfaces", "DAG", "variant coverage", "explicit shape assertions"]
    def result():
        return {"status": "fail" if errors else "partial" if unknowns else "pass", "scope": scope,
                "errors": errors, "unknowns": unknowns,
                "not_checked": ["source truth", "operator completeness against code", "formula semantics and symbolic algebra", "state object lifecycle", "physical memory", "visual rendering"]}
    if not isinstance(data, dict) or data.get("schema_version") != 2:
        errors.append("requires schema_version=2 semantic graph object; geometry-only ledgers are not evidence")
        return result()
    sources = data.get("sources", [])
    if not isinstance(sources, list):
        errors.append("sources must be a list"); return result()
    source_ids = set()
    for s in sources:
        if not isinstance(s, dict) or not all(s.get(k) for k in ["id", "kind", "location", "revision"]):
            errors.append("source requires id/kind/location/revision"); continue
        if s["id"] in source_ids: errors.append("duplicate source " + s["id"])
        source_ids.add(s["id"])
    def evidence(obj, label):
        refs = obj.get("evidence", [])
        if not isinstance(refs, list) or not refs:
            errors.append(label + " requires evidence IDs"); return
        for ref in refs:
            if ref not in source_ids: errors.append(label + " unknown source " + str(ref))
    weights = data.get("weight_catalog", {})
    if not isinstance(weights, dict): errors.append("weight_catalog must be an object"); weights = {}
    for name, weight in weights.items():
        if not isinstance(weight, dict): errors.append("invalid weight_catalog entry " + name); continue
        evidence(weight, "weight " + name)
        if weight.get("shape") is None or weight.get("dtype") in (None, "unknown"):
            unknowns.append("weight " + name + " unresolved type")
        shape = weight.get("shape")
        if shape is not None and (not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, (int, str)) or (isinstance(d, int) and d < 0) or (isinstance(d, str) and not d.strip()) for d in shape)):
            errors.append("weight " + name + " invalid shape")
        dtype = weight.get("dtype")
        if dtype is not None and (not isinstance(dtype, str) or not dtype.strip()): errors.append("weight " + name + " invalid dtype")
    graphs = data.get("graphs", [])
    if not isinstance(graphs, list) or not graphs:
        errors.append("graphs must be a nonempty list"); return result()
    if any(not isinstance(g, dict) or not g.get("id") for g in graphs):
        errors.append("every graph requires an id"); return result()
    gids = [g["id"] for g in graphs]
    if len(gids) != len(set(gids)): errors.append("duplicate graph id")
    expansion, graph_ports, graph_kinds, composites = defaultdict(list), {}, {}, []
    for g in graphs:
        gid = g["id"]
        nodes = g.get("nodes", [])
        if not isinstance(nodes, list) or not nodes:
            errors.append(gid + " has no nodes"); continue
        ports, ids, node_kinds = {}, [], {}
        for n in nodes:
            if not isinstance(n, dict) or not n.get("id"):
                errors.append(gid + " invalid node"); continue
            nid = n["id"]; ids.append(nid); kind = n.get("kind")
            node_kinds[nid] = kind
            label = gid + "/" + nid
            if kind not in {"input", "output", "operator", "state", "weight", "composite"}: errors.append(label + " invalid kind")
            if not n.get("op"): errors.append(label + " requires op")
            evidence(n, label)
            if kind == "operator" and not n.get("formula"): errors.append(label + " requires formula or precise operation semantics")
            if kind == "composite":
                sub = n.get("subgraph")
                if sub not in gids or sub == gid: errors.append(label + " requires a separate expanded subgraph")
                else: expansion[gid].append(sub); composites.append((gid, n))
            for ref in n.get("weights", []):
                if ref not in weights: errors.append(label + " unknown weight " + str(ref))
            for state in n.get("state_access", []):
                if not isinstance(state, dict) or state.get("mode") not in {"R", "W", "RW"} or not state.get("object") or not state.get("version"):
                    errors.append(label + " invalid state_access; object/mode(R|W|RW)/version required")
            for direction in ["inputs", "outputs"]:
                group = n.get(direction)
                if not isinstance(group, dict):
                    errors.append(label + " requires typed " + direction); continue
                for name, value in group.items():
                    pid = nid + ":" + name
                    if not isinstance(value, dict): errors.append(label + " invalid port " + name); continue
                    missing = {"tensor", "shape", "dtype", "layout"} - value.keys()
                    if missing: errors.append(label + " port " + name + " missing " + ",".join(sorted(missing)))
                    shape = value.get("shape")
                    if shape is None or value.get("dtype") in (None, "unknown") or value.get("layout") in (None, "unknown"):
                        unknowns.append(label + ":" + name + " unresolved type")
                    if shape is not None and (not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, (int, str)) or (isinstance(d, int) and d < 0) or (isinstance(d, str) and not d.strip()) for d in shape)):
                        errors.append(label + ":" + name + " invalid shape")
                    if not value.get("tensor"): errors.append(label + ":" + name + " requires tensor identity")
                    for key in ["dtype", "layout"]:
                        val = value.get(key)
                        if val is not None and (not isinstance(val, str) or not val.strip()): errors.append(label + ":" + name + " invalid " + key)
                    ports[(direction, pid)] = value
            if kind in {"input", "weight"} and n.get("inputs"): errors.append(label + " boundary input/weight cannot consume a tensor")
            if kind == "output" and n.get("outputs"): errors.append(label + " boundary output cannot produce a tensor")
            if kind in {"input", "weight"} and not n.get("outputs"): errors.append(label + " boundary source has no outputs")
            if kind == "output" and not n.get("inputs"): errors.append(label + " boundary output has no inputs")
            if kind in {"operator", "composite"} and (not n.get("inputs") or not n.get("outputs")):
                errors.append(label + " operator requires nonempty inputs and outputs")
        graph_ports[gid], graph_kinds[gid] = ports, node_kinds
        if not any(k in {"input", "weight"} for k in node_kinds.values()) or "output" not in node_kinds.values():
            errors.append(gid + " requires explicit boundary input/weight and output nodes")
        if len(ids) != len(set(ids)): errors.append(gid + " duplicate node ID")
        incoming, outgoing, adj, degree = Counter(), Counter(), defaultdict(list), dict.fromkeys(ids, 0)
        for e in g.get("edges", []):
            if not isinstance(e, dict): errors.append(gid + " invalid edge"); continue
            start, end = e.get("from"), e.get("to")
            if ("outputs", start) not in ports or ("inputs", end) not in ports:
                errors.append(gid + " unknown port on edge " + str(start) + " -> " + str(end)); continue
            a, b = ports[("outputs", start)], ports[("inputs", end)]
            for key in ["tensor", "shape", "dtype", "layout"]:
                if a.get(key) is not None and b.get(key) is not None and a[key] != b[key]:
                    errors.append(gid + " incompatible " + key + " on " + start + " -> " + end)
            incoming[end] += 1; outgoing[start] += 1
            u, v = start.split(":", 1)[0], end.split(":", 1)[0]
            adj[u].append(v); degree[v] += 1
        for (direction, pid), value in ports.items():
            if direction == "inputs" and incoming[pid] != 1:
                errors.append(gid + " " + ("unconnected input " if not incoming[pid] else "multiple producers for input ") + pid)
            if direction == "outputs" and not outgoing[pid] and not value.get("disposition"):
                errors.append(gid + " unused output " + pid + "; connect or declare disposition")
        queue = deque(n for n, d in degree.items() if d == 0); seen = 0
        while queue:
            u = queue.popleft(); seen += 1
            for v in adj[u]:
                degree[v] -= 1
                if degree[v] == 0: queue.append(v)
        if seen != len(degree): errors.append(gid + " same-call cycle; represent prior/next state as separate boundary nodes")
    for gid, node in composites:
        sub = node["subgraph"]; bindings = node.get("bindings", {})
        child_ports, kinds = graph_ports.get(sub, {}), graph_kinds.get(sub, {})
        for direction, child_direction, boundary_kind in [("inputs", "outputs", "input"), ("outputs", "inputs", "output")]:
            mapping = bindings.get(direction, {}) if isinstance(bindings, dict) else {}
            declared = node.get(direction, {})
            boundary_ports = {pid for (d, pid) in child_ports if d == child_direction and kinds.get(pid.split(":", 1)[0]) == boundary_kind}
            if not isinstance(mapping, dict) or set(mapping) != set(declared) or set(mapping.values()) != boundary_ports:
                errors.append(gid + "/" + node["id"] + " incomplete composite " + direction + " bindings"); continue
            if len(set(mapping.values())) != len(mapping): errors.append(gid + "/" + node["id"] + " duplicate composite bindings")
            for port_name, child_pid in mapping.items():
                child = child_ports.get((child_direction, child_pid))
                if child is None: errors.append("unknown composite boundary port " + child_pid); continue
                for key in ["shape", "dtype", "layout"]:
                    a, b = declared[port_name].get(key), child.get(key)
                    if a is not None and b is not None and a != b: errors.append(gid + "/" + node["id"] + " composite " + key + " mismatch at " + port_name)
    def visit(gid, stack):
        if gid in stack: errors.append("recursive composite expansion " + gid); return
        for sub in expansion[gid]: visit(sub, stack + [gid])
    for gid in gids: visit(gid, [])
    assigned = []
    variants = data.get("variants", [])
    if not variants: errors.append("variants inventory required (use an empty layer_indices list for non-repeated modules)")
    variant_ids = []
    for v in variants:
        variant_ids.append(v.get("id")); evidence(v, "variant " + str(v.get("id")))
        if v.get("graph") not in gids: errors.append("variant missing graph " + str(v.get("id")))
        indices = v.get("layer_indices")
        if not isinstance(indices, list) or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in indices):
            errors.append("variant requires zero-based layer_indices"); continue
        assigned.extend(indices)
    if len(variant_ids) != len(set(variant_ids)): errors.append("duplicate variant ID")
    if len(assigned) != len(set(assigned)): errors.append("duplicate layer assignment")
    if "expected_layer_count" in data and sorted(assigned) != list(range(data["expected_layer_count"])):
        errors.append("variant inventory does not cover expected_layer_count")
    if not data.get("tensor_checks"): unknowns.append("no explicit tensor shape assertions supplied")
    for check in data.get("tensor_checks", []):
        evidence(check, "tensor check " + str(check.get("name")))
        expected, observed = check.get("expected_shape"), check.get("observed_shape")
        if expected is None or observed is None: unknowns.append("unresolved tensor check " + str(check.get("name")))
        elif expected != observed: errors.append("tensor shape discrepancy " + str(check.get("name")) + ": " + str(expected) + " != " + str(observed))
    return result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True); parser.add_argument("--output")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output and Path(args.output).resolve() == Path(args.input).resolve(): parser.error("output cannot overwrite input")
    result = validate(json.loads(Path(args.input).read_text(encoding="utf-8-sig")))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        with Path(args.output).open("w" if args.overwrite else "x", encoding="utf-8") as f: f.write(rendered + "\n")
    print(rendered)
    return 1 if result["status"] == "fail" else 0


if __name__ == "__main__": raise SystemExit(main())

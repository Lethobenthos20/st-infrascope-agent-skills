"""Read local safetensors headers without loading tensor payloads. Stdlib only.

Counts physical storage elements; quantization packing, tied weights and loaded
slices require a separate logical parameter ledger and loader evidence.
"""
import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path

BITS = {"BOOL": 8, "U8": 8, "I8": 8, "F8_E4M3": 8, "F8_E5M2": 8,
        "F8_E8M0": 8, "F16": 16, "BF16": 16, "I16": 16, "U16": 16,
        "F32": 32, "I32": 32, "U32": 32, "F64": 64, "I64": 64, "U64": 64}


def read_header(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8-sig"))
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8: raise ValueError("missing 8-byte header length")
        length = struct.unpack("<Q", prefix)[0]
        if length > 512 * 1024 * 1024: raise ValueError("header exceeds 512 MiB safety limit")
        raw = f.read(length)
        if len(raw) != length: raise ValueError("truncated header")
        header = json.loads(raw)
        payload_size = path.stat().st_size - 8 - length
        for name, entry in header.items():
            if name != "__metadata__" and entry["data_offsets"][1] > payload_size:
                raise ValueError("payload truncated for " + name)
        used = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
        if used != payload_size: raise ValueError("uncovered file payload tail")
        return header


def inspect_headers(headers, index=None):
    errors, unknowns, tensors, seen = [], [], [], {}
    dtype_bytes = Counter()
    for shard, header in headers.items():
        intervals = []
        for name, entry in header.items():
            if name == "__metadata__": continue
            if name in seen: errors.append("duplicate tensor " + name)
            seen[name] = shard
            shape, dtype, offsets = entry.get("shape"), entry.get("dtype"), entry.get("data_offsets")
            if not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
                errors.append("invalid shape " + name); continue
            if not isinstance(offsets, list) or len(offsets) != 2 or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in offsets) or offsets[1] < offsets[0]:
                errors.append("invalid offsets " + name); continue
            count, size = math.prod(shape), offsets[1] - offsets[0]
            bits = BITS.get(dtype)
            if bits is None: unknowns.append("unsupported dtype byte rule " + str(dtype) + " for " + name)
            elif (count * bits + 7) // 8 != size: errors.append("byte mismatch " + name)
            if size: intervals.append((offsets[0], offsets[1], name))
            dtype_bytes[dtype] += size
            tensors.append({"name": name, "shard": shard, "shape": shape, "dtype": dtype,
                            "physical_elements": count, "payload_bytes": size})
        intervals.sort()
        end = 0
        for start, stop, name in intervals:
            if start < end: errors.append("overlap in " + shard + " at " + name)
            if start > end: errors.append("payload gap in " + shard + " at " + name)
            end = max(end, stop)
    if index is not None:
        mapping = index.get("weight_map")
        if not isinstance(mapping, dict): errors.append("index requires weight_map")
        else:
            for name in mapping.keys() - seen.keys(): errors.append("index tensor missing from headers " + name)
            for name in seen.keys() - mapping.keys(): errors.append("header tensor absent from index " + name)
            for name in mapping.keys() & seen.keys():
                if mapping[name] != seen[name]: errors.append("index shard mismatch " + name)
        total = index.get("metadata", {}).get("total_size")
        if total is not None and total != sum(t["payload_bytes"] for t in tensors):
            errors.append("index metadata.total_size differs from header payload sum")
    return {"status": "fail" if errors else "partial" if unknowns else "pass",
            "scope": "physical checkpoint payload only", "logical_parameters": None,
            "shards": len(headers), "tensor_count": len(tensors),
            "physical_elements": sum(t["physical_elements"] for t in tensors),
            "payload_bytes": sum(t["payload_bytes"] for t in tensors),
            "dtype_payload_bytes": dict(dtype_bytes), "tensors": tensors,
            "errors": errors, "unknowns": unknowns}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--header", type=Path, action="append", default=[])
    parser.add_argument("--index", type=Path); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    paths = sorted(args.checkpoint.glob("*.safetensors")) if args.checkpoint else []
    paths += args.header
    if not paths: parser.error("supply --checkpoint directory or --header JSON files")
    inputs = paths + ([args.index] if args.index else [])
    if args.output.resolve() in {p.resolve() for p in inputs}: parser.error("output cannot overwrite input")
    headers, provenance = {}, []
    for path in paths:
        name = path.name.removesuffix(".header.json") if path.name.endswith(".header.json") else path.name
        if name in headers: parser.error("duplicate shard label " + name)
        header = read_header(path); headers[name] = header
        digest = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        provenance.append({"path": str(path), "canonical_header_sha256": digest})
    result = inspect_headers(headers, json.loads(args.index.read_text(encoding="utf-8-sig")) if args.index else None)
    result["sources"] = provenance
    with args.output.open("w" if args.overwrite else "x", encoding="utf-8") as f: json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in {"tensors", "sources"}}, ensure_ascii=False, indent=2))
    return 1 if result["status"] == "fail" else 0


if __name__ == "__main__": raise SystemExit(main())

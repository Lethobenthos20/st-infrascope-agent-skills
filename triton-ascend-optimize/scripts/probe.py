"""Report the current Python environment. No installation or kernel launch."""
import argparse
import importlib
import importlib.metadata as metadata
import inspect
import json
import os
import platform
import sys


def inspect_module(name, symbols=()):
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return {"import_error": f"{type(exc).__name__}: {exc}"}
    info = {"path": getattr(module, "__file__", None),
            "version": str(getattr(module, "__version__", "unknown"))}
    for symbol in symbols:
        try:
            obj = module
            for part in symbol.split("."):
                obj = getattr(obj, part)
            info[symbol] = str(inspect.signature(obj)) if callable(obj) else "present"
        except AttributeError:
            info[symbol] = "absent"
        except (ValueError, TypeError):
            info[symbol] = "signature unavailable"
        except Exception as exc:
            info[symbol] = f"{type(exc).__name__}: {exc}"
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", action="store_true", help="also query current torch.npu device")
    args = parser.parse_args()
    report = {"python": sys.version, "executable": sys.executable,
              "machine": platform.machine(), "distributions": {},
              "cann_home": os.environ.get("ASCEND_HOME_PATH"),
              "scope": "Imports and signatures only. Compilation and device execution untested."}
    for package in ("torch", "torch-npu", "triton", "triton-ascend"):
        try:
            report["distributions"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            report["distributions"][package] = None
    for module in ("torch", "torch_npu", "triton", "triton.language", "triton.backends.ascend"):
        report[module] = inspect_module(module)
    report["tla"] = inspect_module("triton.language.extra.tla", (
        "jit", "scope.vector", "scope.simd", "scope.cube", "alloc", "view",
        "load_gm_to_ub", "store_ub_to_gm", "simd.vlds", "simd.vsts", "simd.vadd", "simd.vmul",
        "load_gm_to_l1", "cube.mmad", "copy_l0c_to_ub", "copy_ub_to_l1",
        "sync.block_set_flag", "sync.block_wait_flag"))
    if args.device:
        try:
            import torch
            device = torch.npu.current_device()
            report["device"] = {"ordinal": device, "model": torch.npu.get_device_name(device)}
        except Exception as exc:
            report["device_error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

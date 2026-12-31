"""Recompile the documented compiler input and verify the HTML bytes and every manifest field."""
import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    out = args.report.resolve().parent
    cli = Path(__file__).with_name("report.mjs")
    return subprocess.run(["node", str(cli), "check", "--input", str(args.input or out / "compiler-input.json"),
                           "--out", str(out), "--report", str(args.report), "--manifest", str(args.manifest or out / "capture.json")]).returncode


if __name__ == "__main__":
    raise SystemExit(main())

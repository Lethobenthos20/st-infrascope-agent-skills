"""Screen a single latency boundary using paired steady-state windows, never deploy."""
import argparse
import json
import math
from statistics import median
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def screen(data):
    require(isinstance(data, dict), "expected one JSON object")
    for field in ("run", "baseline", "candidate", "scope", "evidence"):
        require(isinstance(data.get(field), str) and data[field].strip(), f"missing {field}")
    require(data["baseline"] != data["candidate"], "use distinct build or config IDs")
    require(data["scope"] in ("kernel", "chain", "step"), "expected kernel/chain/step")
    minimum, limit = data["min_gain_pct"], data["max_regression_pct"]
    require(all(number(x) and x >= 0 for x in (minimum, limit)), "bad thresholds")
    required = data["required"]
    require(isinstance(required, list) and required and
            all(isinstance(x, str) and x.strip() for x in required) and
            len(set(required)) == len(required), "invalid or duplicate required buckets")
    cases = data["cases"]
    require(isinstance(cases, list) and all(isinstance(c, dict) for c in cases), "bad cases")
    require(len(cases) == len(required) and {c["id"] for c in cases} == set(required),
            "cases must cover each required bucket exactly once")
    result = {key: data[key] for key in ("run", "baseline", "candidate", "scope", "evidence",
                                         "min_gain_pct", "max_regression_pct")}
    rows = result["cases"] = []
    weighted_a, weighted_b = [], []
    for c in cases:
        row = {key: c.get(key) for key in ("id", "calls", "hits", "expected_hits",
                                          "correct", "comparable")}
        rows.append(row)
        require(c.get("correct") is True or c.get("correct") is False or
                c.get("correct") is None, "correct must be boolean or null")
        if c.get("correct") is False:
            row["status"] = "reject_accuracy"
            continue
        if c.get("correct") is not True or c.get("comparable") is not True:
            row["status"] = "incomplete"
            continue
        hits, expected = c.get("hits"), c.get("expected_hits")
        if type(hits) is not int or hits <= 0 or type(expected) is not int or hits != expected:
            row["status"] = "unverified_path"
            continue
        w, noise, pairs = c["calls"], c["noise_pct"], c["pairs_us"]
        require(number(w) and w > 0 and number(noise) and noise >= 0, "bad calls/noise")
        require(isinstance(pairs, list) and all(
            isinstance(pair, list) and len(pair) == 2 and
            all(number(x) and x > 0 for x in pair) for pair in pairs), "invalid A/B pair")
        if len(pairs) < 3:
            row["status"] = "more_windows"
            continue
        a, b = map(median, zip(*pairs))
        gains = [100 * (x - y) / x for x, y in pairs]
        gain = 100 * (a - b) / a
        paired = median(gains)
        require(all(map(math.isfinite, gains + [gain, paired, w*a, w*b])), "overflow")
        weighted_a.append(w * a)
        weighted_b.append(w * b)
        row.update(base_us=a, candidate_us=b, gain_pct=gain, paired_gain_pct=paired,
                   pairs=len(pairs), noise_pct=noise)
        if max(gain, paired) < -max(limit, noise):
            row["status"] = "regression"
        elif min(gain, paired) < -limit or (gain > noise and paired <= noise) or (
                paired > noise and gain <= noise):
            row["status"] = "retest"
        elif min(gain, paired) > noise:
            row["status"] = "improved"
        else:
            row["status"] = "flat_or_tolerated"
    statuses = {row["status"] for row in rows}
    if len(weighted_a) == len(rows):
        a, b = math.fsum(weighted_a), math.fsum(weighted_b)
        require(a > 0 and b > 0, "invalid weighted latency")
        gain = 100 * (a - b) / a
        noise = math.fsum(x / a * r["noise_pct"] for x, r in zip(weighted_a, rows))
        require(math.isfinite(gain) and math.isfinite(noise), "overflow")
        result.update(weighted_gain_pct=gain, weighted_noise_pct=noise)
    if "reject_accuracy" in statuses:
        result["decision"] = "reject_accuracy"
    elif "regression" in statuses:
        result["decision"] = "reject_or_guard"
    elif statuses - {"improved", "flat_or_tolerated"}:
        result["decision"] = "retest"
    else:
        result["decision"] = ("advance_to_validation" if "improved" in statuses and
                              gain > max(noise, minimum) else "no_clear_win")
    return result


def unique_keys(items):
    require(len(dict(items)) == len(items), "duplicate JSON key")
    return dict(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON file, or - for stdin")
    args = parser.parse_args()
    try:
        if args.input == "-":
            data = json.load(sys.stdin, object_pairs_hook=unique_keys)
        else:
            with open(args.input, encoding="utf-8-sig") as f:
                data = json.load(f, object_pairs_hook=unique_keys)
        result = screen(data)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    return 0 if result["decision"] == "advance_to_validation" else 1


if __name__ == "__main__":
    sys.exit(main())

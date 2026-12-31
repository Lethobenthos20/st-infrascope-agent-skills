#!/usr/bin/env python3
"""Audit AISBench / vLLM JSONL generation & benchmark outputs for precision gates.

Incorporates cross-project anti-false-pass rules:
  1. Strict `\\n` line splitting (never splitting Unicode U+2028 / U+2029 inside prompts).
  2. Automatic text extraction across `prediction`, `response`, `output`, `generated_text`,
     or OpenAI `choices[0]` (prevents `response==""` 0/0 false green).
  3. Pre-first-EOS slicing when `token_ids` and `--eos-ids` are supplied (eliminates
     `ignore_eos=True` post-EOS special-token loops & false repetition alarms).
  4. Hard anomaly counters: `pos0_bang` (token 0 is `!` / ID 0), `start_bang` (`!!!!` prefix),
     `bang32` (`>=32` `!`), substring/n-gram loops (e.g. `Fargo`x10, `1.1.1.1.`),
     `garble_ufffd` (U+FFFD replacement char), `unclosed_think`, `leaked_control_tag`.
  5. Strict 4-bucket benchmark accounting (`correct`, `wrong_answer`, `parse_failed`,
     `inference_failed`) + `--expected N` total-count check (prevents partial-crash exit_code=0).

Zero third-party dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

CONTROL_TAG_RE = re.compile(r"<\|(?:im_start|im_end|endoftext|end_of_msg|close|xt\w*)\|>")
REPEAT_UNIT_RE = re.compile(r"(.{3,64}?)\1{7,}", re.DOTALL)
SHORT_PUNCT_LOOP_RE = re.compile(r"([0-9A-Za-z\.\!\?]{1,4})\1{19,}")


def _extract_text(rec: dict[str, Any]) -> str | None:
    for key in ("prediction", "response", "output", "generated_text", "text", "completion"):
        val = rec.get(key)
        if isinstance(val, str) and val != "":
            return val
    choices = rec.get("choices")
    if isinstance(choices, list) and choices:
        c0 = choices[0]
        if isinstance(c0, dict):
            msg = c0.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str) and msg["content"] != "":
                return msg["content"]
            if isinstance(c0.get("text"), str) and c0["text"] != "":
                return c0["text"]
    # Distinguish explicit empty string output vs missing/failed inference
    for key in ("prediction", "response", "output", "generated_text", "text"):
        if key in rec and rec[key] == "":
            return ""
    return None


def _extract_token_ids(rec: dict[str, Any]) -> list[int] | None:
    for key in ("token_ids", "output_token_ids", "generated_token_ids"):
        val = rec.get(key)
        if isinstance(val, list) and all(isinstance(x, int) for x in val):
            return val
    choices = rec.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        val = choices[0].get("token_ids")
        if isinstance(val, list) and all(isinstance(x, int) for x in val):
            return val
    return None


def _has_token_id_loop(tids: list[int], min_period: int = 1, max_period: int = 32, min_repeats: int = 10) -> bool:
    n = len(tids)
    for p in range(min_period, min(max_period, n // min_repeats) + 1):
        span = p * min_repeats
        for start in range(0, n - span + 1, max(1, p)):
            unit = tids[start : start + p]
            if tids[start : start + span] == unit * min_repeats:
                return True
    return False


def audit_jsonl_file(
    path: Path,
    eos_ids: set[int] | None = None,
    bang_token_ids: set[int] | None = None,
    expected_len: int | None = None,
) -> dict[str, Any]:
    raw_bytes = path.read_bytes()
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    # CRITICAL: split ONLY on '\n', strip trailing '\r'. Do NOT use .splitlines() (splits U+2028!).
    raw_lines = [ln.rstrip("\r") for ln in raw_text.split("\n") if ln.strip()]

    eos_set = eos_ids or set()
    bang_id_set = bang_token_ids if bang_token_ids is not None else {0}

    stats: dict[str, Any] = {
        "file": str(path),
        "total_records": len(raw_lines),
        "total_generated_tokens": 0,
        "token_counted_records": 0,
        "short_token_records": [],
        "json_decode_errors": 0,
        "empty_text_records": 0,
        "pos0_bang": [],
        "start_bang": [],
        "bang32": [],
        "repeat_loop": [],
        "post_eos_only_loop": [],
        "garble_ufffd": [],
        "unclosed_think": [],
        "leaked_control_tag": [],
        "buckets": {
            "correct": 0,
            "wrong_answer": 0,
            "parse_failed": 0,
            "inference_failed": 0,
            "unscored": 0,
        },
    }

    for idx, line in enumerate(raw_lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            stats["json_decode_errors"] += 1
            stats["buckets"]["inference_failed"] += 1
            continue

        case_id = str(rec.get("id", rec.get("case_id", rec.get("index", idx))))
        text = _extract_text(rec)
        tids = _extract_token_ids(rec)

        if rec.get("error") or rec.get("status") in {"error", "failed"} or rec.get("http_status", 200) >= 400:
            stats["buckets"]["inference_failed"] += 1
            continue

        if text is None:
            stats["empty_text_records"] += 1
            stats["buckets"]["inference_failed"] += 1
            continue

        if text == "":
            stats["empty_text_records"] += 1

        out_tok_count: int | None = len(tids) if tids is not None else None
        if out_tok_count is None:
            for k_tok in ("output_tokens", "completion_tokens", "generated_tokens", "output_len"):
                v_tok = rec.get(k_tok)
                if isinstance(v_tok, int):
                    out_tok_count = v_tok
                    break
            if out_tok_count is None and isinstance(rec.get("usage"), dict):
                v_tok = rec["usage"].get("completion_tokens")
                if isinstance(v_tok, int):
                    out_tok_count = v_tok
        if out_tok_count is not None:
            stats["total_generated_tokens"] += out_tok_count
            stats["token_counted_records"] += 1
            if expected_len is not None and out_tok_count < expected_len:
                stats["short_token_records"].append(f"{case_id}({out_tok_count}<{expected_len})")

        # Slice token IDs at first EOS if available
        pre_eos_tids = tids
        post_eos_tids: list[int] = []
        if tids is not None and eos_set:
            first_eos = next((i for i, t in enumerate(tids) if t in eos_set), None)
            if first_eos is not None:
                pre_eos_tids = tids[:first_eos]
                post_eos_tids = tids[first_eos + 1 :]

        # Slice text at first literal EOS marker if present
        pre_eos_text = text
        for marker in ("<|im_end|>", "<|endoftext|>", "<|end_of_msg|>"):
            pos = pre_eos_text.find(marker)
            if pos != -1:
                pre_eos_text = pre_eos_text[:pos]

        # 1. pos=0 / start bang check (pre-EOS)
        is_pos0_bang = False
        if pre_eos_tids is not None and len(pre_eos_tids) > 0 and pre_eos_tids[0] in bang_id_set and pre_eos_text.startswith("!"):
            is_pos0_bang = True
        elif pre_eos_text.startswith("!!!!"):
            is_pos0_bang = True

        if is_pos0_bang:
            stats["pos0_bang"].append(case_id)
        if pre_eos_text.lstrip().startswith("!!!!"):
            stats["start_bang"].append(case_id)
        if "!" * 32 in pre_eos_text:
            stats["bang32"].append(case_id)

        # 2. Repetition loop (pre-EOS vs post-EOS)
        pre_loop = bool(REPEAT_UNIT_RE.search(pre_eos_text) or SHORT_PUNCT_LOOP_RE.search(pre_eos_text))
        if not pre_loop and pre_eos_tids is not None:
            pre_loop = _has_token_id_loop(pre_eos_tids)

        if pre_loop:
            stats["repeat_loop"].append(case_id)
        elif post_eos_tids and _has_token_id_loop(post_eos_tids):
            stats["post_eos_only_loop"].append(case_id)

        # 3. UTF-8 replacement char U+FFFD
        if "\ufffd" in pre_eos_text:
            stats["garble_ufffd"].append(case_id)

        # 4. Unclosed <think> & leaked control tags
        if "<think>" in pre_eos_text and "</think>" not in pre_eos_text:
            stats["unclosed_think"].append(case_id)
        if CONTROL_TAG_RE.search(pre_eos_text):
            stats["leaked_control_tag"].append(case_id)

        # 5. Strict 4-bucket scoring classification when scoring fields exist
        if any(k in rec for k in ("correct", "is_correct", "acc", "score", "parsed_pred", "extracted_answer")):
            if rec.get("parse_failed") is True or (
                "extracted_answer" in rec and rec["extracted_answer"] in (None, "")
            ):
                stats["buckets"]["parse_failed"] += 1
            else:
                flag = rec.get("correct", rec.get("is_correct", rec.get("acc", rec.get("score"))))
                if flag in (True, 1, 1.0, "true", "True", "pass"):
                    stats["buckets"]["correct"] += 1
                elif flag in (False, 0, 0.0, "false", "False", "fail"):
                    if "<think>" in pre_eos_text and "</think>" not in pre_eos_text:
                        stats["buckets"]["parse_failed"] += 1
                    else:
                        stats["buckets"]["wrong_answer"] += 1
                else:
                    stats["buckets"]["unscored"] += 1
        else:
            stats["buckets"]["unscored"] += 1

    return stats


def evaluate_gates(
    reports: list[dict[str, Any]],
    expected_total: int | None,
    max_repeat: int,
    max_ufffd: int,
    min_accuracy: float | None,
    expected_len: int | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for rep in reports:
        fname = Path(rep["file"]).name
        if rep["total_records"] == 0:
            reasons.append(f"{fname}: 0 条有效记录（疑似空文件或读取路径错误）")
        if expected_total is not None and rep["total_records"] != expected_total:
            reasons.append(f"{fname}: 记录数 {rep['total_records']} != 预期总题数 {expected_total}（警惕中途断连假绿）")
        if rep["json_decode_errors"] > 0:
            reasons.append(f"{fname}: 存在 {rep['json_decode_errors']} 行 JSON 解析损坏")
        if rep["buckets"]["inference_failed"] > 0:
            reasons.append(f"{fname}: inference_failed={rep['buckets']['inference_failed']}（含空字段或请求报错，警惕读错字段名）")
        if len(rep["pos0_bang"]) > 0 or len(rep["start_bang"]) > 0:
            reasons.append(f"{fname}: 触发首 token 感叹号红线 pos0_bang={len(rep['pos0_bang'])}, start_bang={len(rep['start_bang'])}")
        if len(rep["bang32"]) > 0:
            reasons.append(f"{fname}: 触发连续 >=32 感叹号红线 bang32={len(rep['bang32'])}")
        if len(rep["repeat_loop"]) > max_repeat:
            reasons.append(f"{fname}: 首个 EOS 前复读数 {len(rep['repeat_loop'])} > 允许上限 {max_repeat}")
        if rep["garble_ufffd"] and len(rep["garble_ufffd"]) > max_ufffd:
            reasons.append(f"{fname}: U+FFFD 异常替换字符条数 {len(rep['garble_ufffd'])} > 允许上限 {max_ufffd}")
        elif len(rep["garble_ufffd"]) > max_ufffd:
            reasons.append(f"{fname}: U+FFFD 异常替换字符条数 {len(rep['garble_ufffd'])} > 允许上限 {max_ufffd}")
        if expected_len is not None:
            if rep.get("token_counted_records", 0) == 0:
                reasons.append(f"{fname}: 指定了 --expected-len {expected_len} 但记录缺少 token_ids / completion_tokens 字段")
            elif rep.get("short_token_records"):
                reasons.append(
                    f"{fname}: 定长生成存在 {len(rep['short_token_records'])} 条提前截断 "
                    f"(总 token={rep['total_generated_tokens']} < {rep['token_counted_records'] * expected_len}，"
                    f"警惕 HTTP 200 & preempt==0 下的 PD 跨角色 Recompute triggered 隐蔽早停 C45): {rep['short_token_records'][:5]}"
                )

        scored_total = (
            rep["buckets"]["correct"]
            + rep["buckets"]["wrong_answer"]
            + rep["buckets"]["parse_failed"]
            + rep["buckets"]["inference_failed"]
        )
        if min_accuracy is not None and scored_total > 0:
            denom = expected_total if expected_total is not None else scored_total
            acc = 100.0 * rep["buckets"]["correct"] / denom
            if acc < min_accuracy:
                reasons.append(f"{fname}: 严格准确率 {acc:.2f}% ({rep['buckets']['correct']}/{denom}) < 红线 {min_accuracy:.2f}%")

    return len(reasons) == 0, reasons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit vLLM / AISBench JSONL outputs against precision & repetition gates.")
    parser.add_argument("files", nargs="+", help="One or more JSONL files (e.g., warmup.jsonl measure.jsonl).")
    parser.add_argument("--expected", type=int, default=None, help="Expected record count per file (rejects partial runs).")
    parser.add_argument(
        "--expected-len",
        type=int,
        default=None,
        help="Expected generated token count per request for fixed-length runs (catches hidden PD recompute truncation).",
    )
    parser.add_argument("--eos-ids", type=str, default="", help="Comma-separated EOS token IDs (e.g. 248044,248046).")
    parser.add_argument("--max-repeat", type=int, default=0, help="Max allowed pre-EOS repetition samples (default: 0).")
    parser.add_argument("--max-ufffd", type=int, default=0, help="Max allowed U+FFFD replacement-char samples (default: 0).")
    parser.add_argument("--min-acc", type=float, default=None, help="Minimum strict accuracy percentage (0-100).")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    parser.add_argument("--auto-update", action="store_true", help="Auto self-update from KernelScope if outdated.")
    parser.add_argument("--no-update-check", action="store_true", help="Skip non-blocking KernelScope version check.")
    args = parser.parse_args(argv)

    try:
        import self_update  # type: ignore

        self_update.maybe_notify_or_auto_update(auto_update=args.auto_update, no_update_check=args.no_update_check)
    except Exception:
        pass

    eos_ids = {int(x.strip()) for x in args.eos_ids.split(",") if x.strip()}
    reports = [audit_jsonl_file(Path(f), eos_ids=eos_ids, expected_len=args.expected_len) for f in args.files]
    passed, reasons = evaluate_gates(
        reports, args.expected, args.max_repeat, args.max_ufffd, args.min_acc, expected_len=args.expected_len
    )

    payload = {"gate_status": "PASS" if passed else "FAIL", "failure_reasons": reasons, "reports": reports}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"=== 精度与输出质量门禁结论: {payload['gate_status']} ===")
        for rep in reports:
            b = rep["buckets"]
            print(
                f"\n文件: {rep['file']} (总记录={rep['total_records']})"
                f"\n  首Token感叹号: pos0={len(rep['pos0_bang'])}, start_bang={len(rep['start_bang'])}, bang32={len(rep['bang32'])}"
                f"\n  EOS前复读={len(rep['repeat_loop'])} (仅EOS后强制续写循环={len(rep['post_eos_only_loop'])})"
                f"\n  U+FFFD乱码={len(rep['garble_ufffd'])}, 未闭合<think>={len(rep['unclosed_think'])}, 控制符泄露={len(rep['leaked_control_tag'])}"
                f"\n  四分类账本: correct={b['correct']}, wrong={b['wrong_answer']}, parse_failed={b['parse_failed']}, inference_failed={b['inference_failed']}, unscored={b['unscored']}"
            )
            for key in ("pos0_bang", "bang32", "repeat_loop", "garble_ufffd"):
                if rep[key]:
                    print(f"    -> {key} 样本ID(前10): {rep[key][:10]}")
        if reasons:
            print("\n未通过原因:")
            for r in reasons:
                print(f"  - {r}")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

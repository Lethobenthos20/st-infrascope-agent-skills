#!/usr/bin/env python3
"""Unit tests for ascend-precision-guard helper scripts."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_eval_outputs as auditor  # noqa: E402
import scan_precision_risks as scanner  # noqa: E402
import self_update as updater  # noqa: E402


class TestScanPrecisionRisks(unittest.TestCase):
    def test_detects_python_high_risk_patterns(self) -> None:
        diff = """diff --git a/vllm_ascend/demo.py b/vllm_ascend/demo.py
+++ b/vllm_ascend/demo.py
@@ -1,3 +1,20 @@
+@triton.jit
+def bad_cv_kernel(x_ptr, rows: tl.constexpr):
+    acc = tl.dot(a, b)
+    p = tl.exp(acc)
+    return tl.sum(p, axis=0)
+
+def forward(self, all_token_ids, weight_3d, attn_metadata, kv_cache, slots, initial_state):
+    hist = all_token_ids.gpu[row_idx, col_idx]
+    w2d = F.pad(weight_3d, (0, 0, 0, 2)).view(128, 256)
+    w_nz = torch_npu.npu_format_cast(w2d, ACL_FORMAT_FRACTAL_NZ)
+    n_tok = attn_metadata.num_actual_tokens if attn_metadata else 0
+    kv_cache[slots] = src
+    self.rotary_emb(positions, q, k)
+    scratch = torch.empty_like(initial_state)
+    if soc == "Ascend910_9382":
+        pass
"""
        findings = scanner._scan_diff_text(diff)
        rules = {f.rule_id for f in findings}
        self.assertIn("TRITON_CV_MIXED_KERNEL", rules)
        self.assertIn("TRITON_UNMASKED_EXP", rules)
        self.assertIn("DYNAMIC_DIM_IN_CONSTEXPR", rules)
        self.assertIn("UVA_2D_BROADCAST_INDEX", rules)
        self.assertIn("PAD_VIEW_TO_FRACTAL_NZ", rules)
        self.assertIn("DYNAMO_METADATA_ZERO_FOLD", rules)
        self.assertIn("STRIDED_CACHE_INDEX_PUT", rules)
        self.assertIn("OUT_OF_PLACE_ROPE_IGNORED", rules)
        self.assertIn("UNINITIALIZED_INITIAL_STATE_SCRATCH", rules)
        self.assertIn("HARDCODED_SINGLE_A3_SKU", rules)

    def test_clone_before_nz_clears_pad_view_warning(self) -> None:
        diff = """diff --git a/vllm_ascend/mla_v1.py b/vllm_ascend/mla_v1.py
+++ b/vllm_ascend/mla_v1.py
@@ -10,1 +10,3 @@
+    w2d = F.pad(weight_3d, (0, 0, 0, 2)).view(128, 256).clone()
+    w_nz = torch_npu.npu_format_cast(w2d, ACL_FORMAT_FRACTAL_NZ)
"""
        findings = scanner._scan_diff_text(diff)
        self.assertNotIn("PAD_VIEW_TO_FRACTAL_NZ", {f.rule_id for f in findings})

    def test_detects_cpp_and_yaml_patterns(self) -> None:
        diff = """diff --git a/csrc/op.h b/csrc/op.h
+++ b/csrc/op.h
@@ -1,1 +1,7 @@
+    uint32_t gap = uint32_t((stride - width) * sizeof(half));
+    if (!eligible) return;
+    if (false) {
+        WaitFlag<HardEvent::MTE2_MTE1>(event_id);
+    }
+    Duplicate(ub_buf, 0.0f, 64);
+    DataCopy(gm_out, ub_buf, 64);
diff --git a/tests/nightly.yaml b/tests/nightly.yaml
+++ b/tests/nightly.yaml
@@ -1,1 +1,2 @@
+baseline: 0
+threshold: 100
"""
        findings = scanner._scan_diff_text(diff)
        rules = {f.rule_id for f in findings}
        self.assertIn("UNSIGNED_DMA_STRIDE_UNDERFLOW", rules)
        self.assertIn("SILENT_NOOP_KERNEL_RETURN", rules)
        self.assertIn("DISABLED_SYNC_IF_FALSE", rules)
        self.assertIn("ASCENDC_UB_REUSE_WITHOUT_BARRIER", rules)
        self.assertIn("CI_FALSE_GREEN_THRESHOLD", rules)

    def test_detects_deep_water_v030_patterns(self) -> None:
        diff = """diff --git a/vllm_ascend/ops/mega_gdn_commit.py b/vllm_ascend/ops/mega_gdn_commit.py
+++ b/vllm_ascend/ops/mega_gdn_commit.py
@@ -1,2 +1,14 @@
+CMD = ["bisheng", "--cce-aicore-arch=dav-c220", "gdn_commit_vec.cpp"]
+def run_step(self, reqs, token_ids):
+    global _MEGA_WORKSPACE
+    if _MEGA_WORKSPACE is None:
+        _MEGA_WORKSPACE = torch.empty(1024, device="npu")
+    order = torch.argsort(token_ids)
+    for req in reqs:
+        out = self.mlp(req)
+@triton.jit
+def bad_mix():
+    with scope(core_mode="cube"):
+        buf = insert_slice(dst, src)
+    a, b = tl.split(packed)
diff --git a/csrc/s44_tail.cpp b/csrc/s44_tail.cpp
+++ b/csrc/s44_tail.cpp
@@ -1,1 +1,3 @@
+    CrossCoreSetFlag<0x2, PIPE_FIX>(0);
+    if ((unsigned)slot > 32u) slot = 0;
"""
        findings = scanner._scan_diff_text(diff)
        rules = {f.rule_id for f in findings}
        self.assertIn("ASCENDC_AIV_WRONG_ARCH_FLAG", rules)
        self.assertIn("LAZY_GLOBAL_WORKSPACE_IN_GRAPH", rules)
        self.assertIn("NPU_INT_ARGSORT_AICPU", rules)
        self.assertIn("PER_REQ_LOOP_AROUND_EP_MOE", rules)
        self.assertIn("TRITON_CUBE_SCOPE_VECTOR_SLICE", rules)
        self.assertIn("TRITON_TL_SPLIT_REGRESSION", rules)
        self.assertIn("ASCENDC_CROSS_CORE_NO_SYNC_BASE", rules)
        self.assertIn("HARDCODED_SLOT_UPPER_CLAMP", rules)

    def test_detects_wave9_13_v040_patterns(self) -> None:
        diff = """diff --git a/vllm_ascend/ops/gdn_slots.py b/vllm_ascend/ops/gdn_slots.py
+++ b/vllm_ascend/ops/gdn_slots.py
@@ -1,2 +1,5 @@
+@triton.jit
+def move_slots(pool_ptr, slot_ptr, pool_stride):
+    slot = tl.load(slot_ptr)
+    base = pool_ptr + slot * pool_stride
diff --git a/csrc/msd_moe_ops.cpp b/csrc/msd_moe_ops.cpp
+++ b/csrc/msd_moe_ops.cpp
@@ -1,2 +1,14 @@
+    AscendC::SetSyncBaseAddr(ffts_addr);
+    if (c10_npu::currentStreamCaptureStatus() != c10_npu::CaptureStatus::None) {
+        launch_direct(raw_stream);
+    }
+    cmd.SetCustomHandler([=]() -> int {
+        return run_kernel(input_tensor.data_ptr());
+    });
+    Cast(outUb, accUb, RoundMode::CAST_ROUND, 256);
+    DataCopy(sc[0], gW2S[off], 512);
+    CrossCoreWaitFlag<0x2, PIPE_FIX>(0);
+    if (my_rows > 0) {
+        WaitFlag<HardEvent::MTE2_V>(0);
+    }
"""
        findings = scanner._scan_diff_text(diff)
        rules = {f.rule_id for f in findings}
        self.assertIn("TRITON_UNCLAMPED_SIGNED_SLOT_OFFSET", rules)
        self.assertIn("PTA_CAPTURE_DIRECT_LAUNCH_NO_DRAIN", rules)
        self.assertIn("PTA_OPCOMMAND_CAPTURES_TENSOR", rules)
        self.assertIn("ASCENDC_CAST_ROUND_NOT_RNE", rules)
        self.assertIn("ASCENDC_UNCONSUMED_DMA_ON_EMPTY_BRANCH", rules)

        clean_diff = """diff --git a/csrc/msd_moe_ops.cpp b/csrc/msd_moe_ops.cpp
+++ b/csrc/msd_moe_ops.cpp
@@ -1,2 +1,8 @@
+    AscendC::SetSyncBaseAddr(ffts_addr);
+    if (my_rows > 0) {
+        DataCopy(sc[0], gW2S[off], 512);
+    }
+    CrossCoreWaitFlag<0x2, PIPE_FIX>(0);
+    if (my_rows > 0) {
+        WaitFlag<HardEvent::MTE2_V>(0);
+    }
"""
        clean_rules = {f.rule_id for f in scanner._scan_diff_text(clean_diff)}
        self.assertNotIn("ASCENDC_UNCONSUMED_DMA_ON_EMPTY_BRANCH", clean_rules)


class TestAuditEvalOutputs(unittest.TestCase):
    def test_handles_u2028_prediction_field_and_pre_post_eos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.jsonl"
            # Embed literal U+2028 inside JSON string (must not split line!)
            rec1 = {
                "id": "q1",
                "prompt": "LineA\u2028LineB",
                "response": "",
                "prediction": "<think>17+25=42</think>#### 42",
                "token_ids": [10, 11, 248046, 16, 13, 16, 13, 16, 13, 16, 13, 16, 13, 16, 13, 16, 13, 16, 13, 16, 13, 16, 13],
                "correct": True,
            }
            rec2 = {
                "id": "q2_pos0_bang",
                "prediction": "!" * 40,
                "token_ids": [0] * 40,
                "correct": False,
            }
            rec3 = {
                "id": "q3_fargo",
                "prediction": "1, 2, 3, " + "Fargo, " * 15,
                "correct": False,
            }
            rec4 = {
                "id": "q4_trunc",
                "prediction": "<think>long reasoning without close...\ufffd",
                "correct": False,
            }
            content = "\n".join(json.dumps(r, ensure_ascii=False) for r in (rec1, rec2, rec3, rec4)) + "\n"
            p.write_bytes(content.encode("utf-8"))

            rep = auditor.audit_jsonl_file(p, eos_ids={248046})
            self.assertEqual(rep["total_records"], 4)
            self.assertEqual(rep["json_decode_errors"], 0)
            # rec1 has loop ONLY after EOS 248046 -> must NOT be counted as pre-EOS repeat_loop!
            self.assertEqual(rep["post_eos_only_loop"], ["q1"])
            self.assertEqual(rep["pos0_bang"], ["q2_pos0_bang"])
            self.assertEqual(rep["bang32"], ["q2_pos0_bang"])
            self.assertIn("q3_fargo", rep["repeat_loop"])
            self.assertNotIn("q1", rep["repeat_loop"])
            self.assertEqual(rep["garble_ufffd"], ["q4_trunc"])
            self.assertEqual(rep["unclosed_think"], ["q4_trunc"])
            self.assertEqual(rep["buckets"]["correct"], 1)
            self.assertEqual(rep["buckets"]["parse_failed"], 1)
            self.assertEqual(rep["buckets"]["wrong_answer"], 2)

            passed, reasons = auditor.evaluate_gates([rep], expected_total=5, max_repeat=0, max_ufffd=0, min_accuracy=90.0)
            self.assertFalse(passed)
            self.assertTrue(any("!= 预期总题数 5" in r for r in reasons))

    def test_detects_fixed_length_hidden_recompute_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fixed1024.jsonl"
            recs = [
                {"id": "r1", "prediction": "ok " * 100, "completion_tokens": 1024},
                {"id": "r2_recompute_cut", "prediction": "cut", "completion_tokens": 240},
            ]
            p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            rep = auditor.audit_jsonl_file(p, expected_len=1024)
            self.assertEqual(rep["total_generated_tokens"], 1264)
            self.assertEqual(len(rep["short_token_records"]), 1)
            passed, reasons = auditor.evaluate_gates([rep], expected_total=2, max_repeat=0, max_ufffd=0, min_accuracy=None, expected_len=1024)
            self.assertFalse(passed)
            self.assertTrue(any("Recompute triggered" in r for r in reasons))


class TestSelfUpdate(unittest.TestCase):
    def test_check_and_atomic_self_update_over_http(self) -> None:
        import http.server
        import io
        import threading
        import zipfile

        manifest_payload = {
            "version": "0.2.4",
            "minCompatibleVersion": "0.2.0",
            "bundleHash": "a1b2c3d4e5f6",
            "releasedAt": "2026-12-18",
            "changelog": "新增 ascend-precision-guard 精度防线与免权限自更新",
            "skills": ["ascend-precision-guard"],
        }
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest_payload))
            zf.writestr(
                "ascend-precision-guard/.skill-bundle-manifest.json",
                json.dumps(manifest_payload),
            )
            zf.writestr(
                "ascend-precision-guard/SKILL.md",
                '---\nname: ascend-precision-guard\ndescription: demo\nmetadata:\n  version: "0.2.4"\n---\n# Updated!\n',
            )
            zf.writestr("ascend-precision-guard/references/new-rule.md", "# New Rule\n")
        zip_bytes = buf.getvalue()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/api/skills/manifest.json"):
                    body = json.dumps(manifest_payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/api/skills/bundle.zip"):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Length", str(len(zip_bytes)))
                    self.end_headers()
                    self.wfile.write(zip_bytes)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}"
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "skills"
                sdir = root / "ascend-precision-guard"
                sdir.mkdir(parents=True)
                (sdir / "SKILL.md").write_text('---\nname: ascend-precision-guard\nmetadata:\n  version: "0.2.3"\n---\n', encoding="utf-8")
                (sdir / ".skill-bundle-manifest.json").write_text(
                    json.dumps({"version": "0.2.3", "bundleHash": "000000000000", "origin": url}),
                    encoding="utf-8",
                )

                chk1 = updater.check_remote_update(base_url=url, skill_dir=sdir, use_cache=False)
                self.assertTrue(chk1["checked"])
                self.assertTrue(chk1["outdated"])
                self.assertEqual(chk1["latestHash"], "a1b2c3d4e5f6")

                upd = updater.perform_self_update(base_url=url, skill_dir=sdir, target_roots=[root])
                self.assertTrue(upd["ok"])
                self.assertEqual(upd["version"], "0.2.4")
                self.assertTrue((sdir / "references" / "new-rule.md").is_file())

                chk2 = updater.check_remote_update(base_url=url, skill_dir=sdir, use_cache=False)
                self.assertTrue(chk2["checked"])
                self.assertFalse(chk2["outdated"])

                # Local version upgraded ahead of remote bundle (0.3.0 > 0.2.4) must NOT be flagged outdated
                (sdir / "SKILL.md").write_text('---\nname: ascend-precision-guard\nmetadata:\n  version: "0.3.0"\n---\n', encoding="utf-8")
                chk3 = updater.check_remote_update(base_url=url, skill_dir=sdir, use_cache=False)
                self.assertTrue(chk3["checked"])
                self.assertFalse(chk3["outdated"])
                self.assertEqual(chk3["localVersion"], "0.3.0")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_rejects_zip_path_traversal(self) -> None:
        import io
        import zipfile

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("../evil.txt", "boom")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                updater._validate_and_extract_zip(buf.getvalue(), Path(tmp), {"ascend-precision-guard"})


if __name__ == "__main__":
    unittest.main()

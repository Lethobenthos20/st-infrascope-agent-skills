#!/usr/bin/env python3
"""Unit tests for check_tiling_cliff.py."""

from __future__ import annotations

import unittest

from check_tiling_cliff import analyze_plan


class TestCheckTilingCliff(unittest.TestCase):
    def test_a3_25th_block_wave_cliff(self) -> None:
        # N=3088 with tile_n=128 -> 25 blocks on 24 AIC -> wave cliff!
        rep = analyze_plan("a3", "aic", m=128, n=3088, k=2048, tile_m=128, tile_n=128, active_ub_kib=64, working_set_mib=32)
        codes = {a["code"] for a in rep["advisories"]}
        self.assertIn("WAVE_TAIL_CLIFF", codes)

    def test_nz_matmul_m40_scalar_stall(self) -> None:
        rep = analyze_plan(
            "a3", "aic", m=40, n=3072, k=8192, tile_m=40, tile_n=128, active_ub_kib=64, working_set_mib=40, nz_matmul=True
        )
        codes = {a["code"] for a in rep["advisories"]}
        self.assertIn("NZ_MATMUL_M_SCALAR_STALL", codes)

    def test_ub_half_and_l2_eviction_and_narrow_k(self) -> None:
        rep = analyze_plan("a3", "aic", m=64, n=3072, k=4, tile_m=64, tile_n=128, active_ub_kib=140, working_set_mib=288)
        codes = {a["code"] for a in rep["advisories"]}
        self.assertIn("UB_BLOCKS_MULTIBUFFER", codes)
        self.assertIn("L2_SELF_EVICTION_RISK", codes)
        self.assertIn("NARROW_K_FORCED_CUBE", codes)

    def test_clean_geometry(self) -> None:
        rep = analyze_plan("a3", "aiv", m=48, n=256, k=128, tile_m=1, tile_n=256, active_ub_kib=80, working_set_mib=48)
        codes = {a["code"] for a in rep["advisories"]}
        self.assertEqual(codes, {"GEOMETRY_CLEAN"})

    def test_ub_stack_reserve_and_uneven_wave_sync_deadlock(self) -> None:
        rep = analyze_plan(
            "a3",
            "aic",
            m=4096,
            n=256,
            k=2048,
            tile_m=128,
            tile_n=256,
            active_ub_kib=180.75,
            working_set_mib=64,
            cross_core_sync=True,
        )
        codes = {a["code"] for a in rep["advisories"]}
        self.assertIn("UB_COMPILER_STACK_RESERVE_RISK", codes)
        self.assertIn("UNEVEN_WAVE_CROSS_CORE_SYNC_DEADLOCK", codes)


if __name__ == "__main__":
    unittest.main()

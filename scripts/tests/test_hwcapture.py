"""hwcapture.py 单元测试（仅使用标准库 unittest）。"""

from __future__ import annotations

import getpass
import json
import re
import socket
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hwcapture  # noqa: E402


class TestHwCaptureParsers(unittest.TestCase):
    def test_cpuinfo_flags_fixture(self) -> None:
        fixture = (
            "processor\t: 0\n"
            "flags\t\t: fpu vme sse4_2 avx avx2 fma bmi1 bmi2 popcnt aes\n"
        )
        parsed = hwcapture.parse_cpuinfo_flags(fixture)
        self.assertTrue(parsed["sse4_2"])
        self.assertTrue(parsed["avx2"])
        self.assertTrue(parsed["fma"])
        self.assertTrue(parsed["bmi2"])
        self.assertFalse(parsed["avx512f"])
        self.assertFalse(parsed["avx_vnni"])

    def test_cache_size_fixture(self) -> None:
        self.assertEqual(hwcapture.parse_cache_size_kib("32K"), 32)
        self.assertEqual(hwcapture.parse_cache_size_kib("6144K"), 6144)
        self.assertEqual(hwcapture.parse_cache_size_kib("16M"), 16384)
        self.assertIsNone(hwcapture.parse_cache_size_kib("invalid"))

    def test_thread_siblings_list_fixture(self) -> None:
        self.assertEqual(hwcapture.parse_cpu_list("0,4"), [0, 4])
        self.assertEqual(hwcapture.parse_cpu_list("0-1"), [0, 1])
        self.assertEqual(hwcapture.parse_cpu_list("0-2,4"), [0, 1, 2, 4])

    def test_no_turbo_fixture(self) -> None:
        self.assertTrue(hwcapture.parse_no_turbo("0"))
        self.assertFalse(hwcapture.parse_no_turbo("1"))
        self.assertIsNone(hwcapture.parse_no_turbo(None))

    def test_ac_online_fixture(self) -> None:
        self.assertTrue(hwcapture.parse_ac_online("1"))
        self.assertFalse(hwcapture.parse_ac_online("0"))
        self.assertIsNone(hwcapture.parse_ac_online(None))

    def test_missing_file_returns_none(self) -> None:
        self.assertIsNone(hwcapture.read_text_safe("/nonexistent/keyrag/path/file"))

    def test_governor_and_bench_ready_fixture(self) -> None:
        manifest = {
            "power": {"ac_online": True},
            "frequency": {
                "governor_by_cpu": {"cpu0": "performance", "cpu1": "performance"},
                "power_profile": None,
            },
            "load": {"avg1": 0.99},
            "thermal": {"pkg_temp_c": 61.9, "throttle_counts": {"cpu0": 25000, "cpu1": 25000}},
        }
        # 累积 throttle_counts 不应导致 bench_ready 为 False
        res = hwcapture.evaluate_bench_ready(manifest)
        self.assertTrue(res["ready"])

        # 温度达到或超过 62.0 C 时应为 False
        manifest["thermal"]["pkg_temp_c"] = 62.0
        self.assertFalse(hwcapture.evaluate_bench_ready(manifest)["ready"])
        manifest["thermal"]["pkg_temp_c"] = 61.9

        # load avg1 达到或超过 1.0 时应为 False
        manifest["load"]["avg1"] = 1.0
        self.assertFalse(hwcapture.evaluate_bench_ready(manifest)["ready"])
        manifest["load"]["avg1"] = 0.99

        # 非 performance governor 应为 False
        manifest["frequency"]["governor_by_cpu"]["cpu1"] = "powersave"
        self.assertFalse(hwcapture.evaluate_bench_ready(manifest)["ready"])

    def test_manifest_privacy_and_schema(self) -> None:
        manifest = hwcapture.collect_manifest(profile="test-profile")
        self.assertEqual(manifest["schema"], "kr-hw-manifest/1")
        self.assertEqual(manifest["profile"], "test-profile")
        self.assertIsNone(manifest["memory"]["channels"])

        raw = json.dumps(manifest, sort_keys=True)
        hostname = socket.gethostname()
        username = getpass.getuser()
        if hostname:
            self.assertNotIn(hostname, raw)
        if username:
            self.assertNotIn(username, raw)
        self.assertIsNone(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", raw))
        self.assertIsNone(re.search(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b", raw))

    def test_non_linux_manifest_and_reason(self) -> None:
        from unittest import mock

        with mock.patch.object(hwcapture.sys, "platform", "darwin"):
            manifest = hwcapture.collect_manifest(profile="test-macos")
        self.assertIsNone(manifest["cpu"]["model"])
        self.assertIsNone(manifest["memory"]["total_kib"])
        self.assertIsNone(manifest["load"]["avg1"])
        self.assertFalse(manifest["bench_ready"]["ready"])
        self.assertEqual(manifest["bench_ready"]["reason"], "unsupported platform")


if __name__ == "__main__":
    unittest.main()

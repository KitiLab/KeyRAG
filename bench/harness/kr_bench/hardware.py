"""硬件指纹采集桥接模块：调用 scripts/hwcapture.py 并记录测量来源。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def capture_hardware_manifest(
    repo_root: Path,
    out_path: Path,
    profile: str = "KR-HW-1",
) -> tuple[dict[str, Any], str]:
    """采集硬件指纹，返回 (manifest_dict, source)，仅在 KR_BENCH_TESTING=1 时允许伪造清单。"""
    testing_mode = os.environ.get("KR_BENCH_TESTING") == "1"
    fake_path = os.environ.get("KR_BENCH_FAKE_MANIFEST") if testing_mode else None
    if fake_path:
        manifest = json.loads(Path(fake_path).read_text(encoding="utf-8"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest, "fake"

    script = repo_root / "scripts" / "hwcapture.py"
    subprocess.run(
        [sys.executable, str(script), "--profile", profile, "--out", str(out_path)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = json.loads(out_path.read_text(encoding="utf-8"))
    source = "measured"
    if testing_mode and os.environ.get("KR_BENCH_FAKE_NOT_READY") == "1":
        manifest.setdefault("bench_ready", {})["ready"] = False
        out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        source = "fake"
    return manifest, source


def summarize_hardware(
    manifest: dict[str, Any],
    *,
    source: str = "measured",
    manifest_filename: str = "hw-manifest.json",
) -> dict[str, Any]:
    """从 kr-hw-manifest/1 提取 result.json 所需的 hardware 摘要字段。"""
    freq = manifest.get("frequency", {}) or {}
    govs = sorted(set((freq.get("governor_by_cpu") or {}).values()))
    gov_str = ",".join(str(g) for g in govs) if govs else None
    return {
        "profile": manifest.get("profile", "KR-HW-1"),
        "bench_ready": bool((manifest.get("bench_ready") or {}).get("ready", False)),
        "source": source,
        "manifest_file": manifest_filename,
        "turbo_enabled": freq.get("turbo_enabled"),
        "governor": gov_str,
    }

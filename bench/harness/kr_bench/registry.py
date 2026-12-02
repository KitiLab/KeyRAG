"""系统与数据集注册表发现逻辑。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def find_repo_root(start: Path | None = None) -> Path:
    """向上查找包含 bench/ 的仓库根目录（优先检查当前工作目录）。"""
    cwd = Path.cwd().resolve()
    if (cwd / "bench").is_dir() and (cwd / "SPEC.md").is_file():
        return cwd
    cur = (start or Path(__file__)).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "bench").is_dir() and (candidate / "SPEC.md").is_file():
            return candidate
    return cwd


def discover_systems(repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """扫描 bench/baselines/*/adapter.json，返回系统元信息映射。"""
    root = repo_root or find_repo_root()
    baselines_dir = root / "bench" / "baselines"
    systems: dict[str, dict[str, Any]] = {}
    if not baselines_dir.is_dir():
        return systems

    for entry in sorted(baselines_dir.iterdir()):
        manifest = entry / "adapter.json"
        if not entry.is_dir() or not manifest.is_file():
            continue
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for req in ("name", "command", "mode", "test_only", "description", "default_config"):
            if req not in data:
                raise ValueError(f"{manifest}: missing required field '{req}'")
        if data["mode"] not in ("in_process", "service"):
            raise ValueError(f"{manifest}: invalid mode '{data['mode']}'")
        data["_dir"] = str(entry.resolve())
        systems[data["name"]] = data
    return systems


def discover_datasets(repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """扫描 bench/datasets/*/dataset.json，返回数据集元信息映射。"""
    root = repo_root or find_repo_root()
    ds_dir = root / "bench" / "datasets"
    datasets: dict[str, dict[str, Any]] = {}
    if not ds_dir.is_dir():
        return datasets

    for entry in sorted(ds_dir.iterdir()):
        manifest = entry / "dataset.json"
        if not entry.is_dir() or not manifest.is_file():
            continue
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["_dir"] = str(entry.resolve())
        datasets[data["name"]] = data
    return datasets

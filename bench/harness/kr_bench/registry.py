"""系统与数据集注册表发现与严格 schema 校验逻辑。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ALLOWED_ADAPTER_KEYS = frozenset({
    "name",
    "command",
    "mode",
    "test_only",
    "needs_ground_truth",
    "description",
    "default_config",
    "env",
})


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


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def discover_systems(repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """扫描 bench/baselines/*/adapter.json，严格校验 schema 后返回系统元信息映射。"""
    root = repo_root or find_repo_root()
    baselines_dir = root / "bench" / "baselines"
    systems: dict[str, dict[str, Any]] = {}
    if not baselines_dir.is_dir():
        return systems

    for entry in sorted(baselines_dir.iterdir()):
        manifest = entry / "adapter.json"
        if not entry.is_dir() or not manifest.is_file():
            continue
        raw_bytes = manifest.read_bytes()
        data = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{manifest}: must be a JSON object")

        unknown = set(data.keys()) - ALLOWED_ADAPTER_KEYS
        if unknown:
            raise ValueError(f"{manifest}: unknown keys {sorted(unknown)}")

        for req in ("name", "command", "mode", "test_only", "description", "default_config"):
            if req not in data:
                raise ValueError(f"{manifest}: missing required field '{req}'")

        if not isinstance(data["name"], str) or data["name"] != entry.name:
            raise ValueError(f"{manifest}: name '{data.get('name')}' must equal directory '{entry.name}'")
        if not isinstance(data["command"], list) or not data["command"] or not all(isinstance(x, str) and x for x in data["command"]):
            raise ValueError(f"{manifest}: command must be a non-empty list of strings")
        if data["mode"] not in ("in_process", "service"):
            raise ValueError(f"{manifest}: invalid mode '{data['mode']}'")
        if not isinstance(data["test_only"], bool):
            raise ValueError(f"{manifest}: test_only must be bool")
        needs_gt = data.get("needs_ground_truth", False)
        if not isinstance(needs_gt, bool):
            raise ValueError(f"{manifest}: needs_ground_truth must be bool")
        if needs_gt and not data["test_only"]:
            raise ValueError(f"{manifest}: needs_ground_truth=true is allowed only when test_only=true")
        if not isinstance(data["description"], str):
            raise ValueError(f"{manifest}: description must be string")
        if not isinstance(data["default_config"], dict):
            raise ValueError(f"{manifest}: default_config must be object")
        env_cfg = data.get("env")
        if env_cfg is not None:
            if not isinstance(env_cfg, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env_cfg.items()):
                raise ValueError(f"{manifest}: env must be object mapping strings to strings")

        data["needs_ground_truth"] = needs_gt
        data["_dir"] = str(entry.resolve())
        data["_adapter_sha256"] = _sha256_bytes(raw_bytes)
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

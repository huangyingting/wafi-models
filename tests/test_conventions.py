"""Enforce repository conventions, config hygiene, and no committed weight binaries."""

from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {".safetensors", ".pt", ".pth", ".bin", ".onnx", ".npz", ".parquet"}


def test_configs_are_valid_yaml_with_required_keys() -> None:
    cfg_dir = ROOT / "configs"
    yamls = sorted(cfg_dir.glob("*.yaml"))
    assert len(yamls) >= 2
    for p in yamls:
        data = yaml.safe_load(p.read_text("utf-8"))
        assert isinstance(data, dict), f"{p.name} must be a YAML mapping"
        for req in ("model_family", "role", "version", "dataset_repo", "dataset_snapshot_id", "output_dir"):
            assert req in data, f"{p.name} missing required key `{req}`"


def test_no_large_model_binaries_outside_gitignored_checkpoints() -> None:
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in {".git", ".venv", "checkpoints", "__pycache__"} for part in rel.parts):
            continue
        assert p.suffix.lower() not in FORBIDDEN_SUFFIXES, f"Forbidden binary artifact in repo tree: {rel}"

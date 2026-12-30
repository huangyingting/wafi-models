"""Publish versioned SafeTensors model checkpoints to HuggingFace Model Hub."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional


def publish_model_hf(
    *,
    model_dir: Path,
    repo_id: str,
    private: bool = True,
    commit_message: str = "release: update WaFi model checkpoint",
    token: Optional[str] = None,
) -> Dict[str, Any]:
    from huggingface_hub import HfApi

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    eff_token = (token or os.environ.get("HF_TOKEN") or "").strip() or None
    api = HfApi(token=eff_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        ignore_patterns=["*.npz", "*.mined.jsonl", "__pycache__/*"],
    )
    return {
        "repo_id": repo_id,
        "private": private,
        "url": f"https://huggingface.co/{repo_id}",
        "model_dir": str(model_dir),
    }

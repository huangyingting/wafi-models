"""Dataset split loader supporting local Parquet shards and public HuggingFace Datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pyarrow.parquet as pq


def load_ml_split(
    *,
    data_dir: Optional[Path] = None,
    hf_repo: Optional[str] = None,
    split: str = "train",
    max_rows: int = 0,
) -> List[Dict[str, Any]]:
    """Load one ML split (`train`, `val`, `locked_holdout`, `eval_temporal`)."""
    rows: List[Dict[str, Any]] = []
    if data_dir is not None and data_dir.is_dir():
        for p in sorted(data_dir.glob(f"{split}-*.parquet")):
            rows.extend(pq.read_table(p).to_pylist())
    elif hf_repo:
        from datasets import load_dataset

        hf_split = "validation" if split == "val" else split
        ds = load_dataset(hf_repo, split=hf_split)
        rows = ds.to_list()
    else:
        raise FileNotFoundError(
            f"Neither local data_dir ({data_dir}) nor hf_repo ({hf_repo}) available for split {split!r}"
        )
    if max_rows > 0 and len(rows) > max_rows:
        return rows[:max_rows]
    return rows

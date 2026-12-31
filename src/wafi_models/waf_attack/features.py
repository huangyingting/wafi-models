"""Byte n-gram hashing and windowing shared by training, evaluation and the future Rust kernel."""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from wafi_models.common.normalize import extract_decoded_views, split_model_prefix


FNV_OFFSET = np.uint32(2166136261)
FNV_PRIME = np.uint32(16777619)


@dataclass(frozen=True)
class FeatureSpec:
    """Everything that decides how a value becomes hashed n-gram bags."""

    num_buckets: int = 65536
    min_ngram: int = 2
    max_ngram: int = 5
    lowercase: bool = True
    keep_prefix: bool = False
    decode: bool = True
    fold_space: bool = True
    single_pass_bytes: int = 128
    window_bytes: int = 128
    window_overlap: int = 64
    max_windows: int = 300

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "FeatureSpec":
        """Every setting must be given: a silent default would score a model on text it was not trained on."""
        if missing := [k for k in cls.__dataclass_fields__ if k not in cfg]:
            raise ValueError(f"feature settings missing from the config: {', '.join(missing)}")
        return cls(**{k: cfg[k] for k in cls.__dataclass_fields__})

    def to_config(self) -> Dict[str, Any]:
        return asdict(self)


_SPACES = re.compile(rb"[ \t\r\n\v\f]+")


def hash_ngrams(data: bytes, spec: FeatureSpec) -> np.ndarray:
    """FNV-1a (32-bit) bucket of every byte n-gram; ASCII-lowercased first when the spec asks for it."""
    if spec.lowercase:
        data = data.lower()
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.uint32)
    mask = np.uint32(spec.num_buckets - 1)
    out: List[np.ndarray] = []
    h = (FNV_OFFSET ^ arr) * FNV_PRIME
    for n in range(1, spec.max_ngram + 1):
        if n > 1:
            if len(arr) < n:
                break
            h = (h[:-1] ^ arr[n - 1 :]) * FNV_PRIME
        if n >= spec.min_ngram:
            out.append((h & mask).astype(np.int32))
    if not out or not len(out[0]):
        return np.zeros(1, dtype=np.int32)
    return np.concatenate(out)


def split_windows(body: bytes, spec: FeatureSpec) -> List[bytes]:
    """One bag for short values, otherwise overlapping windows; the last window always covers the tail.

    Small windows are a defence: words appended to a payload land in other windows and cannot dilute it.
    """
    if len(body) <= spec.single_pass_bytes:
        return [body]
    stride = max(32, spec.window_bytes - spec.window_overlap)
    starts = list(range(0, max(1, len(body) - spec.window_bytes), stride))
    starts.append(len(body) - spec.window_bytes)
    if len(starts) > spec.max_windows:
        starts = starts[: spec.max_windows - 1] + starts[-1:]
    return [body[s : s + spec.window_bytes] for s in starts]


def value_windows(model_input: str, spec: FeatureSpec) -> List[bytes]:
    """Decoded views of one `[SLOT:..] [METHOD:..] value` input, cut into the byte windows to be scored."""
    windows: List[bytes] = []
    for view in extract_decoded_views(model_input) if spec.decode else [model_input]:
        prefix, body = split_model_prefix(view)
        head = prefix.encode("ascii", "ignore") if spec.keep_prefix else b""
        data = body.encode("utf-8", "replace")
        if spec.fold_space:
            data = _SPACES.sub(b" ", data)
        windows.extend(head + w for w in split_windows(data, spec))
    return windows


def _bags_for_inputs(args: Tuple[Sequence[str], FeatureSpec]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    texts, spec = args
    bags: List[np.ndarray] = []
    per_text = np.zeros(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        ws = value_windows(t, spec)
        per_text[i] = len(ws)
        bags.extend(hash_ngrams(w, spec) for w in ws)
    lens = np.fromiter((len(b) for b in bags), dtype=np.int64, count=len(bags))
    return (np.concatenate(bags) if bags else np.zeros(0, np.int32)), lens, per_text


def featurize(
    texts: Sequence[str], spec: FeatureSpec, *, pool: ProcessPoolExecutor | None = None, chunk: int = 2000
) -> Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield `(flat_buckets, bag_lengths, bags_per_text)` for consecutive chunks of `texts`."""
    jobs = [(texts[i : i + chunk], spec) for i in range(0, len(texts), chunk)]
    if pool is None or len(jobs) < 2:
        yield from map(_bags_for_inputs, jobs)
    else:
        yield from pool.map(_bags_for_inputs, jobs)

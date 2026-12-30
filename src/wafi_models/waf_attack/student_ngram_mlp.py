"""Distilled <150 us pure-Rust-friendly Hashed Char N-gram (3-5) + 2-layer MLP Student."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset

from wafi_models.common.calibration import (
    calibrate_fpr_thresholds,
    fit_temperature_binary,
    sigmoid,
)
from wafi_models.common.data import load_ml_split
from wafi_models.common.metrics import evaluate_predictions


NUM_LANGS = 13
FNV_OFFSET = 2166136261
FNV_PRIME = 16777619


def extract_hashed_ngrams(
    text: str, num_buckets: int = 65536, max_bytes: int = 1024
) -> np.ndarray:
    """Deterministic FNV-1a 32-bit hashing of byte 3/4/5-grams (byte-exact with Rust kernel)."""
    b = text.encode("utf-8", "replace")[:max_bytes]
    n = len(b)
    mask = num_buckets - 1
    out: List[int] = []
    for i in range(n):
        h = FNV_OFFSET
        h = ((h ^ b[i]) * FNV_PRIME) & 0xFFFFFFFF
        if i + 1 < n:
            h = ((h ^ b[i + 1]) * FNV_PRIME) & 0xFFFFFFFF
        if i + 2 < n:
            h = ((h ^ b[i + 2]) * FNV_PRIME) & 0xFFFFFFFF
            out.append(h & mask)
            if i + 3 < n:
                h = ((h ^ b[i + 3]) * FNV_PRIME) & 0xFFFFFFFF
                out.append(h & mask)
                if i + 4 < n:
                    h = ((h ^ b[i + 4]) * FNV_PRIME) & 0xFFFFFFFF
                    out.append(h & mask)
    if not out:
        out.append(0)
    return np.array(out, dtype=np.int64)


def split_windows_model_input(
    text: str,
    max_bytes: int = 1024,
    overlap_bytes: int = 256,
    max_windows: int = 16,
) -> List[str]:
    """Split a long `SLOT|METHOD|value` input into bounded overlapping windows.

    Prevents large-payload dilution / tail-hiding (e.g., an exploit placed after
    4-8 KiB of benign prose) while keeping per-value work O(1) bounded.
    """
    raw = text.encode("utf-8", "replace")
    if len(raw) <= max_bytes:
        return [text]
    # Preserve `SLOT|METHOD|` prefix (first two `|` delimiters) on every window.
    p1 = text.find("|")
    p2 = text.find("|", p1 + 1) if p1 != -1 else -1
    if p2 != -1 and p2 < 64:
        prefix = text[: p2 + 1]
        body_bytes = text[p2 + 1 :].encode("utf-8", "replace")
    else:
        prefix = ""
        body_bytes = raw
    prefix_len = len(prefix.encode("utf-8"))
    win_body = max(64, max_bytes - prefix_len)
    stride = max(32, win_body - min(overlap_bytes, win_body // 2))
    windows: List[str] = []
    pos = 0
    while pos < len(body_bytes) and len(windows) < max_windows:
        chunk = body_bytes[pos : pos + win_body].decode("utf-8", "ignore")
        windows.append(prefix + chunk)
        if pos + win_body >= len(body_bytes):
            break
        pos += stride
    return windows or [text]


class HashedNgramDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        num_buckets: int,
        max_bytes: int = 1024,
        teacher_bin: Optional[np.ndarray] = None,
        teacher_lang: Optional[np.ndarray] = None,
    ) -> None:
        self.ngrams = [extract_hashed_ngrams(r["model_input"], num_buckets, max_bytes) for r in rows]
        self.labels = np.array([int(r["label"]) for r in rows], dtype=np.float32)
        self.weights = np.array([float(r.get("sample_weight", 1.0)) for r in rows], dtype=np.float32)
        self.lang_vecs = np.array(
            [[(int(r.get("lang_mask", 0)) >> b) & 1 for b in range(NUM_LANGS)] for r in rows],
            dtype=np.float32,
        )
        self.teacher_bin = teacher_bin
        self.teacher_lang = teacher_lang

    def __len__(self) -> int:
        return len(self.ngrams)

    def __getitem__(self, idx: int) -> Tuple[Any, ...]:
        tb = self.teacher_bin[idx] if self.teacher_bin is not None else np.zeros(2, dtype=np.float32)
        tl = self.teacher_lang[idx] if self.teacher_lang is not None else np.zeros(NUM_LANGS, dtype=np.float32)
        return self.ngrams[idx], self.labels[idx], self.weights[idx], self.lang_vecs[idx], tb, tl


def _collate_bags(batch: List[Tuple[Any, ...]]) -> Dict[str, torch.Tensor]:
    offsets = [0]
    flat: List[np.ndarray] = []
    for ng, *_ in batch:
        flat.append(ng)
        offsets.append(offsets[-1] + len(ng))
    offsets.pop()
    return {
        "indices": torch.from_numpy(np.concatenate(flat)),
        "offsets": torch.tensor(offsets, dtype=torch.long),
        "label": torch.tensor([x[1] for x in batch], dtype=torch.float32),
        "weight": torch.tensor([x[2] for x in batch], dtype=torch.float32),
        "lang_vec": torch.from_numpy(np.stack([x[3] for x in batch])),
        "t_bin": torch.from_numpy(np.stack([x[4] for x in batch])),
        "t_lang": torch.from_numpy(np.stack([x[5] for x in batch])),
    }


class WafiAttackStudent(nn.Module):
    def __init__(self, num_buckets: int = 65536, embed_dim: int = 48, hidden_dim: int = 64) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.emb = nn.EmbeddingBag(num_buckets, embed_dim, mode="sum")
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1 + NUM_LANGS)

    def forward(self, indices: torch.Tensor, offsets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled = F.normalize(self.emb(indices, offsets), p=2, dim=-1, eps=1e-6)
        out = self.fc2(F.silu(self.fc1(pooled)))
        return out[:, 0], out[:, 1:]


@torch.no_grad()
def score_student(
    model: WafiAttackStudent, ds: HashedNgramDataset, device: torch.device, batch_size: int = 512
) -> np.ndarray:
    model.eval()
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_bags)
    out: List[np.ndarray] = []
    for b in dl:
        lg, _ = model(b["indices"].to(device), b["offsets"].to(device))
        out.append(lg.cpu().numpy())
    return np.concatenate(out, axis=0)


def run_distill_student(cfg: Dict[str, Any], *, repo_root: Path) -> Dict[str, Any]:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_dir = (repo_root / cfg["local_data_dir"]).resolve() if cfg.get("local_data_dir") else None
    hf_repo = cfg.get("dataset_repo")
    data_dir = local_dir if (local_dir and local_dir.is_dir()) else None

    train_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="train")
    val_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="val")
    hold_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="locked_holdout")
    temp_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="eval_temporal")

    arch = cfg["architecture"]
    tr = cfg["training"]
    num_buckets = int(arch["num_buckets"])
    max_bytes = int(arch.get("max_bytes", 1024))
    embed_dim = int(arch["embed_dim"])
    hidden_dim = int(arch["hidden_dim"])

    t_bin = t_lang = None
    tl_cfg = cfg.get("teacher_logits_path")
    if tl_cfg:
        tl_path = (repo_root / tl_cfg).resolve()
        if tl_path.is_file():
            npz = np.load(tl_path)
            t_bin = npz["train_bin_logits"].astype(np.float32)
            t_lang = npz["train_lang_logits"].astype(np.float32)
            mp = tl_path.with_suffix(".mined.jsonl")
            if mp.is_file():
                train_rows = train_rows + [
                    json.loads(ln) for ln in mp.read_text("utf-8").splitlines() if ln.strip()
                ]

    train_ds = HashedNgramDataset(train_rows, num_buckets, max_bytes, t_bin, t_lang)
    val_ds = HashedNgramDataset(val_rows, num_buckets, max_bytes)
    hold_ds = HashedNgramDataset(hold_rows, num_buckets, max_bytes)
    temp_ds = HashedNgramDataset(temp_rows, num_buckets, max_bytes)

    model = WafiAttackStudent(num_buckets, embed_dim, hidden_dim).to(device)
    epochs = int(tr.get("epochs", 8))
    dl = DataLoader(train_ds, batch_size=int(tr.get("batch_size", 256)), shuffle=True, collate_fn=_collate_bags)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr.get("learning_rate", 4e-3)), weight_decay=float(tr.get("weight_decay", 1e-4)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(dl) * epochs)

    has_t = t_bin is not None
    alpha = float(tr.get("distill_alpha", 0.6))
    t_d = float(tr.get("distill_temp", 2.0))

    for ep in range(1, epochs + 1):
        model.train()
        rl = 0.0
        for b in dl:
            opt.zero_grad(set_to_none=True)
            bin_lg, lang_lg = model(b["indices"].to(device), b["offsets"].to(device))
            y = b["label"].to(device)
            w = b["weight"].to(device)
            lv = b["lang_vec"].to(device)
            bce = F.binary_cross_entropy_with_logits(bin_lg, y, reduction="none")
            pt = torch.exp(-bce).clamp(max=1.0 - 1e-6)
            hard_l = (((1.0 - pt) ** 1.5) * bce * w).mean() + 0.3 * F.binary_cross_entropy_with_logits(lang_lg, lv)
            if has_t:
                tb = b["t_bin"].to(device)
                tl = b["t_lang"].to(device)
                t_prob = torch.sigmoid((tb[:, 1] - tb[:, 0]) / t_d)
                soft_b = (F.binary_cross_entropy_with_logits(bin_lg / t_d, t_prob, reduction="none") * w).mean() * (t_d * t_d)
                soft_l = F.binary_cross_entropy_with_logits(lang_lg / t_d, torch.sigmoid(tl / t_d)) * (t_d * t_d)
                loss = (1.0 - alpha) * hard_l + alpha * (soft_b + 0.3 * soft_l)
            else:
                loss = hard_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            rl += float(loss.item())
        print(f"[student] epoch {ep}/{epochs} loss={rl / len(dl):.4f}", flush=True)

    val_lg = score_student(model, val_ds, device)
    cal_t = fit_temperature_binary(val_lg, val_ds.labels)
    val_p = sigmoid(val_lg / cal_t)
    thrs = calibrate_fpr_thresholds(val_p, val_ds.labels.astype(np.int32))

    hold_p = sigmoid(score_student(model, hold_ds, device) / cal_t)
    temp_p = sigmoid(score_student(model, temp_ds, device) / cal_t)

    cpu_model = model.cpu().eval()
    out_dir = (repo_root / cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "student_model.safetensors"
    save_file(
        {
            "emb.weight": cpu_model.emb.weight.detach().to(torch.float16).contiguous(),
            "fc1.weight": cpu_model.fc1.weight.detach().to(torch.float16).contiguous(),
            "fc1.bias": cpu_model.fc1.bias.detach().to(torch.float32).contiguous(),
            "fc2.weight": cpu_model.fc2.weight.detach().to(torch.float16).contiguous(),
            "fc2.bias": cpu_model.fc2.bias.detach().to(torch.float32).contiguous(),
        },
        str(st_path),
    )

    report = {
        "architecture": "wafi_hashed_ngram_mlp_v1",
        "dataset_snapshot_id": cfg.get("dataset_snapshot_id", "unknown"),
        "distilled_from_teacher": has_t,
        "hash_fn": "fnv1a_32",
        "ngram_range": [3, 5],
        "max_bytes": max_bytes,
        "num_buckets": num_buckets,
        "embed_dim": embed_dim,
        "hidden_dim": hidden_dim,
        "num_lang_heads": NUM_LANGS,
        "weights_file": st_path.name,
        "weights_mib": round(st_path.stat().st_size / (1 << 20), 2),
        "temperature": round(cal_t, 5),
        "thresholds": {k: round(v, 5) for k, v in thrs.items()},
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "val": evaluate_predictions("val", val_rows, val_p, thrs, include_error_samples=False),
        "locked_holdout": evaluate_predictions("locked_holdout", hold_rows, hold_p, thrs),
        "eval_temporal": evaluate_predictions("eval_temporal", temp_rows, temp_p, thrs),
    }
    (out_dir / "student_config.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    return report

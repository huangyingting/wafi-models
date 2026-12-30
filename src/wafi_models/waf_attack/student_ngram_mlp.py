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
    calibrate_per_surface_thresholds,
    fit_temperature_binary,
    sigmoid,
)
from wafi_models.common.data import load_ml_split
from wafi_models.common.metrics import evaluate_predictions
from wafi_models.common.normalize import extract_decoded_views, normalize_for_ml, split_model_prefix


NUM_LANGS = 13
FNV_OFFSET = 2166136261
FNV_PRIME = 16777619


def extract_hashed_ngrams(
    text: str,
    num_buckets: int = 65536,
    max_bytes: int = 1024,
    *,
    min_ngram: int = 3,
    max_ngram: int = 5,
) -> np.ndarray:
    """Deterministic FNV-1a 32-bit hashing of byte n-grams (byte-exact with Rust kernel).

    Supports both v1 (`min_ngram=3, max_ngram=5`) and v2 (`min_ngram=2, max_ngram=5`,
    capturing 2-byte attack operators like `--`, `/*`, `||`, `&&`, `${`, `{{`, `..`).
    """
    b = text.encode("utf-8", "replace")[:max_bytes]
    n = len(b)
    mask = num_buckets - 1
    out: List[int] = []
    for i in range(n):
        h = FNV_OFFSET
        h = ((h ^ b[i]) * FNV_PRIME) & 0xFFFFFFFF
        if i + 1 < n:
            h = ((h ^ b[i + 1]) * FNV_PRIME) & 0xFFFFFFFF
            if min_ngram <= 2 <= max_ngram:
                out.append(h & mask)
            if i + 2 < n:
                h = ((h ^ b[i + 2]) * FNV_PRIME) & 0xFFFFFFFF
                if min_ngram <= 3 <= max_ngram:
                    out.append(h & mask)
                if i + 3 < n:
                    h = ((h ^ b[i + 3]) * FNV_PRIME) & 0xFFFFFFFF
                    if min_ngram <= 4 <= max_ngram:
                        out.append(h & mask)
                    if i + 4 < n:
                        h = ((h ^ b[i + 4]) * FNV_PRIME) & 0xFFFFFFFF
                        if min_ngram <= 5 <= max_ngram:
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
    """Split a long `[SLOT:...] [METHOD:...] <val>` or `SLOT|METHOD|<val>` input into overlapping windows.

    Prevents large-payload dilution / tail-hiding (e.g., an exploit placed after
    4-8 KiB of benign prose) while keeping per-value work O(1) bounded.
    """
    raw = text.encode("utf-8", "replace")
    if len(raw) <= max_bytes:
        return [text]
    prefix, body = split_model_prefix(text)
    body_bytes = body.encode("utf-8", "replace")
    prefix_len = len(prefix.encode("utf-8"))
    win_body = max(64, max_bytes - prefix_len)
    stride = max(32, win_body - min(overlap_bytes, win_body // 2))
    windows: List[str] = []
    pos = 0
    last_end = 0
    while pos < len(body_bytes) and len(windows) < max_windows:
        end = min(len(body_bytes), pos + win_body)
        chunk = body_bytes[pos:end].decode("utf-8", "ignore")
        windows.append(prefix + chunk)
        last_end = end
        if end >= len(body_bytes):
            break
        pos += stride
    # Tail anchor: if body exceeds max_windows coverage, always include the final window
    # so attackers can never evade inspection by padding 8-16 KiB before a trailing exploit.
    if last_end < len(body_bytes):
        tail_chunk = body_bytes[-win_body:].decode("utf-8", "ignore")
        windows[-1] = prefix + tail_chunk
    return windows or [text]


class HashedNgramDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        num_buckets: int,
        max_bytes: int = 1024,
        teacher_bin: Optional[np.ndarray] = None,
        teacher_lang: Optional[np.ndarray] = None,
        *,
        min_ngram: int = 3,
        max_ngram: int = 5,
        decode_normalize: bool = False,
        train_window_align_bytes: int = 0,
    ) -> None:
        ngrams_list: List[np.ndarray] = []
        for idx, r in enumerate(rows):
            text = normalize_for_ml(r["model_input"]) if decode_normalize else r["model_input"]
            # Optional window-aligned cropping for long training strings so Student learns
            # the exact 256B focused window scale used at inference on 8 KiB payloads!
            if train_window_align_bytes > 0 and len(text.encode("utf-8", "replace")) > max(384, train_window_align_bytes):
                ws = split_windows_model_input(
                    text,
                    max_bytes=train_window_align_bytes,
                    overlap_bytes=min(96, train_window_align_bytes // 3),
                    max_windows=24,
                )
                # For wrapped attacks (`#wrap:`), pick the window carrying the embedded exploit
                # (head/mid/tail based on record id or last window); for long benign, deterministic slice.
                if int(r["label"]) == 1 and "#wrap:" in str(r.get("record_id") or ""):
                    # Score windows by syntax density so the cropped training window contains the payload!
                    def _syn(w: str) -> int:
                        _, b = split_model_prefix(w)
                        return sum(1 for c in b if c in "'\"<>;|`${}\\()=[]%?")
                    text = max(ws, key=_syn)
                else:
                    text = ws[idx % len(ws)]
            ngrams_list.append(
                extract_hashed_ngrams(
                    text,
                    num_buckets,
                    max_bytes,
                    min_ngram=min_ngram,
                    max_ngram=max_ngram,
                )
            )
        self.ngrams = ngrams_list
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
    def __init__(
        self,
        num_buckets: int = 65536,
        embed_dim: int = 48,
        hidden_dim: int = 64,
        *,
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.use_layer_norm = use_layer_norm
        self.emb = nn.EmbeddingBag(num_buckets, embed_dim, mode="sum")
        self.norm = nn.LayerNorm(embed_dim) if use_layer_norm else None
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1 + NUM_LANGS)

    def forward(self, indices: torch.Tensor, offsets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled = F.normalize(self.emb(indices, offsets), p=2, dim=-1, eps=1e-6)
        if self.norm is not None:
            pooled = self.norm(pooled)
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


@torch.no_grad()
def score_student_texts_windowed(
    model: WafiAttackStudent,
    texts: List[str],
    device: torch.device,
    *,
    num_buckets: int = 65536,
    max_bytes: int = 1024,
    overlap_bytes: int = 256,
    max_windows: int = 16,
    min_ngram: int = 3,
    max_ngram: int = 5,
    decode_normalize: bool = False,
    windowed: bool = True,
    focused_win_bytes: int = 256,
    batch_size: int = 1024,
) -> np.ndarray:
    """Score formatted model_inputs with decode-first subviews + multi-scale sliding windows (max pool).

    For short values (<= 384 bytes), runs a single pass (<100 us).
    For long values (> 384 bytes), slides focused `focused_win_bytes` (256B) overlapping
    windows so a 25-byte exploit buried inside 8 KiB of benign prose is never diluted
    by EmbeddingBag sum-pooling!
    """
    model.eval()
    expanded: List[str] = []
    spans: List[Tuple[int, int]] = []
    for t in texts:
        views = extract_decoded_views(t) if decode_normalize else [t]
        s0 = len(expanded)
        for v in views:
            if not windowed:
                expanded.append(v)
            else:
                v_len = len(v.encode("utf-8", "replace"))
                if v_len <= max(384, focused_win_bytes):
                    expanded.append(v)
                else:
                    # Slide focused 256B windows (capped at 48 windows -> covers >8 KiB cleanly)
                    ws = split_windows_model_input(
                        v,
                        max_bytes=focused_win_bytes,
                        overlap_bytes=min(96, focused_win_bytes // 3),
                        max_windows=max(max_windows, 48),
                    )
                    expanded.extend(ws)
        spans.append((s0, len(expanded)))
    raw_logits: List[np.ndarray] = []
    for i in range(0, len(expanded), batch_size):
        chunk = expanded[i : i + batch_size]
        ngs = [
            extract_hashed_ngrams(t, num_buckets, max_bytes, min_ngram=min_ngram, max_ngram=max_ngram)
            for t in chunk
        ]
        offs = [0]
        for ng in ngs[:-1]:
            offs.append(offs[-1] + len(ng))
        idx_t = torch.from_numpy(np.concatenate(ngs)).to(device)
        off_t = torch.tensor(offs, dtype=torch.long, device=device)
        lg, _ = model(idx_t, off_t)
        raw_logits.append(lg.cpu().numpy())
    flat = np.concatenate(raw_logits) if raw_logits else np.zeros(0, dtype=np.float32)
    return np.array([float(flat[a:b].max()) if b > a else -20.0 for a, b in spans], dtype=np.float32)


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
    overlap_bytes = int(arch.get("overlap_bytes", 256))
    max_windows = int(arch.get("max_windows", 16))
    embed_dim = int(arch["embed_dim"])
    hidden_dim = int(arch["hidden_dim"])
    ngram_range = list(arch.get("ngram_range", [3, 5]))
    min_ng, max_ng = int(ngram_range[0]), int(ngram_range[1])
    use_ln = bool(arch.get("use_layer_norm", False))
    decode_norm = bool(arch.get("decode_normalize", False))
    train_win_align = int(tr.get("train_window_align_bytes", 0))

    # Optional complementary residual & tail-language weighting (mirrors Teacher v3)
    res_cfg = cfg.get("residual_weighting") or {}
    if res_cfg.get("verdicts_path"):
        vp = (repo_root / res_cfg["verdicts_path"]).resolve()
        if vp.is_file():
            rdoc = json.loads(vp.read_text("utf-8"))
            missed_shas = set(rdoc.get("missed_attack_value_shas") or [])
            fp_shas = set(rdoc.get("fp_benign_value_shas") or [])
            m_atk = float(res_cfg.get("missed_attack_mult", 2.2))
            m_ben = float(res_cfg.get("fp_benign_mult", 2.5))
            for r in train_rows:
                vsha = str(r.get("value_sha256") or "")
                if int(r["label"]) == 1 and vsha in missed_shas:
                    r["sample_weight"] = float(r.get("sample_weight", 1.0)) * m_atk
                elif int(r["label"]) == 0 and vsha in fp_shas:
                    r["sample_weight"] = float(r.get("sample_weight", 1.0)) * m_ben
    tail_cfg = cfg.get("tail_lang_boost") or {}
    tail_langs = {str(x).lower() for x in (tail_cfg.get("langs") or [])}
    tail_mult = float(tail_cfg.get("multiplier", 1.0))
    if tail_langs and tail_mult > 1.0:
        for r in train_rows:
            if int(r["label"]) == 1 and any(str(lg).lower() in tail_langs for lg in (r.get("langs") or ())):
                r["sample_weight"] = float(r.get("sample_weight", 1.0)) * tail_mult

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
                with mp.open("r", encoding="utf-8", newline="\n") as mf:
                    train_rows = train_rows + [json.loads(ln) for ln in mf if ln.strip()]
            assert len(t_bin) == len(train_rows), (
                f"Teacher logits length {len(t_bin)} != train_rows {len(train_rows)}"
            )

    print(
        f"[student] rows={len(train_rows):,} buckets={num_buckets} dim={embed_dim}/{hidden_dim} "
        f"ngrams=[{min_ng},{max_ng}] ln={use_ln} decode_norm={decode_norm} win_align={train_win_align}",
        flush=True,
    )
    train_ds = HashedNgramDataset(
        train_rows, num_buckets, max_bytes, t_bin, t_lang,
        min_ngram=min_ng, max_ngram=max_ng, decode_normalize=decode_norm,
        train_window_align_bytes=train_win_align,
    )
    val_ds = HashedNgramDataset(
        val_rows, num_buckets, max_bytes,
        min_ngram=min_ng, max_ngram=max_ng, decode_normalize=decode_norm,
    )
    hold_ds = HashedNgramDataset(
        hold_rows, num_buckets, max_bytes,
        min_ngram=min_ng, max_ngram=max_ng, decode_normalize=decode_norm,
    )
    temp_ds = HashedNgramDataset(
        temp_rows, num_buckets, max_bytes,
        min_ngram=min_ng, max_ngram=max_ng, decode_normalize=decode_norm,
    )

    model = WafiAttackStudent(num_buckets, embed_dim, hidden_dim, use_layer_norm=use_ln).to(device)
    epochs = int(tr.get("epochs", 8))
    dl = DataLoader(train_ds, batch_size=int(tr.get("batch_size", 256)), shuffle=True, collate_fn=_collate_bags)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr.get("learning_rate", 4e-3)),
        weight_decay=float(tr.get("weight_decay", 1e-4)),
    )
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

    # Calibrate strictly on `val` using windowed inference (identical to serving path!)
    val_lg = score_student_texts_windowed(
        model, [r["model_input"] for r in val_rows], device,
        num_buckets=num_buckets, max_bytes=max_bytes, overlap_bytes=overlap_bytes, max_windows=max_windows,
        min_ngram=min_ng, max_ngram=max_ng, decode_normalize=decode_norm, windowed=True,
    )
    cal_t = fit_temperature_binary(val_lg, val_ds.labels)
    val_p = sigmoid(val_lg / cal_t)
    thrs = calibrate_fpr_thresholds(val_p, val_ds.labels.astype(np.int32))
    surf_thrs = calibrate_per_surface_thresholds(val_rows, val_p, val_ds.labels.astype(np.int32), thrs)

    hold_p = sigmoid(
        score_student_texts_windowed(
            model, [r["model_input"] for r in hold_rows], device,
            num_buckets=num_buckets, max_bytes=max_bytes, overlap_bytes=overlap_bytes, max_windows=max_windows,
            min_ngram=min_ng, max_ngram=max_ng, decode_normalize=decode_norm, windowed=True,
        )
        / cal_t
    )
    temp_p = sigmoid(
        score_student_texts_windowed(
            model, [r["model_input"] for r in temp_rows], device,
            num_buckets=num_buckets, max_bytes=max_bytes, overlap_bytes=overlap_bytes, max_windows=max_windows,
            min_ngram=min_ng, max_ngram=max_ng, decode_normalize=decode_norm, windowed=True,
        )
        / cal_t
    )

    # Save f16 SafeTensors + verify symmetric per-row int8 quantization parity!
    cpu_model = model.cpu().eval()
    out_dir = (repo_root / cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "student_model.safetensors"
    tensors: Dict[str, torch.Tensor] = {
        "emb.weight": cpu_model.emb.weight.detach().to(torch.float16).contiguous(),
        "fc1.weight": cpu_model.fc1.weight.detach().to(torch.float16).contiguous(),
        "fc1.bias": cpu_model.fc1.bias.detach().to(torch.float32).contiguous(),
        "fc2.weight": cpu_model.fc2.weight.detach().to(torch.float16).contiguous(),
        "fc2.bias": cpu_model.fc2.bias.detach().to(torch.float32).contiguous(),
    }
    if cpu_model.norm is not None:
        tensors["norm.weight"] = cpu_model.norm.weight.detach().to(torch.float32).contiguous()
        tensors["norm.bias"] = cpu_model.norm.bias.detach().to(torch.float32).contiguous()
    save_file(tensors, str(st_path))

    # Also save compact per-row symmetric int8 SafeTensors (~50% size) & measure holdout parity
    emb_w = cpu_model.emb.weight.detach().float()
    emb_scale = (emb_w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
    emb_q = torch.round(emb_w / emb_scale).clamp(-127, 127).to(torch.int8)
    st_i8_path = out_dir / "student_model_int8.safetensors"
    i8_tensors = dict(tensors)
    i8_tensors["emb.weight"] = emb_q.contiguous()
    i8_tensors["emb.scale"] = emb_scale.squeeze(1).to(torch.float16).contiguous()
    save_file(i8_tensors, str(st_i8_path))

    # Quick int8 dequantized parity check on locked_holdout
    q_model = WafiAttackStudent(num_buckets, embed_dim, hidden_dim, use_layer_norm=use_ln).to(device)
    q_sd = {k: v.float() for k, v in tensors.items()}
    q_sd["emb.weight"] = emb_q.float() * emb_scale.to(torch.float16).float()
    q_model.load_state_dict(q_sd)
    hold_p_i8 = sigmoid(
        score_student_texts_windowed(
            q_model, [r["model_input"] for r in hold_rows], device,
            num_buckets=num_buckets, max_bytes=max_bytes, overlap_bytes=overlap_bytes, max_windows=max_windows,
            min_ngram=min_ng, max_ngram=max_ng, decode_normalize=decode_norm, windowed=True,
        )
        / cal_t
    )
    i8_max_prob_delta = round(float(np.abs(hold_p - hold_p_i8).max()), 5)
    i8_mean_prob_delta = round(float(np.abs(hold_p - hold_p_i8).mean()), 6)

    report = {
        "architecture": "wafi_hashed_ngram_mlp_v2" if (use_ln or min_ng != 3 or decode_norm) else "wafi_hashed_ngram_mlp_v1",
        "dataset_snapshot_id": cfg.get("dataset_snapshot_id", "unknown"),
        "distilled_from_teacher": has_t,
        "decode_normalize": decode_norm,
        "hash_fn": "fnv1a_32",
        "ngram_range": [min_ng, max_ng],
        "max_bytes": max_bytes,
        "overlap_bytes": overlap_bytes,
        "max_windows": max_windows,
        "num_buckets": num_buckets,
        "embed_dim": embed_dim,
        "hidden_dim": hidden_dim,
        "use_layer_norm": use_ln,
        "num_lang_heads": NUM_LANGS,
        "weights_file": st_path.name,
        "weights_mib": round(st_path.stat().st_size / (1 << 20), 2),
        "weights_int8_file": st_i8_path.name,
        "weights_int8_mib": round(st_i8_path.stat().st_size / (1 << 20), 2),
        "int8_parity_holdout": {
            "max_prob_delta": i8_max_prob_delta,
            "mean_prob_delta": i8_mean_prob_delta,
        },
        "temperature": round(cal_t, 5),
        "thresholds": {k: round(v, 5) for k, v in thrs.items()},
        "per_surface_thresholds": surf_thrs,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "val": evaluate_predictions("val", val_rows, val_p, thrs, include_error_samples=False),
        "locked_holdout": evaluate_predictions("locked_holdout", hold_rows, hold_p, thrs),
        "eval_temporal": evaluate_predictions("eval_temporal", temp_rows, temp_p, thrs),
    }
    (out_dir / "student_config.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    return report

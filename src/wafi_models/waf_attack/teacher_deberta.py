"""DeBERTa-v3 multi-task Teacher trainer, Super-Hard Negative Miner & `wafi-classifier` exporter."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from wafi_models.common.calibration import (
    calibrate_fpr_thresholds,
    calibrate_per_surface_thresholds,
    fit_temperature_2class,
    softmax_pos_prob,
)
from wafi_models.common.data import load_ml_split
from wafi_models.common.metrics import evaluate_predictions
from wafi_models.common.normalize import extract_decoded_views, normalize_for_ml


NUM_SEMANTIC_LANGS = 13


class _ValueDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        tokenizer: Any,
        max_len: int = 256,
        *,
        decode_normalize: bool = False,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.decode_normalize = decode_normalize

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        text = normalize_for_ml(r["model_input"]) if self.decode_normalize else r["model_input"]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            return_attention_mask=True,
        )
        m = int(r.get("lang_mask", 0))
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": int(r["label"]),
            "weight": float(r.get("sample_weight", 1.0)),
            "lang_vec": [(m >> b) & 1 for b in range(NUM_SEMANTIC_LANGS)],
        }


def _collate(batch: List[Dict[str, Any]], pad_id: int) -> Dict[str, torch.Tensor]:
    max_l = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    attn = torch.zeros((len(batch), max_l), dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        ids[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
        attn[i, :n] = torch.tensor(x["attention_mask"], dtype=torch.long)
    return {
        "input_ids": ids,
        "attention_mask": attn,
        "label": torch.tensor([x["label"] for x in batch], dtype=torch.long),
        "weight": torch.tensor([x["weight"] for x in batch], dtype=torch.float32),
        "lang_vec": torch.tensor([x["lang_vec"] for x in batch], dtype=torch.float32),
    }


class MultiTaskDebertaTeacher(nn.Module):
    """Standard DeBERTa-v3 SequenceClassification + auxiliary 13-language head during training."""

    def __init__(self, base_clf: nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.base = base_clf
        self.lang_head = nn.Linear(hidden_size, NUM_SEMANTIC_LANGS)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        return out.logits, self.lang_head(out.hidden_states[-1][:, 0, :])


@torch.no_grad()
def predict_teacher_logits(
    model: MultiTaskDebertaTeacher,
    rows: List[Dict[str, Any]],
    tokenizer: Any,
    *,
    device: torch.device,
    max_len: int,
    batch_size: int,
    decode_normalize: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    dl = DataLoader(
        _ValueDataset(rows, tokenizer, max_len=max_len, decode_normalize=decode_normalize),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=lambda b: _collate(b, pad_id),
    )
    bin_list: List[np.ndarray] = []
    lang_list: List[np.ndarray] = []
    for batch in dl:
        lg, llg = model(
            batch["input_ids"].to(device, non_blocking=True),
            batch["attention_mask"].to(device, non_blocking=True),
        )
        bin_list.append(lg.float().cpu().numpy())
        lang_list.append(llg.float().cpu().numpy())
    return np.concatenate(bin_list, axis=0), np.concatenate(lang_list, axis=0)


def _iter_benign_values_zst(zst_path: Path, max_requests: int, max_vals: int, seen: set[str]) -> List[Dict[str, Any]]:
    """Standalone lightweight extractor over `train/benign_full.jsonl.zst` for Super-Hard Negative Mining."""
    import re

    anon_re = re.compile(r"\b[a-z]_[0-9a-f]{8,}\b")
    proc = subprocess.Popen(["zstd", "-dc", str(zst_path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    out: List[Dict[str, Any]] = []
    try:
        for idx, line in enumerate(proc.stdout):
            if idx >= max_requests or len(out) >= max_vals:
                break
            rec = json.loads(line)
            if rec.get("is_large_binary"):
                continue
            method = str(rec.get("method") or "GET").upper()
            uri = str(rec.get("uri") or "/")
            cands: List[Tuple[str, str]] = []
            path_part = uri.split("?", 1)[0]
            if path_part and path_part != "/":
                cands.append(("uri_path", path_part))
            if "?" in uri:
                for p in uri.split("?", 1)[1].split("&")[:32]:
                    v = p.split("=", 1)[1] if "=" in p else p
                    cands.append(("query", v))
            body = str(rec.get("body") or "")
            if body:
                cands.append(("raw_body", body[:1536]))
                if "=" in body and not body.lstrip().startswith(("{", "[", "<")):
                    for p in body.split("&")[:32]:
                        v = p.split("=", 1)[1] if "=" in p else p
                        cands.append(("body_arg", v))
            for k, v in rec.get("headers") or ():
                kl = k.lower()
                if kl == "cookie":
                    for cp in v.split(";")[:16]:
                        cv = cp.split("=", 1)[1].strip() if "=" in cp else cp.strip()
                        cands.append(("cookie", cv))
                elif kl in ("user-agent", "referer", "origin", "x-forwarded-for", "x-forwarded-host"):
                    cands.append(("header", v[:1024]))
            for surf, val in cands:
                if len(val) < 4 or len(val) > 2048:
                    continue
                clean_v = anon_re.sub("<ANON>", val).encode("utf-8", "replace").decode("utf-8")
                vsha = hashlib.sha256(clean_v.encode("utf-8")).hexdigest()
                if vsha in seen:
                    continue
                seen.add(vsha)
                out.append(
                    {
                        "model_input": f"[SLOT:{surf.upper()}] [METHOD:{method}] {clean_v}",
                        "label": 0,
                        "sample_weight": 2.5,
                        "lang_mask": 0,
                        "is_hard_benign": True,
                        "value": clean_v,
                        "value_sha256": vsha,
                    }
                )
                if len(out) >= max_vals:
                    break
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
    return out


def run_train_teacher(cfg: Dict[str, Any], *, repo_root: Path) -> Dict[str, Any]:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    local_dir = (repo_root / cfg["local_data_dir"]).resolve() if cfg.get("local_data_dir") else None
    hf_repo = cfg.get("dataset_repo")
    data_dir = local_dir if (local_dir and local_dir.is_dir()) else None

    train_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="train")
    val_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="val")
    hold_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="locked_holdout")
    temp_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="eval_temporal")

    base_model = str(cfg["base_model"])
    decode_norm = bool(cfg.get("decode_normalize", False))
    max_len = int(cfg.get("max_len", 256))
    batch_size = int(cfg.get("batch_size", 128))
    epochs = int(cfg.get("epochs", 3))
    lr = float(cfg.get("learning_rate", 3e-5))
    focal_gamma = float(cfg.get("focal_gamma", 1.5))
    label_smoothing = float(cfg.get("label_smoothing", 0.0))
    aux_w = float(cfg.get("aux_lang_weight", 0.30))

    # Optional complementary residual weighting (upweight `wafi-semantic` missed attacks & FPs!)
    res_cfg = cfg.get("residual_weighting") or {}
    res_boosted_atk = res_boosted_ben = 0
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
                    res_boosted_atk += 1
                elif int(r["label"]) == 0 and vsha in fp_shas:
                    r["sample_weight"] = float(r.get("sample_weight", 1.0)) * m_ben
                    res_boosted_ben += 1
            print(
                f"[teacher] residual weighting applied from {vp.name}: "
                f"boosted_attacks={res_boosted_atk:,} (x{m_atk}), boosted_benign={res_boosted_ben:,} (x{m_ben})",
                flush=True,
            )

    # Optional underrepresented tail-language boost (deser/ssrf/code/lookup/ldap/xpath/template/nosql)
    tail_cfg = cfg.get("tail_lang_boost") or {}
    tail_langs = {str(x).lower() for x in (tail_cfg.get("langs") or [])}
    tail_mult = float(tail_cfg.get("multiplier", 1.0))
    if tail_langs and tail_mult > 1.0:
        tb_n = 0
        for r in train_rows:
            if int(r["label"]) == 1 and any(str(lg).lower() in tail_langs for lg in (r.get("langs") or ())):
                r["sample_weight"] = float(r.get("sample_weight", 1.0)) * tail_mult
                tb_n += 1
        print(f"[teacher] tail-language boost x{tail_mult} applied to {tb_n:,} attack rows", flush=True)

    # Optional benign long-doc random slice augmentation (eliminates multi-window max FP inflation on 8 KiB benign!)
    chunk_ratio = float(cfg.get("benign_chunk_aug_ratio", 0.0))
    extra_aug_rows: List[Dict[str, Any]] = []
    if chunk_ratio > 0.0:
        rng_c = np.random.default_rng(20261231)
        long_ben = [r for r in train_rows if int(r["label"]) == 0 and len(str(r.get("value") or "")) >= 420]
        n_chunks = min(len(long_ben), max(0, int(len(train_rows) * chunk_ratio)))
        if n_chunks > 0:
            idxs = rng_c.choice(len(long_ben), size=n_chunks, replace=False)
            for idx in idxs:
                base = long_ben[int(idx)]
                val_s = str(base["value"])
                win_sz = int(rng_c.integers(180, min(420, len(val_s))))
                start_i = int(rng_c.integers(0, max(1, len(val_s) - win_sz)))
                sub_val = val_s[start_i : start_i + win_sz]
                surf_u = str(base.get("surface") or "body_arg").upper()
                meth_u = str(base.get("method") or "POST").upper()
                extra_aug_rows.append(
                    {
                        "model_input": f"[SLOT:{surf_u}] [METHOD:{meth_u}] {sub_val}",
                        "label": 0,
                        "sample_weight": float(base.get("sample_weight", 1.2)),
                        "lang_mask": 0,
                        "is_hard_benign": bool(base.get("is_hard_benign", False)),
                        "surface": str(base.get("surface") or "body_arg"),
                        "value": sub_val,
                        "value_sha256": hashlib.sha256(sub_val.encode("utf-8", "replace")).hexdigest(),
                    }
                )
            train_rows = train_rows + extra_aug_rows
            print(f"[teacher] added {len(extra_aug_rows):,} benign mid/tail slice rows for multi-window invariance", flush=True)

    print(
        f"[teacher] model={base_model} max_len={max_len} batch={batch_size} "
        f"epochs={epochs} decode_norm={decode_norm} ls={label_smoothing} train={len(train_rows):,}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    mcfg = AutoConfig.from_pretrained(
        base_model,
        num_labels=2,
        id2label={0: "BENIGN", 1: "ATTACK"},
        label2id={"BENIGN": 0, "ATTACK": 1},
    )
    # Force FP32 master weights (DeBERTa-v3 checkpoint is stored in fp16 which causes NaNs without GradScaler)
    base_clf = AutoModelForSequenceClassification.from_pretrained(
        base_model, config=mcfg, dtype=torch.float32
    )
    model = MultiTaskDebertaTeacher(base_clf, mcfg.hidden_size).to(device)
    pad_id = tokenizer.pad_token_id or 0

    def _train_loop(rows_in: List[Dict[str, Any]], n_epochs: int, loop_lr: float, tag: str) -> None:
        dl = DataLoader(
            _ValueDataset(rows_in, tokenizer, max_len=max_len, decode_normalize=decode_norm),
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=(device.type == "cuda"),
            collate_fn=lambda b: _collate(b, pad_id),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=loop_lr, weight_decay=float(cfg.get("weight_decay", 0.01)))
        sched = get_cosine_schedule_with_warmup(opt, int(len(dl) * n_epochs * 0.06), len(dl) * n_epochs)
        for ep in range(1, n_epochs + 1):
            model.train()
            rl = 0.0
            for step, batch in enumerate(dl, 1):
                ids = batch["input_ids"].to(device, non_blocking=True)
                attn = batch["attention_mask"].to(device, non_blocking=True)
                y = batch["label"].to(device, non_blocking=True)
                w = batch["weight"].to(device, non_blocking=True)
                lv = batch["lang_vec"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                logits, lang_logits = model(ids, attn)
                ce_raw = F.cross_entropy(logits.float(), y, reduction="none")
                pt = torch.exp(-ce_raw).clamp(max=1.0 - 1e-6)
                ce = (
                    F.cross_entropy(logits.float(), y, reduction="none", label_smoothing=label_smoothing)
                    if label_smoothing > 0.0
                    else ce_raw
                )
                loss = (((1.0 - pt) ** focal_gamma) * ce * w).mean() + aux_w * F.binary_cross_entropy_with_logits(
                    lang_logits.float(), lv
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at {tag} epoch {ep} step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                rl += float(loss.item())
                if step in (10, 50) or step % 200 == 0 or step == len(dl):
                    print(f"[{tag}] epoch {ep}/{n_epochs} step {step}/{len(dl)} loss={rl / step:.4f}", flush=True)

    _train_loop(train_rows, epochs, lr, "teacher")

    # Round-2 Super-Hard Negative Mining
    mine_cfg = cfg.get("hard_negative_mining") or {}
    mined_count = 0
    if mine_cfg.get("enabled") and mine_cfg.get("benign_zst"):
        bz = (repo_root / mine_cfg["benign_zst"]).resolve()
        if bz.is_file():
            seen = {r.get("value_sha256", "") for r in train_rows}
            cands = _iter_benign_values_zst(
                bz,
                int(mine_cfg.get("max_requests", 120000)),
                int(mine_cfg.get("max_candidates", 80000)),
                seen,
            )
            if cands:
                clg, _ = predict_teacher_logits(
                    model, cands, tokenizer, device=device, max_len=max_len,
                    batch_size=batch_size * 2, decode_normalize=decode_norm,
                )
                cpr = softmax_pos_prob(clg, 1.0)
                mined = [r for r, p in zip(cands, cpr) if p >= float(mine_cfg.get("score_threshold", 0.25))]
                mined_count = len(mined)
                print(f"[mine] found {mined_count:,} super-hard negatives out of {len(cands):,}", flush=True)
                if mined and int(mine_cfg.get("epochs", 1)) > 0:
                    rng = np.random.default_rng(20261230)
                    r_n = min(len(train_rows), max(mined_count * 4, 24000))
                    r2 = [train_rows[int(i)] for i in rng.choice(len(train_rows), size=r_n, replace=False)] + mined
                    _train_loop(r2, int(mine_cfg.get("epochs", 1)), lr * float(mine_cfg.get("lr_scale", 0.3)), "mine-r2")
                    train_rows = train_rows + mined

    # Val-only calibration (global + per-surface channel thresholds!)
    val_lg, _ = predict_teacher_logits(
        model, val_rows, tokenizer, device=device, max_len=max_len,
        batch_size=batch_size * 2, decode_normalize=decode_norm,
    )
    val_y = np.array([int(r["label"]) for r in val_rows], dtype=np.int32)
    cal_t = fit_temperature_2class(val_lg, val_y)
    val_p = softmax_pos_prob(val_lg, cal_t)
    thrs = calibrate_fpr_thresholds(val_p, val_y)
    surf_thrs = calibrate_per_surface_thresholds(val_rows, val_p, val_y, thrs)

    # Export soft logits for Student distillation
    exp_cfg = cfg.get("export") or {}
    if exp_cfg.get("teacher_logits_path"):
        lp = (repo_root / exp_cfg["teacher_logits_path"]).resolve()
        lp.parent.mkdir(parents=True, exist_ok=True)
        t_bin, t_lang = predict_teacher_logits(
            model, train_rows, tokenizer, device=device, max_len=max_len,
            batch_size=batch_size * 2, decode_normalize=decode_norm,
        )
        total_extra = len(extra_aug_rows) + mined_count
        np.savez_compressed(
            lp,
            train_bin_logits=t_bin,
            train_lang_logits=t_lang,
            temperature=np.array([cal_t], dtype=np.float32),
            mined_count=np.array([mined_count], dtype=np.int32),
            extra_count=np.array([total_extra], dtype=np.int32),
        )
        if total_extra > 0:
            lp.with_suffix(".mined.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=True) for r in train_rows[-total_extra:]) + "\n", "utf-8"
            )

    hold_lg, _ = predict_teacher_logits(
        model, hold_rows, tokenizer, device=device, max_len=max_len,
        batch_size=batch_size * 2, decode_normalize=decode_norm,
    )
    temp_lg, _ = predict_teacher_logits(
        model, temp_rows, tokenizer, device=device, max_len=max_len,
        batch_size=batch_size * 2, decode_normalize=decode_norm,
    )

    out_dir = (repo_root / cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.base.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    summary = {
        "model_family": cfg.get("model_family", "waf_attack"),
        "role": "teacher",
        "base_model": base_model,
        "dataset_snapshot_id": cfg.get("dataset_snapshot_id", "unknown"),
        "decode_normalize": decode_norm,
        "max_len": max_len,
        "label_smoothing": label_smoothing,
        "residual_boosted_attacks": res_boosted_atk,
        "residual_boosted_benign": res_boosted_ben,
        "benign_chunk_aug_rows": len(extra_aug_rows),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "mined_super_hard_negatives": mined_count,
        "temperature": round(cal_t, 5),
        "thresholds": {k: round(v, 5) for k, v in thrs.items()},
        "per_surface_thresholds": surf_thrs,
        "val": evaluate_predictions("val", val_rows, val_p, thrs, include_error_samples=False),
        "locked_holdout": evaluate_predictions("locked_holdout", hold_rows, softmax_pos_prob(hold_lg, cal_t), thrs),
        "eval_temporal": evaluate_predictions("eval_temporal", temp_rows, softmax_pos_prob(temp_lg, cal_t), thrs),
    }
    (out_dir / "wafi_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary


class TeacherScorer:
    """Scores inputs with every token covered: long values are split into overlapping token windows, never truncated."""

    def __init__(self, model_dir: Path, device: torch.device, *, overlap: int = 64, batch_tokens: int = 65536) -> None:
        cfg = json.loads((model_dir / "wafi_eval_summary.json").read_text("utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
        self.temperature = float(cfg["temperature"])
        self.max_len = int(cfg.get("max_len", 256))
        self.decode = bool(cfg.get("decode_normalize", False))
        self.device, self.overlap, self.batch_tokens = device, overlap, batch_tokens

    def _windows(self, texts: Sequence[str]) -> Tuple[List[List[int]], List[int]]:
        views, owners = [], []
        for i, t in enumerate(texts):
            for v in extract_decoded_views(t) if self.decode else [t]:
                views.append(v)
                owners.append(i)
        body, step = self.max_len - 2, self.max_len - 2 - self.overlap
        windows, window_owner = [], []
        for ids, owner in zip(self.tokenizer(views, add_special_tokens=False)["input_ids"], owners):
            starts = [0] if len(ids) <= body else [*range(0, len(ids) - body, step), len(ids) - body]
            for s in starts:
                windows.append([self.tokenizer.cls_token_id, *ids[s : s + body], self.tokenizer.sep_token_id])
                window_owner.append(owner)
        return windows, window_owner

    @torch.no_grad()
    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros(len(texts), dtype=np.float32)
        windows, owners = self._windows(texts)
        order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
        pos = 0
        while pos < len(order):
            n = 1
            while pos + n < len(order) and (n + 1) * len(windows[order[pos + n]]) <= self.batch_tokens:
                n += 1
            batch = order[pos : pos + n]
            width = len(windows[batch[-1]])
            ids = torch.full((n, width), self.tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((n, width), dtype=torch.long)
            for row, i in enumerate(batch):
                ids[row, : len(windows[i])] = torch.tensor(windows[i])
                mask[row, : len(windows[i])] = 1
            logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits
            np.maximum.at(out, [owners[i] for i in batch], softmax_pos_prob(logits.float().cpu().numpy(), self.temperature))
            pos += n
        return out

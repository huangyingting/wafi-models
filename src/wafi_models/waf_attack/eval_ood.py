"""Zero-shot Track A OOD HTTP request-level evaluation for Teacher & Student."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors.torch import load_file

from wafi_models.common.calibration import sigmoid, softmax_pos_prob
from wafi_models.waf_attack.student_ngram_mlp import (
    WafiAttackStudent,
    extract_hashed_ngrams,
    split_windows_model_input,
)


DROPPED_SHORTCUT_HEADERS = frozenset(
    (
        "host",
        "connection",
        "content-length",
        "accept-encoding",
        "sec-ch-ua",
        "sec-ch-ua-mobile",
        "sec-ch-ua-platform",
    )
)


def _import_wafi_datasets(datasets_repo: Optional[Path]) -> Any:
    if datasets_repo is not None:
        src = (datasets_repo / "src").resolve()
        if src.is_dir() and str(src) not in sys.path:
            sys.path.insert(0, str(src))
    from wafi_datasets.core.http_wire import normalize_http_bytes, strip_anon_tokens
    from wafi_datasets.core.registry import load_registry
    from wafi_datasets.pipeline.ml_export import _clean_utf8, extract_http_values, format_model_input
    from wafi_datasets.pipeline.replay import _load_suite_cases, load_baseline_config

    return (
        normalize_http_bytes,
        strip_anon_tokens,
        load_registry,
        _clean_utf8,
        extract_http_values,
        format_model_input,
        _load_suite_cases,
        load_baseline_config,
    )


def _score_request_max(
    cases: Sequence[Tuple[str, str, bytes]],
    req_to_inputs_fn: Callable[[bytes], List[str]],
    score_batch_fn: Callable[[List[str]], np.ndarray],
    *,
    thr_01: float,
    thr_05: float,
) -> Dict[str, Any]:
    all_texts: List[str] = []
    req_spans: List[Tuple[str, int, int]] = []
    for _cid, lbl, raw in cases:
        inps = req_to_inputs_fn(raw)
        st = len(all_texts)
        all_texts.extend(inps)
        req_spans.append((lbl, st, len(all_texts)))

    probs = score_batch_fn(all_texts) if all_texts else np.zeros(0, dtype=np.float32)

    atk_tot = atk_01 = atk_05 = 0
    ben_tot = ben_01 = ben_05 = 0
    for lbl, st, ed in req_spans:
        p = float(probs[st:ed].max()) if ed > st else 0.0
        if lbl == "attack":
            atk_tot += 1
            if p >= thr_01:
                atk_01 += 1
            if p >= thr_05:
                atk_05 += 1
        else:
            ben_tot += 1
            if p >= thr_01:
                ben_01 += 1
            if p >= thr_05:
                ben_05 += 1

    return {
        "attacks": atk_tot,
        "benign": ben_tot,
        "tpr_at_0.1pct_val_fpr": round(atk_01 * 100.0 / max(1, atk_tot), 2),
        "fpr_at_0.1pct_val_fpr": round(ben_01 * 100.0 / max(1, ben_tot), 2) if ben_tot else 0.0,
        "tpr_at_0.5pct_val_fpr": round(atk_05 * 100.0 / max(1, atk_tot), 2),
        "fpr_at_0.5pct_val_fpr": round(ben_05 * 100.0 / max(1, ben_tot), 2) if ben_tot else 0.0,
    }


def run_eval_ood(
    *,
    student_dir: Optional[Path] = None,
    teacher_dir: Optional[Path] = None,
    datasets_repo: Optional[Path] = None,
    raw_root: Optional[Path] = None,
    suites: Sequence[str] = ("wafi_cve_pocs", "httpparams", "blazehttp", "eval_temporal_cves"),
    full: bool = False,
    windowed_student: bool = True,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    (
        normalize_http_bytes,
        strip_anon_tokens,
        load_registry,
        _clean_utf8,
        extract_http_values,
        format_model_input,
        _load_suite_cases,
        load_baseline_config,
    ) = _import_wafi_datasets(datasets_repo)

    cfg = load_registry(repo_root=datasets_repo, raw_root_override=raw_root)
    base_cfg, _ = load_baseline_config(cfg.repo_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    def _req_to_inputs(raw_http: bytes) -> List[str]:
        parsed, err = normalize_http_bytes(raw_http)
        if err or parsed is None:
            return []
        out: List[str] = []
        for surf, key, val in extract_http_values(parsed, set(DROPPED_SHORTCUT_HEADERS)):
            if len(val) < 2 or len(val) > 16384:
                continue
            cv = _clean_utf8(strip_anon_tokens(val))
            out.append(format_model_input(surf, parsed["method"], key, cv, include_param_key=False))
        return out

    loaded_suites = {
        s: _load_suite_cases(cfg, s, base_cfg["suites"][s], full=full)[0]
        for s in suites
    }
    results: Dict[str, Any] = {}

    if student_dir and (student_dir / "student_config.json").is_file():
        scfg = json.loads((student_dir / "student_config.json").read_text("utf-8"))
        st_model = WafiAttackStudent(scfg["num_buckets"], scfg["embed_dim"], scfg["hidden_dim"]).to(device)
        sd = load_file(str(student_dir / scfg["weights_file"]))
        st_model.load_state_dict({k: v.float() for k, v in sd.items()})
        st_model.eval()
        cal_t = float(scfg["temperature"])
        max_bytes = int(scfg.get("max_bytes", 1024))
        thr_01 = float(scfg.get("threshold_fpr_0.1pct") or scfg["thresholds"]["fpr_0.1pct"])
        thr_05 = float(scfg.get("threshold_fpr_0.5pct") or scfg["thresholds"]["fpr_0.5pct"])

        @torch.no_grad()
        def _st_score(texts: List[str]) -> np.ndarray:
            expanded: List[str] = []
            spans: List[Tuple[int, int]] = []
            for t in texts:
                ws = split_windows_model_input(t, max_bytes=max_bytes) if windowed_student else [t]
                s0 = len(expanded)
                expanded.extend(ws)
                spans.append((s0, len(expanded)))
            raw_probs: List[np.ndarray] = []
            bs = 1024
            for i in range(0, len(expanded), bs):
                chunk = expanded[i : i + bs]
                ngs = [extract_hashed_ngrams(t, scfg["num_buckets"], max_bytes) for t in chunk]
                offs = [0]
                for ng in ngs[:-1]:
                    offs.append(offs[-1] + len(ng))
                idx_t = torch.from_numpy(np.concatenate(ngs)).to(device)
                off_t = torch.tensor(offs, dtype=torch.long, device=device)
                lg, _ = st_model(idx_t, off_t)
                raw_probs.append(sigmoid(lg.cpu().numpy() / cal_t))
            flat = np.concatenate(raw_probs) if raw_probs else np.zeros(0, dtype=np.float32)
            return np.array([float(flat[a:b].max()) if b > a else 0.0 for a, b in spans], dtype=np.float32)

        results["student"] = {}
        for s, cases in loaded_suites.items():
            t0 = time.monotonic()
            m = _score_request_max(cases, _req_to_inputs, _st_score, thr_01=thr_01, thr_05=thr_05)
            m["elapsed_sec"] = round(time.monotonic() - t0, 2)
            results["student"][s] = m
            print(f"[OOD student] {s:20}: {m}", flush=True)

    if teacher_dir and (teacher_dir / "wafi_eval_summary.json").is_file():
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tcfg = json.loads((teacher_dir / "wafi_eval_summary.json").read_text("utf-8"))
        tok = AutoTokenizer.from_pretrained(teacher_dir, use_fast=True)
        tmod = AutoModelForSequenceClassification.from_pretrained(
            teacher_dir, dtype=torch.float32
        ).to(device).eval()
        cal_t = float(tcfg["temperature"])
        thr_01 = float(tcfg.get("threshold_fpr_0.1pct") or tcfg["thresholds"]["fpr_0.1pct"])
        thr_05 = float(tcfg.get("threshold_fpr_0.5pct") or tcfg["thresholds"]["fpr_0.5pct"])

        @torch.no_grad()
        def _t_score(texts: List[str]) -> np.ndarray:
            probs_out: List[np.ndarray] = []
            bs = 256
            for i in range(0, len(texts), bs):
                enc = tok(
                    texts[i : i + bs],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(device)
                lg = tmod(**enc).logits.float().cpu().numpy()
                probs_out.append(softmax_pos_prob(lg, cal_t))
            return np.concatenate(probs_out) if probs_out else np.zeros(0, dtype=np.float32)

        results["teacher"] = {}
        for s, cases in loaded_suites.items():
            t0 = time.monotonic()
            m = _score_request_max(cases, _req_to_inputs, _t_score, thr_01=thr_01, thr_05=thr_05)
            m["elapsed_sec"] = round(time.monotonic() - t0, 2)
            results["teacher"][s] = m
            print(f"[OOD teacher] {s:20}: {m}", flush=True)

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    return results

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
from wafi_models.common.normalize import extract_decoded_views
from wafi_models.waf_attack.student_ngram_mlp import (
    WafiAttackStudent,
    score_student_texts_windowed,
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
    req_to_inputs_fn: Callable[[bytes], List[Tuple[str, str]]],
    score_batch_fn: Callable[[List[str]], np.ndarray],
    *,
    thr_01: float,
    thr_05: float,
    per_surface_thrs: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[Dict[str, Any], np.ndarray, List[Tuple[str, int, int]], List[str], List[str]]:
    all_texts: List[str] = []
    all_surfs: List[str] = []
    req_spans: List[Tuple[str, int, int]] = []
    for _cid, lbl, raw in cases:
        inps = req_to_inputs_fn(raw)
        st = len(all_texts)
        for surf, txt in inps:
            all_surfs.append(surf)
            all_texts.append(txt)
        req_spans.append((lbl, st, len(all_texts)))

    probs = score_batch_fn(all_texts) if all_texts else np.zeros(0, dtype=np.float32)

    atk_tot = atk_01 = atk_05 = 0
    ben_tot = ben_01 = ben_05 = 0
    atk_s01 = ben_s01 = 0
    for lbl, st, ed in req_spans:
        p = float(probs[st:ed].max()) if ed > st else 0.0
        s_hit_01 = False
        if per_surface_thrs and ed > st:
            for k in range(st, ed):
                sthr = float(per_surface_thrs.get(all_surfs[k], {}).get("fpr_0.1pct", thr_01))
                if probs[k] >= sthr:
                    s_hit_01 = True
                    break
        if lbl == "attack":
            atk_tot += 1
            if p >= thr_01:
                atk_01 += 1
            if p >= thr_05:
                atk_05 += 1
            if s_hit_01:
                atk_s01 += 1
        else:
            ben_tot += 1
            if p >= thr_01:
                ben_01 += 1
            if p >= thr_05:
                ben_05 += 1
            if s_hit_01:
                ben_s01 += 1

    res: Dict[str, Any] = {
        "attacks": atk_tot,
        "benign": ben_tot,
        "tpr_at_0.1pct_val_fpr": round(atk_01 * 100.0 / max(1, atk_tot), 2),
        "fpr_at_0.1pct_val_fpr": round(ben_01 * 100.0 / max(1, ben_tot), 2) if ben_tot else 0.0,
        "tpr_at_0.5pct_val_fpr": round(atk_05 * 100.0 / max(1, atk_tot), 2),
        "fpr_at_0.5pct_val_fpr": round(ben_05 * 100.0 / max(1, ben_tot), 2) if ben_tot else 0.0,
    }
    if per_surface_thrs:
        res["per_surface_tpr_at_0.1pct"] = round(atk_s01 * 100.0 / max(1, atk_tot), 2)
        res["per_surface_fpr_at_0.1pct"] = round(ben_s01 * 100.0 / max(1, ben_tot), 2) if ben_tot else 0.0
    return res, probs, req_spans, all_texts, all_surfs


def _simulate_cascade(
    req_spans: List[Tuple[str, int, int]],
    st_probs: np.ndarray,
    t_probs: np.ndarray,
    *,
    st_low: float,
    st_high: float,
    t_thr: float,
) -> Dict[str, Any]:
    """Simulate real Stage-2a (Student) -> Stage-2b (Teacher on gray zone [st_low, st_high)) cascade."""
    atk_tot = atk_hit = ben_tot = ben_hit = 0
    esc_reqs = 0
    esc_vals = 0
    tot_vals = len(st_probs)
    for lbl, st, ed in req_spans:
        blocked = False
        req_esc = False
        for k in range(st, ed):
            sp = float(st_probs[k])
            if sp >= st_high:
                blocked = True
                break
            if sp >= st_low:
                req_esc = True
                esc_vals += 1
                if float(t_probs[k]) >= t_thr:
                    blocked = True
                    break
        if req_esc:
            esc_reqs += 1
        if lbl == "attack":
            atk_tot += 1
            if blocked:
                atk_hit += 1
        else:
            ben_tot += 1
            if blocked:
                ben_hit += 1
    return {
        "gray_zone": [round(st_low, 4), round(st_high, 4)],
        "teacher_threshold": round(t_thr, 5),
        "tpr_pct": round(atk_hit * 100.0 / max(1, atk_tot), 2),
        "fpr_pct": round(ben_hit * 100.0 / max(1, ben_tot), 2) if ben_tot else 0.0,
        "escalated_requests_pct": round(esc_reqs * 100.0 / max(1, len(req_spans)), 2),
        "escalated_values_pct": round(esc_vals * 100.0 / max(1, tot_vals), 2),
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

    def _req_to_inputs(raw_http: bytes) -> List[Tuple[str, str]]:
        parsed, err = normalize_http_bytes(raw_http)
        if err or parsed is None:
            return []
        out: List[Tuple[str, str]] = []
        for surf, key, val in extract_http_values(parsed, set(DROPPED_SHORTCUT_HEADERS)):
            if len(val) < 2 or len(val) > 16384:
                continue
            cv = _clean_utf8(strip_anon_tokens(val))
            out.append((surf, format_model_input(surf, parsed["method"], key, cv, include_param_key=False)))
        return out

    loaded_suites = {
        s: _load_suite_cases(cfg, s, base_cfg["suites"][s], full=full)[0]
        for s in suites
    }
    results: Dict[str, Any] = {}
    st_cache: Dict[str, Tuple[np.ndarray, List[Tuple[str, int, int]], Dict[str, Any]]] = {}
    t_cache: Dict[str, Tuple[np.ndarray, Dict[str, Any]]] = {}

    if student_dir and (student_dir / "student_config.json").is_file():
        scfg = json.loads((student_dir / "student_config.json").read_text("utf-8"))
        use_ln = bool(scfg.get("use_layer_norm", False))
        st_model = WafiAttackStudent(
            scfg["num_buckets"], scfg["embed_dim"], scfg["hidden_dim"], use_layer_norm=use_ln
        ).to(device)
        sd = load_file(str(student_dir / scfg["weights_file"]))
        st_model.load_state_dict({k: v.float() for k, v in sd.items()})
        st_model.eval()
        cal_t = float(scfg["temperature"])
        max_bytes = int(scfg.get("max_bytes", 1024))
        overlap_bytes = int(scfg.get("overlap_bytes", 256))
        max_windows = int(scfg.get("max_windows", 16))
        ng_range = scfg.get("ngram_range", [3, 5])
        min_ng, max_ng = int(ng_range[0]), int(ng_range[1])
        decode_norm = bool(scfg.get("decode_normalize", False))
        thr_01 = float(scfg.get("threshold_fpr_0.1pct") or scfg["thresholds"]["fpr_0.1pct"])
        thr_05 = float(scfg.get("threshold_fpr_0.5pct") or scfg["thresholds"]["fpr_0.5pct"])
        surf_thrs = scfg.get("per_surface_thresholds")

        @torch.no_grad()
        def _st_score(texts: List[str]) -> np.ndarray:
            lg = score_student_texts_windowed(
                st_model, texts, device,
                num_buckets=scfg["num_buckets"], max_bytes=max_bytes,
                overlap_bytes=overlap_bytes, max_windows=max_windows,
                min_ngram=min_ng, max_ngram=max_ng,
                decode_normalize=decode_norm, windowed=windowed_student,
            )
            return sigmoid(lg / cal_t)

        results["student"] = {}
        for s, cases in loaded_suites.items():
            t0 = time.monotonic()
            m, probs, spans, _, _ = _score_request_max(
                cases, _req_to_inputs, _st_score,
                thr_01=thr_01, thr_05=thr_05, per_surface_thrs=surf_thrs,
            )
            m["elapsed_sec"] = round(time.monotonic() - t0, 2)
            results["student"][s] = m
            st_cache[s] = (probs, spans, scfg)
            print(f"[OOD student] {s:20}: {m}", flush=True)

    if teacher_dir and (teacher_dir / "wafi_eval_summary.json").is_file():
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tcfg = json.loads((teacher_dir / "wafi_eval_summary.json").read_text("utf-8"))
        tok = AutoTokenizer.from_pretrained(teacher_dir, use_fast=True)
        tmod = AutoModelForSequenceClassification.from_pretrained(
            teacher_dir, dtype=torch.float32
        ).to(device).eval()
        cal_t = float(tcfg["temperature"])
        t_max_len = int(tcfg.get("max_len", 256))
        decode_norm = bool(tcfg.get("decode_normalize", False))
        thr_01 = float(tcfg.get("threshold_fpr_0.1pct") or tcfg["thresholds"]["fpr_0.1pct"])
        thr_05 = float(tcfg.get("threshold_fpr_0.5pct") or tcfg["thresholds"]["fpr_0.5pct"])
        surf_thrs = tcfg.get("per_surface_thresholds")

        @torch.no_grad()
        def _t_score(texts: List[str]) -> np.ndarray:
            expanded: List[str] = []
            spans: List[Tuple[int, int]] = []
            win_chars = max(512, t_max_len * 3)
            for t in texts:
                views = extract_decoded_views(t) if decode_norm else [t]
                s0 = len(expanded)
                for v in views:
                    ws = split_windows_model_input(v, max_bytes=win_chars, overlap_bytes=256, max_windows=8)
                    expanded.extend(ws)
                spans.append((s0, len(expanded)))
            probs_out: List[np.ndarray] = []
            bs = 256
            for i in range(0, len(expanded), bs):
                enc = tok(
                    expanded[i : i + bs],
                    padding=True,
                    truncation=True,
                    max_length=t_max_len,
                    return_tensors="pt",
                ).to(device)
                lg = tmod(**enc).logits.float().cpu().numpy()
                probs_out.append(softmax_pos_prob(lg, cal_t))
            flat = np.concatenate(probs_out) if probs_out else np.zeros(0, dtype=np.float32)
            return np.array([float(flat[a:b].max()) if b > a else 0.0 for a, b in spans], dtype=np.float32)

        results["teacher"] = {}
        for s, cases in loaded_suites.items():
            t0 = time.monotonic()
            m, probs, _, _, _ = _score_request_max(
                cases, _req_to_inputs, _t_score,
                thr_01=thr_01, thr_05=thr_05, per_surface_thrs=surf_thrs,
            )
            m["elapsed_sec"] = round(time.monotonic() - t0, 2)
            results["teacher"][s] = m
            t_cache[s] = (probs, tcfg)
            print(f"[OOD teacher] {s:20}: {m}", flush=True)

    # Real Two-Tier Cascade evaluation whenever both Student and Teacher were scored!
    if st_cache and t_cache:
        results["cascade_strict"] = {}
        results["cascade_balanced"] = {}
        for s in suites:
            if s not in st_cache or s not in t_cache:
                continue
            sp, spans, scfg = st_cache[s]
            tp, tcfg = t_cache[s]
            st_10 = float(scfg["thresholds"]["fpr_1.0pct"])
            st_05 = float(scfg["thresholds"]["fpr_0.5pct"])
            st_01 = float(scfg["thresholds"]["fpr_0.1pct"])
            t_01 = float(tcfg.get("threshold_fpr_0.1pct") or tcfg["thresholds"]["fpr_0.1pct"])
            t_05 = float(tcfg.get("threshold_fpr_0.5pct") or tcfg["thresholds"]["fpr_0.5pct"])
            # Strict cascade: fast-pass < st_05, fast-block >= max(0.95, st_01), gray-zone -> Teacher @ 0.1%
            cs = _simulate_cascade(spans, sp, tp, st_low=st_05, st_high=max(0.92, st_01), t_thr=t_01)
            # Balanced cascade: fast-pass < st_10, fast-block >= max(0.90, st_01), gray-zone -> Teacher @ 0.5%
            cb = _simulate_cascade(spans, sp, tp, st_low=st_10, st_high=max(0.90, st_01), t_thr=t_05)
            results["cascade_strict"][s] = cs
            results["cascade_balanced"][s] = cb
            print(f"[OOD cascade-strict] {s:14}: {cs}", flush=True)

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    return results

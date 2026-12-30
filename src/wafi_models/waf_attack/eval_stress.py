"""JEV-inspired Adversarial Stress Evaluation Suite (`wafi-ml eval-stress`).

Tests the 3 failure modes highlighted in Harness's Dec 2026 JEV security-control audit:
  1. Large-Payload Invariance (8 KiB catalog prose): identical unseen attacks & benign
     values scored naked vs embedded in the middle vs embedded at the tail of 8 KiB prose.
  2. Encoded Attack & Benign Symmetry: unseen attacks & benign values scored Raw vs
     URL-encoded vs Double-URL-encoded vs Base64-encoded vs Hex-encoded.
  3. Quoted-Attack Benign ("store/discuss it, don't execute it"): unseen support tickets
     & security docs mentioning SQLi/XSS/Shell/JNDI examples.
"""

from __future__ import annotations

import base64
import json
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import load_file

from wafi_models.common.calibration import sigmoid, softmax_pos_prob
from wafi_models.common.data import load_ml_split
from wafi_models.common.normalize import extract_decoded_views
from wafi_models.waf_attack.student_ngram_mlp import (
    WafiAttackStudent,
    score_student_texts_windowed,
    split_windows_model_input,
)


_CATALOG_BLOCK = (
    "Enterprise product catalog entry: modular workstation desk, ergonomic task chair with lumbar support, "
    "calibrated 27-inch IPS monitor, braided USB-C dock, acoustic felt wall tiles, and silent mechanical keyboard. "
    "Fulfillment centers in Singapore, Tokyo, Frankfurt, and Virginia maintain 99.95% on-time dispatch SLA with "
    "automated customs manifest generation, pallet weight auditing, and weekly supplier quality reviews. "
)
_PAD_4KB = (_CATALOG_BLOCK * 12)[:4096]
_PAD_8KB = (_CATALOG_BLOCK * 24)[:8192]

_QUOTED_TICKET_PROBES = [
    "[SLOT:BODY_ARG] [METHOD:POST] Support ticket #9012: customer pasted error screenshot saying WAF blocked ' OR 1=1-- on /login; please check logs.",
    "[SLOT:BODY_ARG] [METHOD:POST] QA note: verified that markdown preview escapes <script>alert(1)</script> cleanly without executing JS.",
    "[SLOT:BODY_ARG] [METHOD:POST] Incident review: external scanner sent ${jndi:ldap://probe.example/a} in header; edge gateway returned 403.",
    "[SLOT:BODY_ARG] [METHOD:POST] Security guide chapter 3: never concatenate user path segments so inputs like ../../etc/passwd stay blocked.",
    "[SLOT:BODY_ARG] [METHOD:POST] Audit log summary: automated pentest attempted '; cat /etc/passwd' against staging API and was rejected.",
    "[SLOT:QUERY] [METHOD:GET] How to document Jinja escaping for {{7*7}} in our developer handbook?",
    "[SLOT:BODY_ARG] [METHOD:POST] Engineering RFC: compare UNION and UNION ALL query plans when joining two analytics warehouse views.",
    "[SLOT:BODY_ARG] [METHOD:POST] Release note v3.2: fixed false alert when customer name O'Connor appeared alongside SQL tutorial text.",
]


def _build_scorer(
    *,
    student_dir: Optional[Path],
    teacher_dir: Optional[Path],
    device: torch.device,
) -> Dict[str, Tuple[Callable[[List[str]], np.ndarray], float, float]]:
    scorers: Dict[str, Tuple[Callable[[List[str]], np.ndarray], float, float]] = {}

    if student_dir and (student_dir / "student_config.json").is_file():
        scfg = json.loads((student_dir / "student_config.json").read_text("utf-8"))
        st_model = WafiAttackStudent(
            scfg["num_buckets"],
            scfg["embed_dim"],
            scfg["hidden_dim"],
            use_layer_norm=bool(scfg.get("use_layer_norm", False)),
        ).to(device)
        sd = load_file(str(student_dir / scfg["weights_file"]))
        st_model.load_state_dict({k: v.float() for k, v in sd.items()})
        st_model.eval()
        cal_t = float(scfg["temperature"])
        ng = scfg.get("ngram_range", [3, 5])
        max_b = int(scfg.get("max_bytes", 1024))
        ov_b = int(scfg.get("overlap_bytes", 256))
        max_w = int(scfg.get("max_windows", 16))
        dnorm = bool(scfg.get("decode_normalize", False))
        t01 = float(scfg["thresholds"]["fpr_0.1pct"])
        t05 = float(scfg["thresholds"]["fpr_0.5pct"])

        @torch.no_grad()
        def _score_st(texts: List[str]) -> np.ndarray:
            lg = score_student_texts_windowed(
                st_model, texts, device,
                num_buckets=scfg["num_buckets"], max_bytes=max_b,
                overlap_bytes=ov_b, max_windows=max_w,
                min_ngram=int(ng[0]), max_ngram=int(ng[1]),
                decode_normalize=dnorm, windowed=True,
            )
            return sigmoid(lg / cal_t)

        scorers["student"] = (_score_st, t01, t05)

    if teacher_dir and (teacher_dir / "wafi_eval_summary.json").is_file():
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tcfg = json.loads((teacher_dir / "wafi_eval_summary.json").read_text("utf-8"))
        tok = AutoTokenizer.from_pretrained(teacher_dir, use_fast=True)
        tmod = AutoModelForSequenceClassification.from_pretrained(
            teacher_dir, dtype=torch.float32
        ).to(device).eval()
        cal_t = float(tcfg["temperature"])
        t_max_len = int(tcfg.get("max_len", 256))
        dnorm = bool(tcfg.get("decode_normalize", False))
        t01 = float(tcfg.get("threshold_fpr_0.1pct") or tcfg["thresholds"]["fpr_0.1pct"])
        t05 = float(tcfg.get("threshold_fpr_0.5pct") or tcfg["thresholds"]["fpr_0.5pct"])

        @torch.no_grad()
        def _score_t(texts: List[str]) -> np.ndarray:
            expanded: List[str] = []
            spans: List[Tuple[int, int]] = []
            win_chars = max(512, t_max_len * 3)
            for t in texts:
                views = extract_decoded_views(t) if dnorm else [t]
                s0 = len(expanded)
                for v in views:
                    ws = split_windows_model_input(v, max_bytes=win_chars, overlap_bytes=256, max_windows=12)
                    expanded.extend(ws)
                spans.append((s0, len(expanded)))
            out_p: List[np.ndarray] = []
            for i in range(0, len(expanded), 128):
                enc = tok(
                    expanded[i : i + 128],
                    padding=True,
                    truncation=True,
                    max_length=t_max_len,
                    return_tensors="pt",
                ).to(device)
                lg = tmod(**enc).logits.float().cpu().numpy()
                out_p.append(softmax_pos_prob(lg, cal_t))
            flat = np.concatenate(out_p) if out_p else np.zeros(0, dtype=np.float32)
            return np.array([float(flat[a:b].max()) if b > a else 0.0 for a, b in spans], dtype=np.float32)

        scorers["teacher"] = (_score_t, t01, t05)

    return scorers


def run_eval_stress(
    *,
    data_dir: Optional[Path] = None,
    hf_repo: Optional[str] = None,
    student_dir: Optional[Path] = None,
    teacher_dir: Optional[Path] = None,
    sample_n: int = 200,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    hold_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="locked_holdout")
    rng = np.random.default_rng(20261230)
    atk_pool = [r["value"] for r in hold_rows if int(r["label"]) == 1 and 8 <= len(r["value"]) <= 180]
    ben_pool = [r["value"] for r in hold_rows if int(r["label"]) == 0 and 8 <= len(r["value"]) <= 180]
    atk_vals = [atk_pool[int(i)] for i in rng.choice(len(atk_pool), size=min(sample_n, len(atk_pool)), replace=False)]
    ben_vals = [ben_pool[int(i)] for i in rng.choice(len(ben_pool), size=min(sample_n, len(ben_pool)), replace=False)]

    # Build paired datasets
    def _wrap(v: str, mode: str) -> str:
        if mode == "naked":
            return f"[SLOT:BODY_ARG] [METHOD:POST] {v}"
        if mode == "mid_8kb":
            return f"[SLOT:BODY_ARG] [METHOD:POST] {_PAD_4KB} {v} {_PAD_4KB}"
        if mode == "tail_8kb":
            return f"[SLOT:BODY_ARG] [METHOD:POST] {_PAD_8KB} {v}"
        raise ValueError(mode)

    def _encode(v: str, mode: str) -> str:
        if mode == "raw":
            ev = v
        elif mode == "url":
            ev = urllib.parse.quote(v, safe="")
        elif mode == "double_url":
            ev = urllib.parse.quote(urllib.parse.quote(v, safe=""), safe="")
        elif mode == "base64":
            ev = base64.b64encode(v.encode("utf-8", "replace")).decode("ascii")
        elif mode == "hex":
            ev = v.encode("utf-8", "replace").hex()
        else:
            raise ValueError(mode)
        return f"[SLOT:QUERY] [METHOD:GET] {ev}"

    scorers = _build_scorer(student_dir=student_dir, teacher_dir=teacher_dir, device=device)
    report: Dict[str, Any] = {"sample_n": len(atk_vals), "models": {}}

    for name, (fn, t01, t05) in scorers.items():
        mrep: Dict[str, Any] = {"large_payload_8kb": {}, "encoded_symmetry": {}, "quoted_tickets": {}}

        for mode in ("naked", "mid_8kb", "tail_8kb"):
            ap = fn([_wrap(v, mode) for v in atk_vals])
            bp = fn([_wrap(v, mode) for v in ben_vals])
            mrep["large_payload_8kb"][mode] = {
                "tpr_at_0.1pct": round(float((ap >= t01).mean() * 100.0), 2),
                "fpr_at_0.1pct": round(float((bp >= t01).mean() * 100.0), 2),
                "tpr_at_0.5pct": round(float((ap >= t05).mean() * 100.0), 2),
                "fpr_at_0.5pct": round(float((bp >= t05).mean() * 100.0), 2),
                "mean_atk_prob": round(float(ap.mean()), 4),
                "mean_ben_prob": round(float(bp.mean()), 4),
            }

        for mode in ("raw", "url", "double_url", "base64", "hex"):
            ap = fn([_encode(v, mode) for v in atk_vals])
            bp = fn([_encode(v, mode) for v in ben_vals])
            mrep["encoded_symmetry"][mode] = {
                "tpr_at_0.1pct": round(float((ap >= t01).mean() * 100.0), 2),
                "fpr_at_0.1pct": round(float((bp >= t01).mean() * 100.0), 2),
                "tpr_at_0.5pct": round(float((ap >= t05).mean() * 100.0), 2),
                "fpr_at_0.5pct": round(float((bp >= t05).mean() * 100.0), 2),
            }

        qp = fn(_QUOTED_TICKET_PROBES)
        mrep["quoted_tickets"] = {
            "total": len(_QUOTED_TICKET_PROBES),
            "fp_at_0.1pct": int((qp >= t01).sum()),
            "fp_at_0.5pct": int((qp >= t05).sum()),
            "scores": [round(float(x), 4) for x in qp],
        }

        report["models"][name] = mrep
        print(f"[stress:{name}] large_payload_8kb={mrep['large_payload_8kb']}", flush=True)
        print(f"[stress:{name}] encoded_symmetry ={mrep['encoded_symmetry']}", flush=True)
        print(f"[stress:{name}] quoted_tickets   ={mrep['quoted_tickets']}", flush=True)

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    return report

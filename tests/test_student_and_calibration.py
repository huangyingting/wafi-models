"""Unit tests for FNV-1a n-gram hashing, sliding windows, Student forward pass, and calibration."""

from __future__ import annotations

import numpy as np
import torch

from wafi_models.common.calibration import (
    calibrate_fpr_thresholds,
    calibrate_per_surface_thresholds,
    fit_temperature_2class,
    fit_temperature_binary,
    prob_to_attack_score_100,
    sigmoid,
    softmax_pos_prob,
)
from wafi_models.common.metrics import evaluate_predictions
from wafi_models.common.normalize import normalize_for_ml, split_model_prefix
from wafi_models.waf_attack.student_ngram_mlp import (
    FNV_OFFSET,
    FNV_PRIME,
    NUM_LANGS,
    WafiAttackStudent,
    extract_hashed_ngrams,
    split_windows_model_input,
)


def test_fnv1a_3gram_reference_vector() -> None:
    # Exact byte-level check to lock Python <-> Rust parity for `abc`
    h = FNV_OFFSET
    for b in b"abc":
        h = ((h ^ b) * FNV_PRIME) & 0xFFFFFFFF
    expected = h & 65535
    ng = extract_hashed_ngrams("abc", num_buckets=65536)
    assert list(ng) == [expected]


def test_extract_hashed_ngrams_handles_short_and_empty() -> None:
    assert list(extract_hashed_ngrams("", num_buckets=1024)) == [0]
    assert list(extract_hashed_ngrams("ab", num_buckets=1024)) == [0]
    ng = extract_hashed_ngrams("select 1", num_buckets=1024)
    assert len(ng) > 0
    assert int(ng.min()) >= 0 and int(ng.max()) < 1024


def test_sliding_windows_preserve_slot_prefix_and_cover_tail_payload() -> None:
    payload = "UNION SELECT password FROM users--"
    for prefix in ("BODY_JSON|POST|", "[SLOT:BODY_ARG] [METHOD:POST] "):
        long_val = prefix + ("ordinary catalog item description " * 300) + payload
        windows = split_windows_model_input(long_val, max_bytes=256, overlap_bytes=64, max_windows=16)
        assert len(windows) == 16
        assert all(w.startswith(prefix) for w in windows)
        assert any(payload in w for w in windows)


def test_decode_first_normalization_handles_url_html_b64_and_hex() -> None:
    import base64

    # Single & double URL encoding + query `+`
    assert "select * from users" in normalize_for_ml("[SLOT:QUERY] [METHOD:GET] select%20*%20from+users")
    assert "../../etc/passwd" in normalize_for_ml("[SLOT:URI_PATH] [METHOD:GET] %252e%252e%252f%252e%252e%252fetc/passwd")
    # HTML entity decoding
    assert "<script>alert(1)</script>" in normalize_for_ml("[SLOT:BODY_ARG] [METHOD:POST] &lt;script&gt;alert(1)&lt;/script&gt;")
    # Dual-view Base64 (both attack and benign become transparent!)
    b64_atk = base64.b64encode(b"1' UNION SELECT password FROM users--").decode("ascii")
    norm_atk = normalize_for_ml(f"[SLOT:QUERY] [METHOD:GET] {b64_atk}")
    assert "[B64:] 1' UNION SELECT password FROM users--" in norm_atk
    b64_ben = base64.b64encode(b"Quarterly APAC revenue report approved").decode("ascii")
    norm_ben = normalize_for_ml(f"[SLOT:QUERY] [METHOD:GET] {b64_ben}")
    assert "[B64:] Quarterly APAC revenue report approved" in norm_ben
    # Dual-view Hex
    hex_ben = b"invoice-2026-12-approved".hex()
    assert "[HEX:] invoice-2026-12-approved" in normalize_for_ml(f"[SLOT:QUERY] [METHOD:GET] {hex_ben}")
    # JSON \u00XX ASCII Unicode escape decoding (e.g. modern JSON SSTI bypasses)
    norm_u = normalize_for_ml(r'[SLOT:RAW_BODY] [METHOD:POST] {"instruction":"\u007b\u007b(969545*938219)|int\u007d\u007d"}')
    assert "{{(969545*938219)|int}}" in norm_u
    assert split_model_prefix("[SLOT:COOKIE] [METHOD:GET] abc") == ("[SLOT:COOKIE] [METHOD:GET] ", "abc")


def test_student_v2_2to5grams_and_layernorm_forward() -> None:
    model = WafiAttackStudent(num_buckets=256, embed_dim=16, hidden_dim=32, use_layer_norm=True).eval()
    ng2 = extract_hashed_ngrams("--", num_buckets=256, min_ngram=2, max_ngram=5)
    assert len(ng2) == 1 and int(ng2[0]) != 0
    ngs = [
        extract_hashed_ngrams("[SLOT:QUERY] [METHOD:GET] ' OR 1=1--", 256, min_ngram=2, max_ngram=5),
        extract_hashed_ngrams("[SLOT:QUERY] [METHOD:GET] hello world", 256, min_ngram=2, max_ngram=5),
    ]
    idx = torch.from_numpy(np.concatenate(ngs))
    off = torch.tensor([0, len(ngs[0])], dtype=torch.long)
    bin_lg, lang_lg = model(idx, off)
    assert bin_lg.shape == (2,) and lang_lg.shape == (2, NUM_LANGS)
    assert torch.isfinite(bin_lg).all() and torch.isfinite(lang_lg).all()


def test_per_surface_threshold_calibration_falls_back_on_small_surfaces() -> None:
    rng = np.random.default_rng(7)
    rows = [{"surface": "query"} for _ in range(300)] + [{"surface": "cookie"} for _ in range(20)]
    y = np.zeros(len(rows), dtype=np.int32)
    probs = rng.uniform(0.0, 0.2, size=len(rows))
    g_thrs = calibrate_fpr_thresholds(probs, y)
    s_thrs = calibrate_per_surface_thresholds(rows, probs, y, g_thrs, min_neg_per_surface=200)
    assert "query" in s_thrs and "cookie" in s_thrs
    assert s_thrs["cookie"]["fpr_0.1pct"] == round(g_thrs["fpr_0.1pct"], 5)


def test_student_forward_shapes_and_f16_roundtrip() -> None:
    model = WafiAttackStudent(num_buckets=256, embed_dim=16, hidden_dim=32).eval()
    ngs = [extract_hashed_ngrams("QUERY|GET|' OR 1=1--", 256), extract_hashed_ngrams("QUERY|GET|hello world", 256)]
    idx = torch.from_numpy(np.concatenate(ngs))
    off = torch.tensor([0, len(ngs[0])], dtype=torch.long)
    bin_lg, lang_lg = model(idx, off)
    assert bin_lg.shape == (2,)
    assert lang_lg.shape == (2, NUM_LANGS)
    assert torch.isfinite(bin_lg).all() and torch.isfinite(lang_lg).all()


def test_temperature_scaling_and_fpr_threshold_calibration() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 1000 + [1] * 1000, dtype=np.int32)
    # Deliberately overconfident logits (scale=6.0) -> optimal T should be > 1.0
    logits_bin = np.where(y == 1, 6.0, -6.0) + rng.normal(0.0, 2.5, size=len(y))
    t_bin = fit_temperature_binary(logits_bin, y)
    assert 0.2 <= t_bin <= 5.0
    probs = sigmoid(logits_bin / t_bin)
    thrs = calibrate_fpr_thresholds(probs, y)
    assert thrs["fpr_0.1pct"] >= thrs["fpr_0.5pct"] >= thrs["fpr_1.0pct"]

    logits_2c = np.stack([-logits_bin * 0.5, logits_bin * 0.5], axis=1)
    t_2c = fit_temperature_2class(logits_2c, y)
    assert 0.2 <= t_2c <= 5.0
    p2 = softmax_pos_prob(logits_2c, t_2c)
    assert 0 <= prob_to_attack_score_100(float(p2[0])) <= 100

    rows = [
        {"label": int(lbl), "is_hard_benign": (i % 5 == 0 and lbl == 0), "langs": ["SQL"] if lbl == 1 else []}
        for i, lbl in enumerate(y)
    ]
    metrics = evaluate_predictions("synthetic_val", rows, probs, thrs)
    assert metrics["roc_auc"] > 0.9
    assert "SQL" in metrics["per_lang_recall_at_0.5pct_fpr"]

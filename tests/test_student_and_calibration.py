"""Unit tests for FNV-1a n-gram hashing, sliding windows, Student forward pass, and calibration."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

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
from wafi_models.common.normalize import normalize_for_ml, split_model_prefix, strip_inline_comments
from wafi_models.waf_attack.evaluate import Requests, compare_models
from wafi_models.waf_attack.features import FeatureSpec, featurize, hash_ngrams, split_windows, value_windows
from wafi_models.waf_attack.mutate import TEST_MUTATORS, TEST_WORDS, NoiseSource, evasion_rate
from wafi_models.waf_attack.student_ngram_mlp import BagStore, WafiAttackStudent, _score_store, export_student, too_short


def test_ngram_hash_matches_a_plain_fnv1a_loop() -> None:
    def reference(data: bytes, spec: FeatureSpec) -> list[int]:
        out = []
        for n in range(spec.min_ngram, spec.max_ngram + 1):
            for i in range(len(data) - n + 1):
                h = 2166136261
                for byte in data[i : i + n]:
                    h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
                out.append(h & (spec.num_buckets - 1))
        return sorted(out) or [0]

    spec = FeatureSpec(lowercase=False)
    for text in ("", "a", "ab", "1' OR 1=1--", "用户 O'Connor <b>"):
        assert sorted(hash_ngrams(text.encode(), spec).tolist()) == reference(text.encode(), spec)
    folded = FeatureSpec(lowercase=True)
    assert hash_ngrams(b"SeLeCt 1", folded).tolist() == hash_ngrams(b"select 1", folded).tolist()


def test_a_config_without_every_text_setting_is_refused() -> None:
    settings = FeatureSpec().to_config()
    assert FeatureSpec.from_config(settings) == FeatureSpec()
    del settings["fold_space"]
    with pytest.raises(ValueError, match="fold_space"):
        FeatureSpec.from_config(settings)


def test_windows_cover_every_byte_of_a_16_kib_value() -> None:
    spec = FeatureSpec()
    body = bytes(i % 251 for i in range(16384))
    windows = split_windows(body, spec)
    assert len(windows) <= spec.max_windows and windows[-1] == body[-spec.window_bytes :]
    covered, stride = 0, spec.window_bytes - spec.window_overlap
    for i, w in enumerate(windows[:-1]):
        assert w == body[i * stride : i * stride + spec.window_bytes]
        covered = i * stride + spec.window_bytes
    assert covered >= len(body) - spec.window_bytes


def test_a_value_scores_as_its_worst_window() -> None:
    torch.manual_seed(0)
    spec = FeatureSpec()
    model = WafiAttackStudent(spec.num_buckets, 16, 8)
    prefix = "[SLOT:BODY_ARG] [METHOD:POST] "
    texts = [prefix + "short", prefix + "x y z " * 300, prefix + "1' or 1=1--"]
    scores = _score_store(model, BagStore(featurize(texts, spec), torch.device("cpu")))
    for text, score in zip(texts, scores):
        singles = [
            _score_store(model, BagStore([(b := hash_ngrams(w, spec), np.array([len(b)]), np.array([1]))], torch.device("cpu")))[0]
            for w in value_windows(text, spec)
        ]
        assert np.isclose(score, max(singles), atol=1e-5)


def test_comments_and_blanks_do_not_hide_a_payload() -> None:
    assert strip_inline_comments("un/**/ion/*x*/select /*!50000from*/ t") == "un ion select from t"
    assert strip_inline_comments("a /* open") is None and strip_inline_comments("plain") is None
    spec = FeatureSpec()
    prefix = "[SLOT:QUERY] [METHOD:GET] "
    assert b"1 union select 2" in value_windows(prefix + "1/*a*/union\t\n select/**/2", spec)


def test_words_after_a_payload_leave_one_window_untouched() -> None:
    spec, prefix = FeatureSpec(), "[SLOT:BODY_ARG] [METHOD:POST] "
    payload = "1' or 1=1 -- "
    windows = value_windows(prefix + payload + "harmless words " * 40, spec)
    assert max(len(w) for w in windows) == spec.window_bytes
    assert sum(payload.encode() in w for w in windows) == 1


def test_training_noise_never_uses_the_words_reserved_for_testing() -> None:
    noise = NoiseSource([f"{w} harmless filler" for w in TEST_WORDS for _ in range(9)])
    assert noise.words == ["filler", "harmless"]


def test_evasion_rate_counts_only_values_detected_before_the_rewrite() -> None:
    def score(values: list[str]) -> list[float]:
        return [1.0 if "select" in v else 0.0 for v in values]

    result = evasion_rate(["select 1", "hello"], score, 0.5, TEST_MUTATORS["case"])
    assert result["detected_before"] == 1 and result["evaded_pct"] == 100.0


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


def test_per_surface_threshold_calibration_falls_back_on_small_surfaces() -> None:
    rng = np.random.default_rng(7)
    rows = [{"surface": "query"} for _ in range(300)] + [{"surface": "cookie"} for _ in range(20)]
    y = np.zeros(len(rows), dtype=np.int32)
    probs = rng.uniform(0.0, 0.2, size=len(rows))
    g_thrs = calibrate_fpr_thresholds(probs, y)
    s_thrs = calibrate_per_surface_thresholds(rows, probs, y, g_thrs, min_neg_per_surface=200)
    assert "query" in s_thrs and "cookie" in s_thrs
    assert s_thrs["cookie"]["fpr_0.1pct"] == round(g_thrs["fpr_0.1pct"], 5)


def test_exported_int8_weights_score_like_the_trained_model(tmp_path) -> None:
    torch.manual_seed(0)
    spec, device = FeatureSpec(num_buckets=1024), torch.device("cpu")
    model = WafiAttackStudent(1024, 16, 8)
    store = BagStore(featurize(["[SLOT:QUERY] [METHOD:GET] 1' or 1=1--", "[SLOT:QUERY] [METHOD:GET] hello"], spec), device)
    before = _score_store(model, store)
    export_student(model, tmp_path)
    state = {k: v.float() for k, v in load_file(tmp_path / "student_model_int8.safetensors").items()}
    state["emb.weight"] *= state.pop("emb.scale").unsqueeze(1)
    model.load_state_dict(state)
    assert np.allclose(before, _score_store(model, store), atol=0.02)
    assert before.shape == (2,)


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


def test_a_difference_is_called_clear_only_when_requests_and_seeds_agree() -> None:
    n = 400
    suites = {"eval_2026_attacks": Requests([str(i) for i in range(n)], [True] * n, [["x"]] * n)}
    rng = np.random.default_rng(1)

    def seeds(*rates: float) -> list:
        return [{(0.005, "eval_2026_attacks"): rng.random(n) < r} for r in rates]

    def verdict(old: list, new: list) -> dict:
        return compare_models(old, new, suites, draws=400)["0.5%"]["tpr"]["eval_2026_attacks"]

    assert verdict(seeds(0.5, 0.5, 0.5), seeds(0.8, 0.8, 0.8))["clear"]
    assert not verdict(seeds(0.70, 0.70, 0.70), seeds(0.71, 0.70, 0.71))["clear"]
    assert not verdict(seeds(0.55, 0.70, 0.85), seeds(0.60, 0.75, 0.90))["clear"], "one lucky seed is not progress"


def test_one_value_repeated_by_a_site_is_not_many_mistakes() -> None:
    ids = [f"shop:site_a:{i}" for i in range(100)] + [f"docs:{i}" for i in range(900)]
    suites = {"holdout_benign_hard": Requests(ids, [False] * 1000, [["cookie", f"v{i}"] for i in range(1000)])}
    clean, repeated = np.zeros(1000, bool), np.arange(1000) < 100
    spread = np.arange(1000) % 10 == 9

    def verdict(hits: np.ndarray) -> dict:
        key = (0.005, "holdout_benign_hard")
        return compare_models([{key: clean}] * 3, [{key: hits}] * 3, suites, draws=400)["0.5%"]["fpr"]["holdout_benign_hard"]

    assert verdict(repeated)["difference"] == pytest.approx(10) and not verdict(repeated)["clear"]
    assert verdict(spread)["clear"]
    scores, cause = suites["holdout_benign_hard"].score_with_cause(lambda texts: np.array([0.9 if t == "cookie" else 0.1 for t in texts]))
    assert scores.min() == 0.9 and {suites["holdout_benign_hard"].texts[i] for i in cause} == {"cookie"}


def test_short_values_are_judged_by_their_decoded_length() -> None:
    values = ["||", "%7C%7C", "0:", "a%20b", "; id", "%3Bid%20", "\u4f60\u597d"]
    texts = [f"[SLOT:COOKIE] [METHOD:GET] {v}" for v in values]
    assert too_short(texts, 4).tolist() == [True, True, True, True, False, False, True]
    assert not too_short(texts, 0).any()

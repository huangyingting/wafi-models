# WaFi Models

Model-training, knowledge-distillation, calibration, and SafeTensors export repository for WaFi.

Part of WaFi's 3-repository architecture:
1. **`huangyingting/wafi-datasets`** (`public`) — Reproducible dataset pipeline & fair multi-WAF benchmark suite
2. **`huangyingting/wafi-models`** (`public`, this repo) — GPU training, Teacher→Student distillation, calibration & model cards
3. **`huangyingting/wafi`** (`private`) — Pure-Rust zero-dependency SIMD gateway & inference runtime (`crates/wafi-guard`)

---

## Model Families

| Family | Module | Purpose | Target Runtime |
| --- | --- | --- | --- |
| **WAF Attack Detector** | `src/wafi_models/waf_attack/` | Two-tier HTTP injection detector: `DeBERTa-v3-xsmall` Teacher (22M) + distilled `<150 µs` Hashed Char N-gram MLP Student (~6 MiB `f16`) outputting `0..100` Attack Score + 13 language sub-scores | `crates/wafi-guard` (Teacher) / pure-Rust Student kernel |
| **Prompt Guard** *(planned)* | `src/wafi_models/prompt_guard/` | LLM prompt-injection & jailbreak classifier | `crates/wafi-guard` |
| **Response DLP** *(planned)* | `src/wafi_models/response_dlp/` | Context-aware PII / secret leakage disambiguation | `wafi-semantic::response` |

---

## Quickstart

```bash
uv sync --extra dev

# 1. Inspect configs and GPU availability
uv run wafi-ml status

# 2. Run fast CPU Char N-gram TF-IDF data-quality baseline (~2 min)
uv run wafi-ml baseline \
  --data-dir ../wafi-datasets/artifacts/03_ml/semantic_cascade_v1 \
  --out reports/waf_attack_tfidf_v1.json

# 3. Train DeBERTa-v3 Teacher + Super-Hard Negative Mining + export soft logits (GPU)
uv run wafi-ml train-teacher --config configs/waf_attack_teacher_v1.yaml

# 4. Distill into <150 us pure-Rust Student (~6 MiB f16 safetensors)
uv run wafi-ml distill-student --config configs/waf_attack_student_v1.yaml

# 5. Zero-shot Track A OOD evaluation (BlazeHTTP, HttpParams, wafi_cve_pocs, 2025-2026 CVEs)
uv run wafi-ml eval-ood \
  --student-dir checkpoints/wafi-attack-student-v1 \
  --teacher-dir checkpoints/wafi-attack-teacher-v1 \
  --datasets-repo ../wafi-datasets \
  --raw-root /path/to/testdata \
  --out reports/waf_attack_ood_v1.json

# 6. Publish trained weights to HuggingFace Model Hub (private by default; add --public to publish openly)
uv run wafi-ml publish-hf \
  --model-dir checkpoints/wafi-attack-student-v1 \
  --repo-id huangyingting/wafi-attack-student
```

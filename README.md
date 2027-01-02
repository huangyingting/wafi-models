# WaFi Models

**English** · [中文](README.zh.md)

Model training, calibration, evaluation and SafeTensors export for WaFi.

Part of WaFi's 3-repository architecture:
1. **`huangyingting/wafi-datasets`** (`public`) — Reproducible dataset pipeline & fair multi-WAF benchmark suite
2. **`huangyingting/wafi-models`** (`public`, this repo) — GPU training, calibration, evaluation & model cards
3. **`huangyingting/wafi`** (`private`) — Pure-Rust zero-dependency SIMD gateway & inference runtime (`crates/wafi-classifier`)

---

## Published Models on Hugging Face

All four top WAF attack detection models are published publicly at [**`huggingface.co/huangyingting/wafi-models`**](https://huggingface.co/huangyingting/wafi-models) (SafeTensors FP32, calibrated selection-half thresholds, `SHA256SUMS.txt`):

| Hugging Face Folder | Former Experiment ID | Params | Role |
| --- | --- | ---: | --- |
| [`waf-attack-transformer`](https://huggingface.co/huangyingting/wafi-models/tree/main/waf-attack-transformer) | `k2_splicehard` | 2.27M | **Overall winner** (91.84 confirm cap10, 95.0% padding recall, 2.87 ms CPU P50) |
| [`waf-attack-cnn`](https://huggingface.co/huangyingting/wafi-models/tree/main/waf-attack-cnn) | `u1_k2data` | 2.34M | 1D dilated CNN runner-up (86.79 confirm cap10, 91.4% padding recall, 2.77 ms CPU P50) |
| [`waf-attack-student`](https://huggingface.co/huangyingting/wafi-models/tree/main/waf-attack-student) | `t2_pad3` | 4.21M | **Fastest CPU** (~3× lower latency: 0.86 ms P50; 87.31 confirm cap10) |
| [`waf-attack-deberta-v3-xsmall`](https://huggingface.co/huangyingting/wafi-models/tree/main/waf-attack-deberta-v3-xsmall) | `deberta_pad` | 70.84M | **Offline teacher** (standard HF `DebertaV2ForSequenceClassification` + tokenizer + 13-class aux head) |

---

## Architecture & Engineering Docs

**Result so far:** training has ended and all four champion models above are published on Hugging Face ([`huangyingting/wafi-models`](https://huggingface.co/huangyingting/wafi-models)). The standalone winner is `waf-attack-transformer` (former `k2_splicehard`); the Rust gateway runtime for it is not written yet (`waf-attack-deberta-v3-xsmall` loads directly in `transformers` and `crates/wafi-classifier`). Legacy Student `v6` notes remain in [MODEL_CARD.md](MODEL_CARD.md).

Zero ML/LLM background required. The documentation is organized in four layers from conclusions to raw numbers — start at [**`docs/README.md`**](docs/README.md), or go straight to:

| I want… | Read |
| --- | --- |
| The conclusions, what works, and the checklist for the next training | [**01. Training Playbook**](docs/01-training-playbook.md) |
| How the **model** was chosen, step by step | [**02. How We Got Here**](docs/02-how-we-got-here.md) |
| How the **data** was cleaned, why, and what each change brought | [**03. Data Journey**](docs/03-data-journey.md) |
| One model in depth: data, architecture, recipe, how to rerun | [04 Student](docs/04-student-path.md) · [05 CNN](docs/05-cnn-path.md) · [06 Transformer](docs/06-transformer-path.md) · [07 Distillation & teacher](docs/07-distillation-and-teacher.md) |
| The reasoning of every round, and every number | [`docs/rounds/`](docs/rounds/student.md) · [`docs/data/`](docs/data/README.md) |
| Terms, exams and scoring rules | [**00. Terms, Exams, and Scoring Rules**](docs/00-terms-and-scoring.md) |
| Architecture and the released `v1`–`v6` models | [08 Architecture](docs/08-architecture.md) · [09 Data](docs/09-data-engineering.md) · [10 Algorithms](docs/10-algorithms-and-training.md) · [11 Iterations](docs/11-iterations-and-lessons.md) · [12 Roadmap](docs/12-industry-insights-and-roadmap.md) · [13 Troubleshooting](docs/13-troubleshooting-casebook.md) |

See also: [experiments/README.md](experiments/README.md) · [MODEL_CARD.md](MODEL_CARD.md) · [CONVENTIONS.md](CONVENTIONS.md) · [reports/README.md](reports/README.md)

---

## Model Families

| Family | Module | Purpose | Target Runtime |
| --- | --- | --- | --- |
| **WAF Attack Detector** | `src/wafi_models/waf_attack/` | Hashed n-gram Student (`4.2 MiB` `int8`) that supplements `wafi-semantic`; optional `DeBERTa-v3-xsmall` Teacher | Rust Student kernel (not written yet); `crates/wafi-classifier` for the Teacher |
| **WAF Attack Detector, offline candidate** | `experiments/transformer/` | Small convolution + attention model `k2_splicehard`, chosen for what it detects on its own; not released | Not written yet |
| **Prompt Guard** *(planned)* | `src/wafi_models/prompt_guard/` | LLM prompt-injection & jailbreak classifier | `crates/wafi-classifier` |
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
  --out reports/waf_attack_tfidf_v6.json

# 3. (Optional, Teacher only) Tag the values that wafi-semantic misses, for example weighting
uv run wafi-ml tag-residual \
  --data-dir ../wafi-datasets/artifacts/03_ml/semantic_cascade_v1 \
  --wafi-bin /path/to/wafi-gateway \
  --out checkpoints/wafi_semantic_residual.json

# 4. Train the Student, one run per seed (about 5 minutes each on one GPU)
uv run wafi-ml train-student --config configs/waf_attack_student_v6.yaml --seeds 1 2 3

# 4b. Choose between candidates on `val` only (about 1 minute). Keep the exams below for the final model.
uv run wafi-ml select \
  --models a=checkpoints/candidate-a b=checkpoints/candidate-b \
  --data-dir ../wafi-datasets/artifacts/03_ml/semantic_cascade_v1 \
  --formats ../wafi-datasets/registry/benign_formats.tsv

# 5. (Optional) Train the DeBERTa-v3 Teacher with hard-negative mining
uv run wafi-ml train-teacher --config configs/waf_attack_teacher_v3.yaml

# 6. Collect the verdicts of the WAF engine the model will assist (gateway must be running)
(cd ../wafi-datasets && uv run wafi-ds --raw-root /path/to/testdata benchmark replay \
  --engine wafi-semantic --out-dir /path/to/verdicts --save-verdicts)

# 7. Compare models on the same requests at the same false-positive budget, including evasion tests
uv run wafi-ml evaluate \
  --models v5=checkpoints/wafi-attack-student-v5 v6=checkpoints/wafi-attack-student-v6 \
  --datasets-repo ../wafi-datasets --raw-root /path/to/testdata \
  --engine-verdicts /path/to/verdicts \
  --out reports/waf_attack_evaluation_v6.json

# 8. Publish trained weights to HuggingFace Model Hub (private by default; add --public to publish openly)
uv run wafi-ml publish-hf \
  --model-dir checkpoints/wafi-attack-student-v6/seed1 \
  --repo-id huangyingting/wafi-attack-student
```

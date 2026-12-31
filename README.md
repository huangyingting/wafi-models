# WaFi Models

Model training, calibration, evaluation and SafeTensors export for WaFi.

Part of WaFi's 3-repository architecture:
1. **`huangyingting/wafi-datasets`** (`public`) — Reproducible dataset pipeline & fair multi-WAF benchmark suite
2. **`huangyingting/wafi-models`** (`public`, this repo) — GPU training, calibration, evaluation & model cards
3. **`huangyingting/wafi`** (`private`) — Pure-Rust zero-dependency SIMD gateway & inference runtime (`crates/wafi-classifier`)

---

## Architecture & Engineering Docs (深入浅出指南)

Zero ML/LLM background required — start at [**`docs/README.md`**](docs/README.md) or read in order:

1. [**01. 整体架构：为什么 WaFi 要做“三层安检门”？**](docs/01-architecture.md) — 三层漏斗、连续分 + 13 语言、与 `ApiContract` 边界及三仓分工
2. [**02. 数据工程：144 万条原始 HTTP 流量是如何去噪防作弊的？**](docs/02-data-engineering.md) — 8 种真实毒噪声、Issue #2 精确 `3:5` 配平（`AUC=0.5000`）与四重防泄题（`v1.0 → v2.1`）
3. [**03. 算法与训练原理：零公式看懂 7 项核心技术**](docs/03-algorithms-and-training.md) — 解码、DeBERTa、Focal Loss、难负样本挖掘、`v4` Student 的四处关键设计、按请求定阈值
4. [**04. 迭代复盘（`v1 → v6`）：真实成绩、更正与经验**](docs/04-iterations-and-lessons.md) — 同一份考卷上的对比、被更正的旧结论、对抗测试、单项消融与经验
5. [**05. 行业启发（Harness JEV）、统一评测框架与 P0–P3 路线图**](docs/05-industry-insights-and-roadmap.md) — JEV 7 条启发对照、安全 + 性能统一评测体系与 P0–P3 演进计划
6. [**06. 训练排错实录**](docs/06-troubleshooting-casebook.md) — 45 个真实问题的现象、原因、解决办法和效果，附症状速查表、试过但没用的方法和训练检查清单

See also: [MODEL_CARD.md](MODEL_CARD.md) · [CONVENTIONS.md](CONVENTIONS.md) · [reports/README.md](reports/README.md)

---

## Model Families

| Family | Module | Purpose | Target Runtime |
| --- | --- | --- | --- |
| **WAF Attack Detector** | `src/wafi_models/waf_attack/` | Hashed n-gram Student (`4.2 MiB` `int8`) that supplements `wafi-semantic`; optional `DeBERTa-v3-xsmall` Teacher | Rust Student kernel (not written yet); `crates/wafi-classifier` for the Teacher |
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

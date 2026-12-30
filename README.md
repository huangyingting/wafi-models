# WaFi Models

Model-training, knowledge-distillation, calibration, and SafeTensors export repository for WaFi.

Part of WaFi's 3-repository architecture:
1. **`huangyingting/wafi-datasets`** (`public`) — Reproducible dataset pipeline & fair multi-WAF benchmark suite
2. **`huangyingting/wafi-models`** (`public`, this repo) — GPU training, Teacher→Student distillation, calibration & model cards
3. **`huangyingting/wafi`** (`private`) — Pure-Rust zero-dependency SIMD gateway & inference runtime (`crates/wafi-guard`)

---

## Architecture & Engineering Docs (深入浅出指南)

Zero ML/LLM background required — start at [**`docs/README.md`**](docs/README.md) or read in order:

1. [**01. 整体架构：为什么 WaFi 要做“三层安检门”？**](docs/01-architecture.md) — 三层漏斗、连续分 + 13 语言、与 `ApiContract` 边界及三仓分工
2. [**02. 数据工程：144 万条原始 HTTP 流量是如何去噪防作弊的？**](docs/02-data-engineering.md) — 8 种真实毒噪声、Issue #2 精确 `3:5` 配平（`AUC=0.5000`）与四重防泄题（`v1.0 → v2.1`）
3. [**03. 算法与训练原理：零公式看懂 7 大核心技术**](docs/03-algorithms-and-training.md) — 双视图解码、DeBERTa、Focal + 平滑、残差互补 + 难负挖掘、蒸馏 + `4.14 MiB int8`、256B 尾锚滑窗与温度/分通道校准
4. [**04. 三次迭代复盘（`v1 → v2 → v3`）与 10 条黄金踩坑经验**](docs/04-iterations-and-lessons.md) — 全实证对比表（全 13 门语言 `91.3%–99.7%`）、诚实权衡、`wafi-guard` 实测与 10 条避坑铁律
5. [**05. 行业启发（Harness JEV）、统一评测框架与 P0–P3 路线图**](docs/05-industry-insights-and-roadmap.md) — JEV 7 条启发对照、安全 + 性能统一评测体系与 P0–P3 演进计划

See also: [MODEL_CARD.md](MODEL_CARD.md) · [CONVENTIONS.md](CONVENTIONS.md) · [reports/README.md](reports/README.md)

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

# 3. (Optional) Generate wafi-semantic residual verdicts for complementary hard-example weighting
uv run wafi-ml tag-residual \
  --data-dir ../wafi-datasets/artifacts/03_ml/semantic_cascade_v1 \
  --wafi-bin /path/to/wafi-gateway \
  --out checkpoints/wafi_semantic_residual_v2_1.json

# 4. Train DeBERTa-v3 Teacher + Super-Hard Negative Mining + export soft logits (GPU)
uv run wafi-ml train-teacher --config configs/waf_attack_teacher_v3.yaml

# 5. Distill into <150 us pure-Rust Student (~8 MiB f16 / ~4.1 MiB int8 safetensors)
uv run wafi-ml distill-student --config configs/waf_attack_student_v3.yaml

# 6. Zero-shot Track A OOD + Two-Tier Cascade evaluation
uv run wafi-ml eval-ood \
  --student-dir checkpoints/wafi-attack-student-v3 \
  --teacher-dir checkpoints/wafi-attack-teacher-v3 \
  --datasets-repo ../wafi-datasets \
  --raw-root /path/to/testdata \
  --out reports/waf_attack_ood_v3.json

# 7. JEV-inspired Stress Suite (8 KiB large-payload, URL/B64/Hex/Unicode symmetry & quoted tickets)
uv run wafi-ml eval-stress \
  --data-dir ../wafi-datasets/artifacts/03_ml/semantic_cascade_v1 \
  --student-dir checkpoints/wafi-attack-student-v3 \
  --teacher-dir checkpoints/wafi-attack-teacher-v3 \
  --out reports/waf_attack_stress_v3.json

# 8. Publish trained weights to HuggingFace Model Hub (private by default; add --public to publish openly)
uv run wafi-ml publish-hf \
  --model-dir checkpoints/wafi-attack-student-v3 \
  --repo-id huangyingting/wafi-attack-student
```

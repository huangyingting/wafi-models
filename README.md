# WaFi Models

Model-training, knowledge-distillation, calibration, and SafeTensors export repository for WaFi.

Part of WaFi's 3-repository architecture:
1. **`huangyingting/wafi-datasets`** (`public`) — Reproducible dataset pipeline & fair multi-WAF benchmark suite
2. **`huangyingting/wafi-models`** (`public`, this repo) — GPU training, Teacher→Student distillation, calibration & model cards
3. **`huangyingting/wafi`** (`private`) — Pure-Rust zero-dependency SIMD gateway & inference runtime (`crates/wafi-guard`)

---

## Architecture & Engineering Docs (深入浅出指南)

New to ML / LLMs or want the full engineering story behind WaFi's AI security cascade? Start here:

1. [**01. 整体思路：为什么 WaFi 要做“三层安检门”？**](docs/01-overview-and-architecture.md) — 机场安检类比、三层漏斗架构、与 `ApiContract` 权限边界及三仓分工
2. [**02. 技术细节：怎么把 AI 训得既准又快、还不“作弊”？**](docs/02-data-and-training-deep-dive.md) — 数据防作弊、DeBERTa 教授训练、难负样本挖掘、6 MiB 徒弟蒸馏、温度校准与纯 Rust 实测成绩单
3. [**03. 行业启发（读 Harness JEV 评测报告）与后续产品构想**](docs/03-lessons-from-jev-and-future-ideas.md) — 7 条直接启发（先解码再打分、8 KB 大负载双测、引用攻击误报、AI Agent 意图偏离与工具护栏）
4. [**04. 下一步行动计划（P0 → P3 落地路线图）**](docs/04-roadmap.md) — 从纯 Rust Student 内核接入网关到 `v1.3` 数据升级与 Agent 防火墙落地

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

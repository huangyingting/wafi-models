# WaFi Models

[English](README.md) · **中文**

Model training, calibration, evaluation and SafeTensors export for WaFi.

Part of WaFi's 3-repository architecture:
1. **`huangyingting/wafi-datasets`** (`public`) — Reproducible dataset pipeline & fair multi-WAF benchmark suite
2. **`huangyingting/wafi-models`** (`public`, this repo) — GPU training, calibration, evaluation & model cards
3. **`huangyingting/wafi`** (`private`) — Pure-Rust zero-dependency SIMD gateway & inference runtime (`crates/wafi-classifier`)

---

## Hugging Face 公开模型权重

所有 **10 个代表模型**均已**与训练脚本 1 对 1 对应命名**（覆盖全部 8 条实验训练/预训练脚本 + 2 条旧 `wafi-ml` 产线脚本，不包含失败消融与 `.resume.pt` 中间文件），公开发布至 [**`huggingface.co/huangyingting/wafi-models`**](https://huggingface.co/huangyingting/wafi-models)（SafeTensors、校验阈值、`SHA256SUMS.txt`）：

| Hugging Face 目录 | 对应训练脚本 | 原内部代号 | 参数量 | 定位 |
| --- | --- | --- | ---: | --- |
| [`train-transformer`](https://huggingface.co/huangyingting/wafi-models/tree/main/train-transformer) | `experiments/transformer/train_transformer.py` | `k2_splicehard` | 2.27M | **总冠军**（确认半 cap10 91.84、填充最差 95.0%、CPU P50 2.87 ms，含 3 种子） |
| [`train-cnn`](https://huggingface.co/huangyingting/wafi-models/tree/main/train-cnn) | `experiments/cnn/train_cnn.py` | `u1_k2data` | 2.34M | 1D 空洞卷积路线优胜（确认半 cap10 86.79、填充最差 91.4%、CPU P50 2.77 ms，含 3 种子） |
| [`train-student`](https://huggingface.co/huangyingting/wafi-models/tree/main/train-student) | `experiments/student/train_student.py` | `t2_pad3` | 4.21M | **CPU 最快**（延迟低约 3 倍：P50 0.86 ms；确认半 cap10 87.31，含 3 种子） |
| [`train-student-distill`](https://huggingface.co/huangyingting/wafi-models/tree/main/train-student-distill) | `experiments/distillation/train_student_distill.py` | `b1_mixed` | 4.21M | 选择半最佳蒸馏 Student（选择半 92.83 / 确认半 82.53；保留供复现对照） |
| [`train-deberta-teacher-xsmall`](https://huggingface.co/huangyingting/wafi-models/tree/main/train-deberta-teacher-xsmall) | `experiments/distillation/train_deberta_teacher.py` | `deberta_pad` | 70.84M | **离线老师（xsmall）** — 标准 HF `transformers` 格式 + tokenizer + 13 类辅助头 |
| [`train-deberta-teacher-base`](https://huggingface.co/huangyingting/wafi-models/tree/main/train-deberta-teacher-base) | `experiments/distillation/train_deberta_teacher.py` | `deberta_base` | 184.43M | **离线老师（base）** — 标准 HF `transformers` 格式 + tokenizer，单模型最高召回 |
| [`pretrain-transformer-benign`](https://huggingface.co/huangyingting/wafi-models/tree/main/pretrain-transformer-benign) | `experiments/transformer/pretrain_transformer_benign.py` | `mix.pt` | 2.24M | 正常流量掩码自监督 Transformer 预训练骨干（`train-transformer` 的 `init="mix"` 初始化权重） |
| [`pretrain-cnn-benign`](https://huggingface.co/huangyingting/wafi-models/tree/main/pretrain-cnn-benign) | `experiments/cnn/pretrain_cnn_benign.py` | `p2.pt` | 2.30M | 正常流量掩码自监督 1D CNN 预训练骨干（`p2.pt`） |
| [`student-ngram-mlp-v6`](https://huggingface.co/huangyingting/wafi-models/tree/main/student-ngram-mlp-v6) | `src/wafi_models/waf_attack/student_ngram_mlp.py` | `wafi-attack-student-v6` | 4.21M | 旧版 `v6` 产线 Student（`v3.2`，3 种子，含 FP16 与 4.16 MiB INT8 量化权重） |
| [`teacher-deberta-v3`](https://huggingface.co/huangyingting/wafi-models/tree/main/teacher-deberta-v3) | `src/wafi_models/waf_attack/teacher_deberta.py` | `wafi-attack-teacher-v3` | 70.83M | 旧版 `v3` 产线 DeBERTa-v3-xsmall 老师（`v2.1`，含温度校准参数） |

---

## Architecture & Engineering Docs (深入浅出指南)

**Result so far:** 训练已收官，全部 10 个按训练脚本对应的代表模型均已发布到公开 Hugging Face 仓库 [`huangyingting/wafi-models`](https://huggingface.co/huangyingting/wafi-models)。单独检出总冠军是 `train-transformer`（原 `k2_splicehard`），网关侧 Rust 推理代码尚未编写（DeBERTa 老师模型可直接由 `transformers` 和 `crates/wafi-classifier` 加载）。早期 Student `v6` 说明见 [MODEL_CARD.md](MODEL_CARD.md)。

Zero ML/LLM background required. The documents are in Chinese, in four layers from conclusions to raw numbers — start at [**`docs/README.md`**](docs/zh/README.md), or go straight to:

| I want… | Read |
| --- | --- |
| The conclusions, what works, and the checklist for the next training | [**01. 训练经验总表**](docs/zh/01-training-playbook.md) |
| How the **model** was chosen, step by step | [**02. 模型训练全程**](docs/zh/02-how-we-got-here.md) |
| How the **data** was cleaned, why, and what each change brought | [**03. 数据处理全程**](docs/zh/03-data-journey.md) |
| One model in depth: data, architecture, recipe, how to rerun | [04 Student](docs/zh/04-student-path.md) · [05 CNN](docs/zh/05-cnn-path.md) · [06 Transformer](docs/zh/06-transformer-path.md) · [07 Distillation & teacher](docs/zh/07-distillation-and-teacher.md) |
| The reasoning of every round, and every number | [`docs/rounds/`](docs/zh/rounds/student.md) · [`docs/data/`](docs/zh/data/README.md) |
| Terms, exams and scoring rules | [**00. 用词、考卷和评分规则**](docs/zh/00-terms-and-scoring.md) |
| Architecture and the released `v1`–`v6` models | [08 Architecture](docs/zh/08-architecture.md) · [09 Data](docs/zh/09-data-engineering.md) · [10 Algorithms](docs/zh/10-algorithms-and-training.md) · [11 Iterations](docs/zh/11-iterations-and-lessons.md) · [12 Roadmap](docs/zh/12-industry-insights-and-roadmap.md) · [13 Troubleshooting](docs/zh/13-troubleshooting-casebook.md) |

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

# WaFi WAF Attack Experiments — Training & Data Script Directory

Every model we trained and every experiment data-processing step lives here, grouped by subfolder with self-explanatory filenames (`train_*`, `pretrain_*`, `eval_*`, `bench_*`, `plot_*`, `build_*`, `export_*`).

> **Where else does training & data code live?**
> - **Production model trainers (`v1`–`v6`)**: [`src/wafi_models/waf_attack/`](../src/wafi_models/waf_attack/) (`baseline_tfidf.py`, `student_ngram_mlp.py`, `teacher_deberta.py`, `features.py`, `mutate.py`, `evaluate.py`), invoked via `uv run wafi-ml ...`.
> - **Raw dataset pipeline (`v1.0`–`v3.4`)**: sibling repository [`wafi-datasets`](https://github.com/huangyingting/wafi-datasets) (`src/wafi_datasets/{adapters,core,generators,pipeline}/`).

All scripts read local artifacts from `WAFI_WORK` (default `/data/wafi-work`) and `WAFI_DATASETS` (default `/data/wafi-datasets`) and can be run from the repository root with `uv run --no-sync python experiments/<subfolder>/<script>.py`.

---

## Subfolder overview

| Subfolder | Purpose | Docs |
| --- | --- | --- |
| [`data/`](#1-experimentsdata--data-processing--dataset-prep) | All experiment data prep, splitting, augmentation, padding/splicing, strict no-overlap, distillation mixtures, syntax labels, version counts | [Doc 03](../docs/03-data-journey.md), [Doc 04 §13](../docs/04-student-path.md#13-final-recipe-and-how-to-reproduce) |
| [`student/`](#2-experimentsstudent--path-1-hashed-n-gram-mlp-student) | Path 1: Hashed n-gram MLP Student (`s0_start` → `a3_freq` → `t2_pad3`) | [Doc 04](../docs/04-student-path.md), [Data](../docs/data/student.md) |
| [`cnn/`](#3-experimentscnn--path-2-byte-level-1d-cnn) | Path 2: Byte-level 1D CNN (`n0_start` → `j2_shape_slide` → `u1_k2data`) | [Doc 05](../docs/05-cnn-path.md), [Data](../docs/data/cnn.md) |
| [`transformer/`](#4-experimentstransformer--path-3-byte-level-transformer) | Path 3: Byte-level Transformer (`t0_start` → `g1_mix` → `k2_splicehard`) | [Doc 06](../docs/06-transformer-path.md), [Data](../docs/data/transformer.md) |
| [`distillation/`](#5-experimentsdistillation--path-4-deberta-teacher--distillation) | Path 4: DeBERTa-v3 teachers (`xsmall`, `base`) & Student distillation | [Doc 07](../docs/07-distillation-and-teacher.md), [Data](../docs/data/distillation.md) |
| [`eval/`](#6-experimentseval--cross-path-evaluation-tables--charts) | Cross-path padding evasion, champion comparison, bilingual table & SVG chart generators | [Doc 01](../docs/01-training-playbook.md), [Doc 06 App. D](../docs/06-transformer-path.md#appendix-d-scripts-and-result-files) |
| [`pilots/`](pilots/README.md) | All 8 early pilot studies (512B 4-family trial, Shell pooling/cross-field/recipes/ablations/cascade, context & window-width pilots) | [Doc 02](../docs/02-how-we-got-here.md), [Early Pilots Data](../docs/data/shell.md) |

---

## 1. `experiments/data/` — Data Processing & Dataset Prep

| Script | What it does |
| --- | --- |
| `paths.py` | Shared paths (`WORK`, `DATASETS`, `SPLITS`, `OUT`, `REPO_ROOT`), SHA-256 helper, and automatic `sys.path` registration across all 6 subfolders |
| `export_gateway_fields.py` | Parse full HTTP requests through WaFi's gateway parser into a deduplicated field table (`pool.parquet`) |
| `build_train_eval_sets.py` | Deduplicate, enforce leakage prevention, and build `train.npz`, `exam.npz`, `data.json` |
| `augment_rewritten.py` | Generate case, whitespace, and noise-rewritten training copies (`augmented.npz`) |
| `build_padded_spliced.py` | Splice attacks and benign values into long benign text / synthetic padding (`spliced.npz`, `padded.npz`) |
| `build_strict_no_overlap.py` | Build the strict no-benign-overlap dataset (`WAFI_WORK/strict/student/`) |
| `build_unlabeled_mixtures.py` | Generate 1.2M unlabeled cut/cross/graft/benign mixtures (`mixed.npz`, `mixed_padded.npz`) for distillation |
| `count_dataset_versions.py` | Audit `v3.0`–`v3.4` train counts and shortcut stats → `reports/waf_attack_data_versions_v1.json` |
| `syntax_labels/` | Offline Rust crate computing per-value attack-language syntax labels (`syntax.npy`) via `wafi-semantic` |

---

## 2. `experiments/student/` — Path 1: Hashed N-gram MLP Student

| File | What it does |
| --- | --- |
| `champion.json` | Frozen Student champion recipe (`t2_pad3`) |
| `student_model.py` | Student architecture, `Recipe`, `Data`, `Values`, and `Referee` scoring & site-bootstrap comparison |
| `train_student.py` | Train, evaluate, promote Student recipes (shared runner used by all four paths) |
| `train_student_request_stage.py` | Train second-stage whole-request head on Student field features |
| `eval_student_request_stage.py` | Judge whole-request runs (including transplanted-background control) |
| `eval_student_confirm.py` | Evaluate frozen runs on the locked confirmation half |
| `eval_student_external.py` | Evaluate runs on external suites (BlazeHTTP, HttpParams, CSIC) |
| `bench_student_cpu.py` | Single-threaded CPU latency benchmark for Student models |
| `check_student_parity.py` | Score parity check between experimental Student code and legacy weights |
| `plot_student_figures.py` | Generate EN & ZH SVG figures for [Doc 04](../docs/04-student-path.md) |

---

## 3. `experiments/cnn/` — Path 2: Byte-Level 1D CNN

| File | What it does |
| --- | --- |
| `champion.json` | Frozen CNN champion recipe (`u1_k2data`) |
| `cnn_model.py` | Patch-based 1D CNN (`Cnn`) and `CnnRecipe` |
| `cnn_raw_bytes_model.py` | Direct raw-byte CNN (`ByteCnn`, `Bytes`) |
| `train_cnn.py` | Train, evaluate, promote CNN recipes |
| `pretrain_cnn_benign.py` | Self-supervised masked-byte pretraining on benign traffic |
| `train_cnn_request_stage.py` | Train & judge whole-request head on CNN field vectors |
| `eval_cnn_close.py` | Confirmation-half and external-suite closing evaluations for CNN |
| `eval_cnn_strict_credit.py` | Strict payload-credit recount (exclude benign-occurring fields from attack credit) |
| `eval_cnn_waf_replay.py` | Replay validation requests through the WaFi gateway binary |
| `eval_cnn_extra.py` | Measure rescues added on top of the rule/semantic WAF |
| `bench_cnn_cpu.py` | Single-threaded CPU latency benchmark shared by CNN and Transformer |
| `report_cnn.py` | Compile `reports/waf_attack_cnn_path_v1.json` |
| `plot_cnn_figures.py` | Generate EN & ZH SVG figures for [Doc 05](../docs/05-cnn-path.md) |

---

## 4. `experiments/transformer/` — Path 3: Byte-Level Transformer

| File | What it does |
| --- | --- |
| `champion.json` | Frozen Transformer champion recipe (`k2_splicehard`) |
| `transformer_model.py` | Conv + attention Transformer architecture and `TransformerRecipe` |
| `train_transformer.py` | Train, evaluate, promote Transformer recipes |
| `pretrain_transformer_benign.py` | Self-supervised masked-byte pretraining on benign traffic for Transformer |
| `eval_transformer_close.py` | Confirmation-half, external suites, and strict-credit evaluations |
| `bench_transformer_cpu.py` | Single-threaded CPU latency benchmark vs Student & CNN champions |
| `report_transformer.py` | Compile `reports/waf_attack_transformer_path_v1.json` |
| `plot_transformer_figures.py` | Generate EN & ZH SVG figures for [Doc 06](../docs/06-transformer-path.md) |

---

## 5. `experiments/distillation/` — Path 4: DeBERTa Teacher & Distillation

| File | What it does |
| --- | --- |
| `champion.json` | Distillation baseline/champion pointer (`t2_pad3`) |
| `deberta_teacher_model.py` | DeBERTa-v3 teacher wrapper, cached tokenization, and `TeacherRecipe` |
| `train_deberta_teacher.py` | Train DeBERTa-v3 teachers (`xsmall`, `base`) on full data + source-group folds |
| `score_teacher_targets.py` | Score training, padded, and unlabeled mixture values with single/ensemble teachers |
| `student_distill_model.py` | Teacher-guided `DistillRecipe` and `Taught` dataset |
| `train_student_distill.py` | Train and compare distilled Student recipes |

---

## 6. `experiments/eval/` — Cross-Path Evaluation, Tables & Charts

| File | What it does |
| --- | --- |
| `svg_style.py` | Shared Matplotlib/SVG theme, palette, and font configuration |
| `eval_padding_evasion.py` | Padding-evasion stress test across trained and unseen padding styles |
| `eval_all_champions.py` | Head-to-head final evaluation of Student, CNN, and Transformer champions |
| `collect_every_run.py` | Re-score every run across all 4 paths → `reports/waf_attack_every_run_v1.json` |
| `build_bilingual_tables.py` | Generate all bilingual Markdown tables under `docs/data/` and `docs/zh/data/` |
| `plot_overview_figures.py` | Generate EN & ZH cross-model SVG figures for Docs 01, 02, 03, 06 §8.1, and 07 |
| `export_hf_release.py` | Package, verify bit-exact parity, and publish all 10 script-aligned representative models to `huangyingting/wafi-models` on Hugging Face |

---

## 7. `experiments/pilots/` — Early Pilot Models & Data Prep

See [`experiments/pilots/README.md`](pilots/README.md) for all 8 early pilot subfolders (69 scripts covering the 4-family 512B trial, Shell pooling/cross-field/training-recipe/encoder-ablation/cascade pilots, and context/window-width/sequence-mixer trials).

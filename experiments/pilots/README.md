# Early Pilot Experiments (`experiments/pilots/`)

These 8 subfolders preserve every early prototype model, ablation, and data-preparation script run before the four formal paths (`student/`, `cnn/`, `transformer/`, `distillation/`). Their aggregate numbers are documented in [Doc 02: How We Got Here](../../docs/02-how-we-got-here.md) and [Early Pilots Data Tables](../../docs/data/shell.md).

All scripts read and write artifacts under `WAFI_WORK` (default `/data/wafi-work`) and `WAFI_DATASETS` (default `/data/wafi-datasets`).

---

## 1. `four_family_512b/` — First 4-Family 512B Comparison

Artifacts: `$WAFI_WORK/input512` · Results: [Early Pilots Data §1](../../docs/data/shell.md#1-all-classes-512b-window-better-inputs-vs-different-models)

| Script | Role |
| --- | --- |
| `export_512b_pool.py` | Data prep: rejoin frozen natural pool & whole validation requests via WaFi |
| `build_512b_windows.py` | Data prep: slice 512B byte windows and group splits |
| `build_512b_cache.py` | Data prep: build ragged feature arrays and train-only vocab |
| `models_four_families.py` | Model definitions: Student, Char-CNN, Mini-Transformer, DeBERTa-v3 |
| `train_four_families.py` | Trainer: paired 3-seed training across all 4 model families |
| `eval_four_families.py` | Eval: group-calibrated validation metrics |
| `eval_calibration_folds.py` | Eval: 5-fold calibration stability check |
| `eval_score_fusion.py` | Eval: fixed score blend vs max fusion diagnostic |
| `bench_four_families_cpu.py` | Benchmark: single-thread CPU latency (field + full request replay) |
| `monitor_runs.py` | Utility: live checkpoint watcher and report builder |
| `record_provenance.py` | Utility: record dataset hashes and input policy |

## 2. `shell_request_pooling/` — Shell Field vs Request Pooling

Artifacts: `$WAFI_WORK/shellpilot` · Results: [Early Pilots Data §2](../../docs/data/shell.md#2-shell-max-scoring-field-vs-whole-request-aggregation)

| Script | Role |
| --- | --- |
| `build_shell_dataset.py` | Data prep: build local held-out Shell train/val splits |
| `train_shell_field_encoder.py` | Trainer: Shell field encoders (CNN & Transformer + syntax auxiliary task) |
| `train_shell_request_head.py` | Trainer: request-level simple pooling vs attention pooling heads |
| `report_shell_pooling.py` | Eval + single-thread CPU latency report |

## 3. `shell_cross_field_attention/` — Shell Full-Request Cross-Field Attention

Artifacts: `$WAFI_WORK/shellfull` · Results: [Early Pilots Data §3](../../docs/data/shell.md#3-shell-should-attention-cross-field-boundaries)

| Script | Role |
| --- | --- |
| `restore_long_field_names.py` | Data prep: re-export records truncated by the 64B field-name cap |
| `pack_request_tokens.py` | Data prep: flatten unpooled byte + structural tokens per request |
| `train_cross_field_transformer.py` | Trainer: same-field vs cross-field attention and Host visibility controls |
| `eval_cross_field_compare.py` | Eval: calibrated operating points vs matched-FPR diagnostics |
| `bench_cross_field_cpu.py` | Benchmark: single-request CPU latency |

## 4. `shell_training_recipes/` — 10 Shell Training Recipes

Artifacts: `$WAFI_WORK/shelltrain` · Results: [Early Pilots Data §4](../../docs/data/shell.md#4-shell-10-training-recipes)

| Script | Role |
| --- | --- |
| `train_shell_loss_recipes.py` | Trainer: `base`, `hard`, `rank`, `mask` (30% context masking), `focal`, `continue` |
| `train_shell_joint_finetune.py` | Trainer: `joint`, `joint_targets`, `mask_continue`, `mask_joint` (end-to-end fine-tuning) |
| `eval_shell_recipes.py` | Eval: 5-fold calibrated paired comparisons and CPU latency |

## 5. `shell_encoder_ablations/` — 19 Shell Encoder Ablations

Artifacts: `$WAFI_WORK/shellablate` · Results: [Early Pilots Data §5](../../docs/data/shell.md#5-shell-why-heavier-models-trailed-student)

| Script | Role |
| --- | --- |
| `shell_ablation_shared.py` | Shared Shell-only data loader, training loop, and metrics |
| `train_shell_students.py` | Trainer: Student, unigram, fast-LR, and Student + syntax variants |
| `train_shell_byte_encoders.py` | Trainer: byte-level CNN, Transformer, RoPE, lowercase, and syntax ablations |
| `train_shell_shift_attention.py` | Trainer: shift-channel Transformer attention |
| `train_shell_readout_heads.py` | Trainer: request readout heads on top of each ablated encoder |
| `bench_shell_ablation_cpu.py` | Benchmark: single-thread batch-1 CPU latency |
| `summarize_shell_ablations.py` | Eval: aggregate ablation summary |

## 6. `shell_cascade/` — Shell Student → Transformer Cascade

Artifacts: `$WAFI_WORK/shellcascade` · Results: [Early Pilots Data §6](../../docs/data/shell.md#6-shell-student-triage--transformer-review-cascade)

| Script | Role |
| --- | --- |
| `freeze_shell_cascade.py` | Lock seed-71 Student gate and Shift-Transformer second stage |
| `load_external_shell_suites.py` | Data loader: local external Shell suites (temporal split, HttpParams) |
| `run_shell_cascade_inference.py` | Single-thread gated cascade inference engine |
| `eval_shell_cascade_external.py` | Run fixed cascade decisions on external suites |
| `audit_gate_misses.py` | Counterfactual audit of gate misses on attack traffic |
| `report_shell_cascade.py` | Locked external validation report |

## 7. `context_and_width/` — Context, Window Width & Sequence-Mixer Trials

Artifacts: `$WAFI_WORK/v8local` (including `arch/` and `arch2/`)

| Category | Scripts |
| --- | --- |
| **Data prep** | `extract_v34_gateway_fields.py`, `build_context_width_splits.py`, `build_fullpool_ablation.py`, `tokenize_deberta_windows.py`, `build_long_window_data.py`, `record_v8_provenance.py` |
| **Models & trainers** | `train_context_student.py` (2×2 context × width Student), `train_context_deberta.py`, `train_deberta_width_matrix.py`, `train_window_width_student.py` (1024/512 vs 512/256), `byte_sequence_models.py` & `train_byte_sequence_models.py` (`ByteModel` mixers), `gram_sequence_models.py` & `train_gram_sequence_models.py` (`gram_cnn`, `gram_transformer`, `byte_cnn`, `byte_transformer`) |
| **Eval & benchmarks** | `eval_group_calibration.py`, `eval_paired_bootstrap.py`, `eval_pair_scores.py`, `eval_fold_stability.py`, `eval_diagnostics.py`, `eval_robustness.py`, `report_fullpool_ablation.py`, `compare_window_widths.py`, `archive_width_report.py`, `bench_window_cpu.py`, `bench_byte_models_cpu.py`, `report_byte_models.py`, `eval_gram_models.py`, `watch_gram_models.py` |

## 8. `context_shortcut/` — Paired Context-Shortcut Stress Test

Artifacts: `$WAFI_WORK/v8ctx`

| Script | Role |
| --- | --- |
| `build_context_pairs.py` | Data prep: build paired requests placing ordinary vs hostile values in the same field |
| `train_context_shortcut.py` | Trainer: compare `plain` (value only), `ctx` (full context), `nosib`, and `name` modes |
| `eval_context_pairs.py` | Eval: attacks-in-context & forged sibling fields vs gateway baseline |
| `eval_context_forging.py` | Eval: misplaced code & forged neighbors / content-type / path across all 4 modes |
| `check_context_leakage.py` | Diagnostic: check train/val pair overlap |

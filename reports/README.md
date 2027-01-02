# Evaluation Reports

Small, deterministic JSON evaluation reports committed for every trained model release:

- `waf_attack_evaluation_<version>.json`: `wafi-ml evaluate`. Every model on the same requests at the same request-level false-positive budget, with evasion tests. **Use this to compare versions.**
- [`waf_attack_final_v1.json`](waf_attack_final_v1.json): **the last word on the four training paths.** The best Student, CNN and Transformer on both halves of validation, hidden in padding, on the external suites, and their CPU time. See [docs/01](../docs/01-training-playbook.md#1-final-conclusions).
- [`waf_attack_data_versions_v1.json`](waf_attack_data_versions_v1.json): what each dataset version has in train and how long attacks and benign values are, from `experiments/data/count_dataset_versions.py`. Explained in [`docs/03`](../docs/03-data-journey.md).
- `waf_attack_short_values_v6.json`: `v6` before and after `scoring.min_value_chars`, on every exam except `eval_2026`.
- `tfidf_baseline_<snapshot>.json`: Fast CPU Char N-gram (3–5) TF-IDF QA baseline on `val`, `locked_holdout`, and `eval_temporal`.
- `waf_attack_teacher_<version>.json`: DeBERTa-v3-xsmall Teacher calibrated metrics (`locked_holdout`, `eval_temporal`, per-language recall, hard-benign FPR).
- `waf_attack_student_<version>.json`: Distilled Hashed N-gram MLP Student calibrated metrics + weights size.
- `waf_attack_ood_<version>.json`, `waf_attack_stress_<version>.json` (`v1`–`v3` only, superseded): HTTP request-level external benchmark results (`wafi_cve_pocs`, `httpparams`, `blazehttp`, `eval_temporal_cves`), thresholds come from `val`, so compare versions only after matching their request-level FPR.

Large weight binaries (`.safetensors`, `.npz`, `.pt`) are never committed to Git; store them under `checkpoints/` (gitignored) and publish via `wafi-ml publish-hf`.

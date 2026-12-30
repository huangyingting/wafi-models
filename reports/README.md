# Evaluation Reports

Small, deterministic JSON evaluation reports committed for every trained model release:

- `tfidf_baseline_<snapshot>.json`: Fast CPU Char N-gram (3–5) TF-IDF QA baseline on `val`, `locked_holdout`, and `eval_temporal`.
- `waf_attack_teacher_<version>.json`: DeBERTa-v3-xsmall Teacher calibrated metrics (`locked_holdout`, `eval_temporal`, per-language recall, hard-benign FPR).
- `waf_attack_student_<version>.json`: Distilled `<150 µs` Hashed N-gram MLP Student calibrated metrics + weights size.
- `waf_attack_ood_<version>.json`: Zero-shot HTTP request-level Track A OOD benchmark results (`wafi_cve_pocs`, `httpparams`, `blazehttp`, `eval_temporal_cves`), directly comparable to `wafi-datasets/baselines/LEADERBOARD.md`.

Large weight binaries (`.safetensors`, `.npz`, `.pt`) are never committed to Git; store them under `checkpoints/` (gitignored) and publish via `wafi-ml publish-hf`.

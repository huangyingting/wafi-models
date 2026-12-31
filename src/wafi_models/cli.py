"""Unified `wafi-ml` CLI entrypoint for training, evaluation & HF Hub publishing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from wafi_models.common.hf_publish import publish_model_hf
from wafi_models.waf_attack.baseline_tfidf import run_tfidf_baseline
from wafi_models.waf_attack.evaluate import run_evaluate, summarize
from wafi_models.waf_attack.selection import run_select, summarize_selection
from wafi_models.waf_attack.residual_tagger import run_tag_residual
from wafi_models.waf_attack.student_ngram_mlp import run_train_student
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


def _cmd_train_student(args: argparse.Namespace) -> int:
    root = _find_root()
    cfg = yaml.safe_load(Path(args.config).read_text("utf-8"))
    base_dir = cfg["output_dir"]
    for seed in args.seeds or [int(cfg["training"].get("seed", 1))]:
        cfg["training"]["seed"] = seed
        cfg["output_dir"] = f"{base_dir}/seed{seed}"
        rep = run_train_student(cfg, repo_root=root)
        print(json.dumps({k: rep[k] for k in ("version", "seed", "weights_mib", "temperature", "thresholds")}))
    return 0


def _model_dirs(items: List[str]) -> Dict[str, List[Path]]:
    models = {}
    for item in items:
        name, _, dirs = item.partition("=")
        models[name] = [s for d in dirs.split(",") for s in (sorted(Path(d).glob("seed*")) or [Path(d)])]
    return models


def _cmd_select(args: argparse.Namespace) -> int:
    print(summarize_selection(run_select(_model_dirs(args.models), data_dir=args.data_dir, out_path=args.out, formats=args.formats)))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    rep = run_evaluate(
        _model_dirs(args.models),
        datasets_repo=args.datasets_repo,
        raw_root=args.raw_root,
        engine_verdicts=args.engine_verdicts,
        engine=args.engine,
        out_path=args.out,
    )
    print(summarize(rep))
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
    p = argparse.ArgumentParser(prog="wafi-ml", description="WaFi Models training & evaluation CLI.")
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

    sp = sub.add_parser("train-student", help="Train the hashed n-gram Student, once per seed")
    sp.add_argument("--config", required=True)
    sp.add_argument("--seeds", type=int, nargs="*", help="Default: the seed in the config")
    sp.set_defaults(func=_cmd_train_student)

    sp = sub.add_parser("select", help="Choose between candidates on val, led by attacks from sources outside train")
    sp.add_argument("--models", nargs="+", required=True, metavar="NAME=DIR[,DIR]")
    sp.add_argument("--data-dir", type=Path, required=True)
    sp.add_argument("--formats", type=Path, help="wafi-datasets/registry/benign_formats.tsv: false alarms on ordinary formats")
    sp.add_argument("--out", type=Path, default=None)
    sp.set_defaults(func=_cmd_select)

    sp = sub.add_parser("evaluate", help="Compare models on the same requests at the same false-positive budget")
    sp.add_argument("--models", nargs="+", required=True, metavar="NAME=DIR[,DIR]", help="A DIR with seed*/ counts as one model")
    sp.add_argument("--datasets-repo", type=Path, required=True)
    sp.add_argument("--raw-root", type=Path, required=True)
    sp.add_argument("--engine-verdicts", type=Path, help="Output of `wafi-ds benchmark replay --save-verdicts`")
    sp.add_argument("--engine", default="wafi-semantic")
    sp.add_argument("--out", type=Path, default=None)
    sp.set_defaults(func=_cmd_evaluate)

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

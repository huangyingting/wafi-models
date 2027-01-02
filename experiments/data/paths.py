"""Shared paths and import setup for all experiment scripts."""
import glob
import hashlib
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("WAFI_WORK", "/data/wafi-work"))
DATASETS = Path(os.environ.get("WAFI_DATASETS", "/data/wafi-datasets"))
SPLITS = DATASETS / "artifacts/02_splits"
OUT = WORK / "student"

EXPERIMENT_SUBFOLDERS = ("data", "student", "cnn", "transformer", "distillation", "eval")


def add_experiment_paths():
    for folder in EXPERIMENT_SUBFOLDERS:
        path = str(EXPERIMENTS_ROOT / folder)
        if path not in sys.path:
            sys.path.append(path)


def add_dataset_packages():
    sys.path.append(str(DATASETS / "src"))
    sys.path.extend(glob.glob(str(DATASETS / ".venv/lib/python*/site-packages")))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


add_experiment_paths()

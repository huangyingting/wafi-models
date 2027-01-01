import glob
import hashlib
import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("WAFI_WORK", "/data/wafi-work"))
DATASETS = Path(os.environ.get("WAFI_DATASETS", "/data/wafi-datasets"))
SPLITS = DATASETS / "artifacts/02_splits"
OUT = WORK / "student"


def add_dataset_packages():
    sys.path.append(str(DATASETS / "src"))
    sys.path.extend(glob.glob(str(DATASETS / ".venv/lib/python*/site-packages")))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

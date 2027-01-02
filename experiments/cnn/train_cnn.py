"""Train a CNN recipe and compare it with the CNN champion. Same commands as `experiments/student/train_student.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401

from cnn_model import CHAMPION, OUT, CnnRecipe
from train_student import main

if __name__ == "__main__":
    main(CnnRecipe, CHAMPION, OUT)

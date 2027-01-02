"""Train a Transformer recipe and compare it with the champion of its path. Same commands as `experiments/student/train_student.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401

from train_student import main
from transformer_model import CHAMPION, OUT, TransformerRecipe

if __name__ == "__main__":
    main(TransformerRecipe, CHAMPION, OUT)

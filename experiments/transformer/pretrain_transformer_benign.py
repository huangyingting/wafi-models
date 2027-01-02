"""Teach a Transformer what normal content looks like before it sees a label. See `experiments/cnn/pretrain_cnn_benign.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401

from pretrain_cnn_benign import main
from transformer_model import CHAMPION, TransformerRecipe

if __name__ == "__main__":
    main(TransformerRecipe, CHAMPION)

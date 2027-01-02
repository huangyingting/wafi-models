"""Single-thread CPU time relative to the first Transformer, next to the best of the other paths. See `experiments/cnn/bench_cnn_cpu.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from transformer_model import OUT, TransformerRecipe
from cnn_model import OUT as CNN
from cnn_model import CnnRecipe
from paths import OUT as SHARED
from student_model import Recipe

from bench_cnn_cpu import main

if __name__ == "__main__":
    main(TransformerRecipe, OUT, "t0_start", [("t2_pad3", Recipe, SHARED), ("j2_shape_slide", CnnRecipe, CNN), ("u1_k2data", CnnRecipe, CNN)])

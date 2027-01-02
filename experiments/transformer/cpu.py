"""Single-thread CPU time relative to the first Transformer, next to the best of the other paths. See `experiments/cnn/cpu.py`."""
import sys
from pathlib import Path

from transformer import OUT, TransformerRecipe
from cnn import OUT as CNN
from cnn import CnnRecipe
from common import OUT as SHARED
from lib import Recipe

sys.path.insert(0, str(Path(__file__).parents[1] / "cnn"))  # the Student's folder has a cpu.py too
from cpu import main

if __name__ == "__main__":
    main(TransformerRecipe, OUT, "t0_start", [("t2_pad3", Recipe, SHARED), ("j2_shape_slide", CnnRecipe, CNN), ("u1_k2data", CnnRecipe, CNN)])

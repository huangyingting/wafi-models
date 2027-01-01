"""Single-thread CPU time relative to the first Transformer, next to the best CNN. See `experiments/cnn/cpu.py`."""
import sys
from pathlib import Path

from transformer import OUT, TransformerRecipe
from cnn import OUT as CNN
from cnn import CnnRecipe

sys.path.insert(0, str(Path(__file__).parents[1] / "cnn"))  # the Student's folder has a cpu.py too
from cpu import main

if __name__ == "__main__":
    main(TransformerRecipe, OUT, "t0_start", [("j2_shape_slide", CnnRecipe, CNN)])

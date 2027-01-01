"""Single-thread CPU time relative to the first Transformer, next to the best CNN. See `experiments/cnn/cpu.py`."""
from transformer import OUT, TransformerRecipe
from cnn import OUT as CNN
from cnn import CnnRecipe
from cpu import main  # the CNN path's: `transformer` puts that folder first on the path

if __name__ == "__main__":
    main(TransformerRecipe, OUT, "t0_start", [("j2_shape_slide", CnnRecipe, CNN)])

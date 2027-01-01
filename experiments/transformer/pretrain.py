"""Teach a Transformer what normal content looks like before it sees a label. See `experiments/cnn/pretrain.py`."""
from transformer import CHAMPION, TransformerRecipe
from pretrain import main  # the CNN path's: `transformer` puts that folder first on the path

if __name__ == "__main__":
    main(TransformerRecipe, CHAMPION)

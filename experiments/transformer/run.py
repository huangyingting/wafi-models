"""Train a Transformer recipe and compare it with the champion of its path. Same commands as `experiments/student/run.py`."""
from transformer import CHAMPION, OUT, TransformerRecipe
from run import main  # the Student path's runner: `cnn` puts its folder first on the path

if __name__ == "__main__":
    main(TransformerRecipe, CHAMPION, OUT)

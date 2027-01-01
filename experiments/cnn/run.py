"""Train a CNN recipe and compare it with the CNN champion. Same commands as `experiments/student/run.py`."""
from cnn import CHAMPION, OUT, CnnRecipe
from run import main  # the Student path's runner: `cnn` puts its folder first on the path

if __name__ == "__main__":
    main(CnnRecipe, CHAMPION, OUT)

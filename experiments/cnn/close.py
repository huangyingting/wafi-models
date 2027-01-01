"""The closing looks of the CNN path. `student:NAME` names a run of the Student path.

    close.py confirm CHAMPION student:a3_freq [OTHER ...]    one look at the confirmation half
    close.py external RUN ...                                external suites, never used to choose
"""
import sys

from cnn import OUT, CnnRecipe  # puts the Student path's folder on the path
from common import OUT as SHARED
from lib import Recipe


def find(name):
    if name.startswith("student:"):
        return name.removeprefix("student:"), SHARED / "runs", Recipe
    return name, OUT / "runs", CnnRecipe


if __name__ == "__main__":
    what = sys.argv.pop(1)
    if what == "confirm":
        from confirm import main
    else:
        assert what == "external", what
        from external import main
    main(find, OUT)

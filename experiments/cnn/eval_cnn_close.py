"""The closing looks of the CNN path. `student:NAME` names a run of the Student path.

    eval_cnn_close.py confirm CHAMPION student:a3_freq [OTHER ...]    one look at the confirmation half
    eval_cnn_close.py external RUN ...                                external suites, never used to choose
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from cnn_model import OUT, CnnRecipe
from paths import OUT as SHARED
from student_model import Recipe


def find(name):
    if name.startswith("student:"):
        return name.removeprefix("student:"), SHARED / "runs", Recipe
    return name, OUT / "runs", CnnRecipe


if __name__ == "__main__":
    what = sys.argv.pop(1)
    if what == "confirm":
        from eval_student_confirm import main
    else:
        assert what == "external", what
        from eval_student_external import main
    main(find, OUT)

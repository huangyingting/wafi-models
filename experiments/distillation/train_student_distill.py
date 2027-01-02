"""The Student path's runner for students with a teacher. Same commands as `experiments/student/train_student.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401

from paths import OUT as SHARED
from student_distill_model import OUT, DistillRecipe
from train_student import main

if __name__ == "__main__":
    start = OUT / "runs/t2_pad3"  # the Student path's champion is the student without a teacher
    if not start.exists():
        start.parent.mkdir(parents=True, exist_ok=True)
        start.symlink_to(SHARED / "runs/t2_pad3")
    main(DistillRecipe, Path(__file__).with_name("champion.json"), OUT)

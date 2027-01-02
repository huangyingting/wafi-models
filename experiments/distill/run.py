"""The Student path's runner for students with a teacher. Same commands as `student/run.py`."""
from distill import OUT, DistillRecipe  # puts the Student path's folder first on the path

from pathlib import Path

from common import OUT as SHARED
from run import main

if __name__ == "__main__":
    start = OUT / "runs/t2_pad3"  # the Student path's champion is the student without a teacher
    if not start.exists():
        start.parent.mkdir(parents=True, exist_ok=True)
        start.symlink_to(SHARED / "runs/t2_pad3")
    main(DistillRecipe, Path(__file__).with_name("champion.json"), OUT)

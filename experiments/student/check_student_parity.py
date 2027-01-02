"""The rewritten feature code must give the scores of the original `input512/student_raw` weights."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from paths import WORK, add_dataset_packages

add_dataset_packages()
import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import load_file

from student_model import DEVICE, Recipe, Student, Values

r = Recipe()
rows = pq.read_table(WORK / "input512/score.parquet", columns=["values"]).column(0).to_pylist()
raw = [v[0] for v in rows]
lengths = np.array([len(v) for v in raw])
values = Values(np.frombuffer(b"".join(raw), np.uint8), lengths, r)
for seed in (1, 2, 3):
    model = Student(r).to(DEVICE)
    state = load_file(WORK / f"input512/student_raw_{seed}.safetensors")
    state.pop("gate.scale.weight")
    model.load_state_dict(state)
    want = np.load(WORK / f"input512/student_raw_{seed}.npy")[:, 0]
    got = values.score(model, np.arange(len(raw)))
    ok = np.isfinite(want)
    print(seed, ok.sum(), "largest difference", np.abs(got - want)[ok].max())
    assert np.abs(got - want)[ok].max() < 1e-3

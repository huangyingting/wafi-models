"""Judge whole requests from the field vectors of a trained CNN. Same commands as the two files of the Student path.

    train_cnn_request_stage.py CNN_RUN NAME --seed 1
    train_cnn_request_stage.py judge NAME [--promote]
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
import cnn_model
import eval_student_request_stage
import train_student_request_stage


class Encoder(cnn_model.Cnn):
    """The field's outputs and the strongest features any of its positions shows."""

    @property
    def size(self):
        return 14 + self.r.width

    def forward(self, *inputs):
        x, owner, skip = self.encode(*inputs)
        total, peak = cnn_model.segments(x, owner, len(inputs[2]))
        if self.r.head != "local":
            skip = skip + self.head(torch.cat([total / inputs[2][:, None], peak], 1))
        if self.r.head != "pool":
            skip = skip + cnn_model.segments(self.local(x), owner, len(inputs[2]))[1]
        return torch.cat([skip, peak], 1)


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        del sys.argv[1]
        eval_student_request_stage.main(cnn_model.CHAMPION, cnn_model.OUT / "ledger.jsonl", cnn_model.OUT / "runs")
    else:
        train_student_request_stage.main(cnn_model.CnnRecipe, Encoder, cnn_model.OUT / "runs")

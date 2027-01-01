"""Judge whole requests from the field vectors of a trained CNN. Same commands as the two files of the Student path.

    whole.py CNN_RUN NAME --seed 1
    whole.py judge NAME [--promote]
"""
import sys

import torch

import cnn  # puts the Student path's folder on the path
import judge_request
import request


class Encoder(cnn.Cnn):
    """The field's outputs and the strongest features any of its positions shows."""

    @property
    def size(self):
        return 14 + self.r.width

    def forward(self, *inputs):
        x, owner, skip = self.encode(*inputs)
        total, peak = cnn.segments(x, owner, len(inputs[2]))
        if self.r.head != "local":
            skip = skip + self.head(torch.cat([total / inputs[2][:, None], peak], 1))
        if self.r.head != "pool":
            skip = skip + cnn.segments(self.local(x), owner, len(inputs[2]))[1]
        return torch.cat([skip, peak], 1)


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        del sys.argv[1]
        judge_request.main(cnn.CHAMPION, cnn.OUT / "ledger.jsonl", cnn.OUT / "runs")
    else:
        request.main(cnn.CnnRecipe, Encoder, cnn.OUT / "runs")

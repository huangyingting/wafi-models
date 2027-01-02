"""Record input, implementation and output identities without storing any HTTP content in the report.

Run extract.py val and extract.py train from wafi-datasets using WAFI_FIELDS_BIN.
In the wafi-models environment, run prepare.py, student.py, tokens.py, teacher.py,
measure.py, uncertainty.py, diagnostics.py and finally this script.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from build_context_width_splits import W
from eval_group_calibration import VARIANTS


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    data = W.parent / "v7/ml_v34"
    raw = Path("../wafi-datasets/artifacts/02_splits")
    fields = Path(os.environ["WAFI_FIELDS_BIN"])
    inputs = [data/"manifest.json", fields]
    for split in ("train","val"):
        inputs.extend(sorted(data.glob(split+"-*.parquet")))
        inputs.extend(raw/split/(stem+".jsonl.zst") for stem in ("benign_full","benign_hard","attacks_in_scope"))
    report = {
        "dataset_snapshot_id":"20261231_v3.4",
        "sources":{d:subprocess.check_output(["git","-C",f"../{d}","rev-parse","HEAD"],text=True).strip()
                   for d in ("wafi","wafi-models","wafi-datasets")},
        "input_sha256":{"/".join(p.parts[-2:]):digest(p) for p in inputs},
        "stage_sha256":{p.name:digest(p) for p in sorted(W.glob("*.parquet"))},
        "code_sha256":{p.name:digest(p) for p in sorted(W.glob("*.py"))},
        "nominal_fpr":[.001,.005], "seeds":[1,2,3], "student_windows_bytes":[128,512],
        "teacher_model":"microsoft/deberta-v3-xsmall", "teacher_tokens_including_context":512,
        "python":sys.version.split()[0], "pytorch":torch.__version__, "numpy":np.__version__,
        "gpu":torch.cuda.get_device_name(),
        "notes":[
            "Pilot, not a release. Gold from the frozen gateway export; only matched unaugmented values.",
            "Input names and target fields are as emitted by the gateway, not complete semantic parses.",
            "Other field identifiers are masked; operator words and a lexical type hint remain.",
            "Student prefix uses the window's outline; Teacher repeats the view's initial outline.",
            "All performance figures use validation. Threshold groups do not enter scoring.",
            "Curve summaries are descriptive, not operational thresholds. Exact score ties stay together in deployment metrics.",
            "Model scores are logits, not calibrated probabilities; no gateway enforcement changes.",
        ],
    }
    if "--inputs" not in sys.argv:
        outputs = [W/f"{name}_{seed}.{suffix}" for name in VARIANTS for seed in (1,2,3) for suffix in ("npy","safetensors")]
        outputs.extend(W/f"{stem}.json" for stem in ("design","performance","diagnostics","curves","intervals"))
        report["output_sha256"]={p.name:digest(p) for p in outputs}
    (W/"provenance.json").write_text(json.dumps(report,indent=2)+"\n")
    print("hashed",len(inputs),"inputs and",len(report.get("output_sha256",{})),"outputs")


if __name__=="__main__":
    main()

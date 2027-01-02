"""Freeze the exact sources and input policy. Do not package raw requests, paths or weights."""
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
from build_512b_windows import OUT, OLD, sha


def record():
    gateway = Path("/data/wafi")
    source = json.loads((OLD/"provenance.json").read_text())
    design = json.loads((OUT/"design.json").read_text())
    assert source["dataset_snapshot_id"] == design["dataset_snapshot_id"]
    for repo,digest in source["sources"].items():
        assert subprocess.check_output(["git","-C",f"/data/{repo}","rev-parse","HEAD"],text=True).strip() == digest
    paths = subprocess.check_output(["git","-C",gateway,"diff","--name-only","--","crates/wafi-inspect"],text=True).splitlines()
    paths.append("crates/wafi-inspect/src/fields/structure.rs")
    parity = json.loads((OUT/"binary_parity.json").read_text())
    assert parity["final"] == sha(gateway/"target/gate/examples/classifier_fields")
    assert parity["training"] == sha(OUT/"classifier_fields")
    for name in ("student","sequence","teacher"):
        checks = json.loads((OUT/f"{name}_cache.json").read_text())
        for file,digest in checks.items():
            assert sha(OUT/file)==digest
    from transformers import AutoConfig
    from huggingface_hub import hf_hub_download
    cfg = AutoConfig.from_pretrained("microsoft/deberta-v3-xsmall",local_files_only=True)
    snapshot = Path(hf_hub_download("microsoft/deberta-v3-xsmall","config.json",local_files_only=True)).parent
    files = {p.name:sha(p) for p in snapshot.iterdir() if p.is_file() and p.suffix in (".json",".model",".safetensors",".bin")}
    doc = dict(dataset_snapshot_id=design["dataset_snapshot_id"],source=source["sources"],
        original_files=source["input_sha256"],gateway_sha256={p:sha(gateway/p) for p in paths},
        parity=parity,design=design,experiment_sha256={p.name:sha(p) for p in sorted(OUT.iterdir())
            if p.suffix in (".py",".sh") or p.name.endswith("_cache.json")},
        python=platform.python_version(),packages={p:importlib.metadata.version(p)
            for p in ("torch","transformers","safetensors","numpy","pyarrow")},
        teacher=dict(base="microsoft/deberta-v3-xsmall",revision=snapshot.name,sha256=files,depth=cfg.num_hidden_layers,
                     heads=cfg.num_attention_heads,hidden=cfg.hidden_size,window="512 bytes then 510-token chunks + CLS/SEP; no discarded tail"),
        source_policy="Natural train only; original label rejoined unambiguously; no augmented copies. No labeled neighbor propagation. No exam.",
        heldout_policy="Same validation request groups, all eligible fields. 970 attack requests from three unseen sources. Long >512 and >1024 measured on raw parsed field bytes.",
        architecture="Student: 2-5 gram 64d sum/max. CNN: 3 residual dilations 1/2/4. Transformer: 2 layers, 4 heads. Both use 32d ordered grams, 8 starts per patch, 96d state.",
        conditioning="Window gate initialized at identity; per-coordinate change <=25%, dropout 35%. No source, host, user-agent or arbitrary field name added to another field.",
        modes={"raw":"parsed bytes only","decode":"parsed and independent additional views + view ID",
               "type":"decode plus role and scalar kind","local":"type plus anonymized path, repeated-key order and XML reference marker"},
        optimization="3 epochs; seeds 1,2,3; 434 common optimizer steps per epoch, same permutations, 14 heads; architecture-specific peak learning rate.",
        output={"report.json":"live; complete only when all 21 trainings, evaluations and CPU samples available",
                "folds.json":"5-fold benign-group stability (secondary, Student only)",
                "fusion.json":"post-hoc pooling diagnostic on Student, not a new operating threshold"},
        resume="bash resume.sh teacher | sequence | ablation | monitor (separate invocations; launch monitor last)")
    (OUT/"provenance.json").write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    record()

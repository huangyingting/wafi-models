"""What `train` held in each dataset version, counted in one way. Writes `reports/waf_attack_data_versions_v1.json`.

    uv run --no-sync python experiments/data/count_dataset_versions.py v3.0=DIR v3.1=DIR ...

Each DIR is an exported `semantic_cascade_v1` folder. Of the values, only the `train` files are opened, and only counts are
written. The shortcut numbers come from the `shortcut_audit.json` that each export carries.
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / "wafi-datasets/src"))

import pyarrow.parquet as pq
from wafi_datasets.pipeline.ml_export import attack_shape
from wafi_datasets.pipeline.quality import _ORDINARY_FORMATS

AUDIT = {
    "place_only_auc": "metadata_auc_slot_method_only",
    "length_only_train_auc": "length_only_train_auc",
    "length_only_exam_auc": "length_only_holdout_auc",
    "auc_if_parameter_names_were_shown": "metadata_auc_if_param_key_included",
}
COLUMNS = ["value", "label", "langs", "source", "is_augmented"]


def largest(rows):
    return [[s, n, round(100 * n / len(rows), 1)] for s, n in collections.Counter(r["source"] for r in rows).most_common(3)]


def count(folder):
    rows = [r for f in sorted(Path(folder).glob("train-*.parquet")) for r in pq.read_table(f, columns=COLUMNS).to_pylist()]
    benign = [r for r in rows if r["label"] == 0]
    attacks = [r for r in rows if r["label"] == 1 and not r["is_augmented"]]
    audit = json.loads((Path(folder) / "shortcut_audit.json").read_text())
    shapes = collections.defaultdict(set)
    for r in attacks:
        for lang in r["langs"]:
            shapes[lang].add(attack_shape(r["value"]))
    return {
        "benign": len(benign),
        "attacks": len(attacks),
        "augmented_attacks": len(rows) - len(benign) - len(attacks),
        "benign_sources": len({r["source"] for r in benign}),
        "attack_sources": len({r["source"] for r in attacks}),
        "largest_benign_sources": largest(benign),
        "largest_attack_sources": largest(attacks),
        "attack_shapes": {k: len(v) for k, v in sorted(shapes.items())},
        "formats_benign_attack": {n: [sum(f(r["value"]) for r in part) for part in (benign, attacks)] for n, f in _ORDINARY_FORMATS.items()},
        "benign_numbers": sum(r["value"].strip().isdigit() for r in benign),
        "benign_up_to_8_characters": sum(len(r["value"]) <= 8 for r in benign),
        "attacks_over_512_bytes": sum(len(r["value"].encode()) > 512 for r in attacks),
        "shortcut_audit": {k: audit[v] for k, v in AUDIT.items()},
    }


if __name__ == "__main__":
    versions = {name: count(folder) for name, folder in (a.split("=", 1) for a in sys.argv[1:])}
    note = ("Counts of the `train` files of each version, with today's rules for shapes and formats. An attack of several classes counts in each. "
            "Versions before v3.0 were not kept as files; their numbers are in the dataset card and the commit messages of wafi-datasets.")
    report = {"model_family": "waf_attack", "artifact": "data_versions", "version": 1, "note": note, "versions": versions}
    out = ROOT / "reports/waf_attack_data_versions_v1.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(out.relative_to(ROOT))

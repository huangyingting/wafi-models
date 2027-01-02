"""Prepare immutable ragged arrays. Feature extraction fits the vocabulary on train only."""
from build_512b_windows import OUT, read, sha, windows, eligible
from models_four_families import BASE, encode
import json
import sys
import numpy as np


def build(arch, split, rows):
    tokenizer = None
    if arch == "teacher":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
        assert tokenizer.pad_token_id == 0
    grams, lengths, codes, counts, prefix, raw = [], [], [], [], [], []
    for i in range(0,len(rows),512):
        batch = rows[i:i+512]
        blocks = [list(windows(r)) for r in batch]
        inputs = [item for block in blocks for item in block]
        features = list(encode(arch,inputs,tokenizer))
        if len(features) == len(inputs):
            sizes = [1]*len(inputs)
        else:
            sizes = [len(list(encode(arch,[item],tokenizer))) for item in inputs]
            assert sum(sizes)==len(features)
        j = 0
        for block in blocks:
            counts.append(sum(sizes[j:j+len(block)]))
            for k, (desc, _) in enumerate(block):
                first = k==0 or desc != block[k-1][0]
                prefix.extend([first]*sizes[j])
                raw.extend([desc.startswith("raw ")]*sizes[j])
                j += 1
        grams.append(np.concatenate([v for v,m in features]))
        lengths.extend(len(v) for v,m in features)
        codes.extend(m for v,m in features)
    assert sum(counts) == len(codes) == len(prefix) == len(lengths) and min(counts)>0
    assert min(lengths)>0 and (arch!="teacher" or max(lengths)<=512)
    path = OUT / f"{arch}_{split}.npz"
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, data=np.concatenate(grams), lengths=np.array(lengths), codes=np.array(codes,np.int32),
                 counts=np.array(counts), prefix=np.array(prefix), raw=np.array(raw),
                 active=np.array([eligible(r) for r in rows]), labels=np.array([r.get("label",0) for r in rows]),
                 masks=np.array([r.get("mask",0) for r in rows]))
    path.with_suffix(".tmp").replace(path)
    print(path.name,len(rows),len(lengths),sum(lengths),max(lengths),max(counts),flush=True)
    return sha(path)


if __name__ == "__main__":
    lock = json.loads((OUT/"design.json").read_text())
    for file, digest in lock["input_sha256"].items():
        assert sha(OUT/file) == digest
    fit, score = read("fit"),read("score")
    terms = sorted({v for r in fit for v in [*r["meta"][1:],*r["paths"]] if v})
    vocab = {k:j for j,k in enumerate(terms,1)}
    (OUT/"vocab.json").write_text(json.dumps(vocab,indent=2))
    for arch in sys.argv[1:]:
        checks = {f"{arch}_{k}.npz":build(arch,k,x) for k,x in (("fit",fit),("score",score))}
        checks.update({k:sha(OUT/k) for k in ("net.py","cache.py","vocab.json","design.json")})
        (OUT/f"{arch}_cache.json").write_text(json.dumps(checks,indent=2))

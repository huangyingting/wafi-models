"""Tokenize every normalized view offline; keep all windows and repeat context on each."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from build_context_width_splits import W, read, local

BASE = "microsoft/deberta-v3-xsmall"


def encode(tok, rows):
    def ids(batch):
        return tok(batch, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    for i in range(0, len(rows), 512):
        items = [(j,v,local(row,v)) for j,row in enumerate(rows[i:i+512], i) for v in row["views"]]
        desc = ids([t[2] for t in items])
        text = ids([t[1] for t in items])
        for (owner,_,_), d, x in zip(items, desc, text, strict=True):
            head = [tok.cls_token_id, *d[:64], tok.sep_token_id]
            width = 511-len(head)
            start = 0
            while True:
                yield {"owner":owner, "ids":head+x[start:start+width]+[tok.sep_token_id]}
                if start+width >= len(x):
                    break
                start += width-64


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    assert tokenizer.pad_token_id == 0
    for name in ("fit","score"):
        rows = read(name)
        data = list(encode(tokenizer,rows))
        counts = np.bincount([x["owner"] for x in data])
        sizes = [len(x["ids"]) for x in data]
        assert len(counts)==len(rows) and counts.min()>=1 and max(sizes)<=512
        print(name, len(rows), len(data), sum(sizes), "tokens", max(sizes), "max", counts.max(), "max bags", flush=True)
        pq.write_table(pa.Table.from_pylist(data),W/(name+"_tokens.parquet"),compression="zstd")

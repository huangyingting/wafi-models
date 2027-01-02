"""Local-only external datasets. No sockets, no public release holdouts."""
import csv,re,subprocess,sys,hashlib,urllib.parse
from collections import Counter
from freeze_shell_cascade import DS,P,TEST,sha

sys.path.extend([str(DS/"src"),str(DS/".venv/lib/python3.12/site-packages")])
from wafi_datasets.core.io_zstd import iter_jsonl_zst
from wafi_datasets.core.http_wire import normalize_http_bytes,strip_anon_tokens


def cases(which):
    if which=="temporal":
        for r in iter_jsonl_zst(DS/"artifacts/02_splits/eval_temporal/attacks_in_scope.jsonl.zst"):
            assert r["eval_split"]=="eval_temporal"
            if r["expected_langs"]==["shell"] and r["label"]=="attack":
                yield "temporal_shell",r,r["construct_grade"]
    elif which=="params":
        path=TEST/"attackset/httpparams-full.csv"
        assert sha(path)=="a4e62ba13435ad3dd583c5790db2175629020fc41c56e1b26baa02a9ae45f03d"
        with path.open(encoding="utf8",newline="") as stream:
            for x in csv.DictReader(stream):
                kind=x["attack_type"]
                if (kind,x["label"]) not in {("cmdi","anom"),("norm","norm")}:continue
                # Same HTTP wrapper as the public benchmark adapter.
                q=urllib.parse.quote(x["payload"],safe="")
                wire=f"GET /search?q={q} HTTP/1.1\r\nHost: bench.test\r\nUser-Agent: Mozilla/5.0\r\n\r\n".encode("ascii")
                yield ("params_shell" if kind=="cmdi" else "params_normal"),wire,""
    elif which=="csic":
        path=TEST/"attackset/csic-normal-test.txt"
        assert sha(path)=="f05dfc312d5d14fd1ed8371de27a9e4deab3dc09265f5d7f9df2643df8385089"
        raw=path.read_bytes()
        # The CSIC export uses different record separators after GET and POST.
        starts=[m.start() for m in re.finditer(rb"(?m)^(?:GET|POST|PUT|HEAD) [^\r\n]* HTTP/1\.[01]\r?$",raw)]
        assert len(starts)==36000 and starts[0]==0,len(starts)
        for start,end in zip(starts,starts[1:]+[len(raw)],strict=True):
            yield "csic_normal",raw[start:end].rstrip(b"\r\n"),""
    elif which=="blaze":
        root=TEST/"blazehttp"
        commit="afc88a94d03db1cd52156c34c3c9c58053c9f658"
        listing=subprocess.check_output(["git","ls-tree","-r",commit,"--","testcases"],cwd=root)
        ids=[line.split()[2] for line in listing.splitlines() if line.endswith(b".white")]
        assert len(ids)==33219
        with subprocess.Popen(["git","cat-file","--batch"],cwd=root,stdin=-1,stdout=-1) as p:
            for oid in ids:
                p.stdin.write(oid+b"\n")
                p.stdin.flush()
                name,kind,n=p.stdout.readline().split()
                assert name==oid and kind==b"blob"
                raw=p.stdout.read(int(n))
                assert p.stdout.read(1)==b"\n" and len(raw)==int(n)
                yield "blaze_white",raw,""
        assert p.returncode==0
    else:raise ValueError(which)


if __name__=="__main__":
    for suite in sys.argv[1:]:
        c=Counter()
        n=0
        for name,raw,grade in cases(suite):
            c[name]+=1
            if isinstance(raw,bytes):n+=len(raw)
        print(suite,c,n,flush=True)

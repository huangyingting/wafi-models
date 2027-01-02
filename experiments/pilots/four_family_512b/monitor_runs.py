"""Rebuild the aggregate-only val report at each atomic checkpoint; exit with the producers."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from build_512b_windows import OUT, SEEDS
from eval_four_families import NAMES, evaluate


def running(key):
    with (OUT/(key+".lock")).open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def collect():
    last = None
    failures = set()
    while True:
        ready = {(name,s) for name in NAMES for s in SEEDS if (OUT/f"{name}_{s}.json").exists()}
        if ready != last:
            needed = [name for name in NAMES if (name,1) in ready and not (OUT/f"{name}_cpu.json").exists()
                      and name not in failures]
            for name in needed:
                code = subprocess.run(
                    [sys.executable, "-u", str(Path(__file__).with_name("bench_four_families_cpu.py")), name],
                    cwd=OUT,
                ).returncode
                if code:
                    failures.add(name)
            evaluate()
            last = ready
            print("finished",len(ready),"of",len(SEEDS)*len(NAMES),"CPU errors",sorted(failures),flush=True)
            if json.loads((OUT/"report.json").read_text())["complete"]:
                return
        if not any(running(key) for key in ("teacher","sequence","ablation")):
            if any((OUT/f"{name}_{s}.json").exists() and (name,s) not in ready for name in NAMES for s in SEEDS):
                continue
            raise RuntimeError(f"Missing results: {sorted(set((n,s) for n in NAMES for s in SEEDS)-ready)}; CPU errors {failures}")
        time.sleep(20)


if __name__=="__main__":
    collect()

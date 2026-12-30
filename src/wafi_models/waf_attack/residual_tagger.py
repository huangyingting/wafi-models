"""Generate `wafi-semantic` residual verdicts over ML `train` rows for complementary training.

Starts a local `wafi-gateway` instance with `semantic = true` (CRS off) against a dummy
200-OK backend, replays each unique `train` value over concurrent HTTP/1.1 connections,
and records:
  - `missed_attack_value_shas`: attacks that `wafi-semantic` allowed (200) -> upweight in ML!
  - `fp_benign_value_shas`: benign values that `wafi-semantic` blocked (403) -> upweight in ML!

Optional local enrichment: public `wafi-datasets` remains 100% reproducible without `wafi`,
while `wafi-models v3` uses this file to specialize on `wafi-semantic`'s exact blind spots.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from wafi_models.common.data import load_ml_split


class _OkHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _ok(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _ok

    def log_message(self, _fmt: str, *_args: Any) -> None:
        return


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_port(port: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"wafi-gateway did not listen on 127.0.0.1:{port} within {timeout}s")


def _probe_value(conn: http.client.HTTPConnection, row: Dict[str, Any]) -> Tuple[int, str, int]:
    """Send one value through `wafi-gateway` in its exact HTTP surface and return `(label, vsha, status)`."""
    surf = str(row.get("surface") or "query").lower()
    method = str(row.get("method") or "GET").upper()
    if method not in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"):
        method = "POST"
    val = str(row.get("value") or "")[:4096]
    # Keep header/URI lines HTTP/1.1 wire-valid so we measure semantic verdict, not 400 parse errors
    val_oneline = val.replace("\r", " ").replace("\n", " ")

    headers = {"Host": "bench.local", "Connection": "keep-alive"}
    path = "/probe"
    body: bytes = b""

    if surf == "uri_path":
        p = val_oneline if val_oneline.startswith("/") else "/" + val_oneline
        path = urllib.parse.quote(p, safe="/:@!$&'()*+,;=-._~?%")[:2048]
    elif surf == "query":
        path = "/probe?p=" + urllib.parse.quote(val_oneline, safe="%")[:2048]
    elif surf == "cookie":
        headers["Cookie"] = f"c={val_oneline[:1536]}"
    elif surf == "header":
        headers["X-Probe"] = val_oneline[:1536]
    elif surf == "body_arg":
        method = "POST"
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        body = ("p=" + urllib.parse.quote(val, safe="%")).encode("utf-8", "replace")
    else:
        method = "POST"
        headers["Content-Type"] = "text/plain"
        body = val.encode("utf-8", "replace")

    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        resp.read()
        status = int(resp.status)
    except Exception:
        conn.close()
        status = 0
    return int(row["label"]), str(row["value_sha256"]), status


def run_tag_residual(
    *,
    data_dir: Path,
    wafi_gateway_bin: Path,
    out_path: Path,
    workers: int = 32,
) -> Dict[str, Any]:
    if not wafi_gateway_bin.is_file():
        raise FileNotFoundError(f"wafi-gateway binary not found: {wafi_gateway_bin}")
    t0 = time.monotonic()
    train_rows = load_ml_split(data_dir=data_dir, hf_repo=None, split="train")
    # Deduplicate by value_sha256 so each unique string is probed once
    unique_rows: Dict[str, Dict[str, Any]] = {}
    for r in train_rows:
        vsha = str(r.get("value_sha256") or "")
        if vsha and vsha not in unique_rows:
            unique_rows[vsha] = r
    items = list(unique_rows.values())
    print(f"[residual] probing {len(items):,} unique train values via {wafi_gateway_bin} (workers={workers})", flush=True)

    backend_port = _pick_free_port()
    listen_port = _pick_free_port()
    admin_port = _pick_free_port()

    srv = ThreadingHTTPServer(("127.0.0.1", backend_port), _OkHandler)
    srv_thr = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thr.start()

    gw_proc = None
    try:
        with tempfile.TemporaryDirectory(prefix="wafi_residual_") as tmp:
            work = Path(tmp)
            tok_f = work / "admin.token"
            tok_f.write_text("residual-bench-token-0123456789abcdef\n", "utf-8")
            os.chmod(tok_f, 0o600)
            keys_f = work / "keys.json"
            subprocess.run(
                [str(wafi_gateway_bin), "keys", "--file", str(keys_f), "create", "--name", "bench"],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            sem_conf = work / "semantic.conf"
            sem_conf.write_text(
                "SecRuleEngine On\n"
                "SecRequestBodyAccess On\n"
                "SecRule REQUEST_URI|ARGS|REQUEST_HEADERS:X-Probe|REQUEST_COOKIES|REQUEST_BODY "
                '"@detectSemantic medium decode" "id:990001,phase:2,t:none,deny,status:403"\n',
                "utf-8",
            )

            sec_toml = work / "security-block.toml"
            sec_toml.write_text('[defaults]\nwaf = { mode = "block" }\n', "utf-8")

            def _write_toml(with_name: bool, use_semantic_key: bool, use_sec_policy: bool) -> None:
                name_line = 'name = "bench"\n' if with_name else ""
                waf_body = "semantic = true\n" if use_semantic_key else f'rules = ["{sem_conf}"]\n'
                mode_line = "" if use_sec_policy else 'mode = "block"\n'
                sec_block = f'\n[security]\npolicy_file = "{sec_toml}"\n' if use_sec_policy else ""
                toml_f.write_text(
                    f'listen = "127.0.0.1:{listen_port}"\n'
                    f'admin_listen = "127.0.0.1:{admin_port}"\n'
                    f'admin_token_file = "{tok_f}"\n'
                    f'keys_file = "{keys_f}"\n'
                    f"max_body_bytes = 16777216\n\n"
                    f"[edge]\n"
                    f"requests_per_minute_per_ip = 1000000000\n"
                    f"max_connections = 1000000\n"
                    f"max_connections_per_ip = 1000000\n\n"
                    f"[waf]\n"
                    f"{mode_line}"
                    f"{waf_body}"
                    f"{sec_block}\n"
                    f"[[sites]]\n"
                    f"{name_line}"
                    f'kind = "proxy"\n'
                    f'upstreams = ["http://127.0.0.1:{backend_port}"]\n',
                    "utf-8",
                )

            toml_f = work / "wafi.toml"
            ok_cfg = False
            for with_name, use_sem, use_sec in (
                (True, True, True),
                (True, True, False),
                (False, True, False),
                (True, False, False),
                (False, False, False),
            ):
                _write_toml(with_name=with_name, use_semantic_key=use_sem, use_sec_policy=use_sec)
                chk = subprocess.run(
                    [str(wafi_gateway_bin), "check", "--config", str(toml_f)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                )
                if chk.returncode == 0:
                    ok_cfg = True
                    break
            if not ok_cfg:
                raise RuntimeError(f"wafi-gateway rejected all config schemas: {chk.stderr.decode('utf-8', 'replace')}")
            gw_proc = subprocess.Popen(
                [str(wafi_gateway_bin), "serve", "--config", str(toml_f)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            _wait_port(listen_port)

            chunk_sz = max(1, (len(items) + workers - 1) // workers)
            chunks = [items[i : i + chunk_sz] for i in range(0, len(items), chunk_sz)]

            def _worker(sub: List[Dict[str, Any]]) -> Tuple[List[str], List[str], int, int, int]:
                conn = http.client.HTTPConnection("127.0.0.1", listen_port, timeout=5)
                missed_a: List[str] = []
                fp_b: List[str] = []
                atk_n = ben_n = err_n = 0
                try:
                    for row in sub:
                        lbl, vsha, st = _probe_value(conn, row)
                        if st == 0:
                            err_n += 1
                            conn = http.client.HTTPConnection("127.0.0.1", listen_port, timeout=5)
                            continue
                        blocked = st in (403, 406, 429)
                        if lbl == 1:
                            atk_n += 1
                            if not blocked and st == 200:
                                missed_a.append(vsha)
                        else:
                            ben_n += 1
                            if blocked:
                                fp_b.append(vsha)
                finally:
                    conn.close()
                return missed_a, fp_b, atk_n, ben_n, err_n

            missed_shas: Set[str] = set()
            fp_shas: Set[str] = set()
            tot_atk = tot_ben = tot_err = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                for ma, fb, an, bn, en in ex.map(_worker, chunks):
                    missed_shas.update(ma)
                    fp_shas.update(fb)
                    tot_atk += an
                    tot_ben += bn
                    tot_err += en
    finally:
        if gw_proc is not None and gw_proc.poll() is None:
            gw_proc.terminate()
            try:
                gw_proc.wait(timeout=5)
            except Exception:
                gw_proc.kill()
        srv.shutdown()

    elapsed = round(time.monotonic() - t0, 2)
    doc = {
        "engine": "wafi-semantic",
        "elapsed_sec": elapsed,
        "unique_probed": len(items),
        "attacks_probed": tot_atk,
        "benign_probed": tot_ben,
        "conn_errors": tot_err,
        "missed_attack_count": len(missed_shas),
        "missed_attack_rate_pct": round(len(missed_shas) * 100.0 / max(1, tot_atk), 2),
        "fp_benign_count": len(fp_shas),
        "fp_benign_rate_pct": round(len(fp_shas) * 100.0 / max(1, tot_ben), 3),
        "missed_attack_value_shas": sorted(missed_shas),
        "fp_benign_value_shas": sorted(fp_shas),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", "utf-8")
    summary = {k: v for k, v in doc.items() if not k.endswith("_shas")}
    print(f"[residual] DONE -> {out_path}: {summary}", flush=True)
    return summary

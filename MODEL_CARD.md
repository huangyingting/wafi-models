# WaFi Model Card — `wafi-attack` Family (`v1`)

## Overview

The **`wafi-attack`** model family provides calibrated, low-FPR HTTP payload attack scoring
for WaFi's layered WAF cascade (`wafi-semantic` → `wafi-attack-student` → `wafi-guard`):

| Tier | Model | Format | Target Latency | Footprint |
| --- | --- | --- | --- | --- |
| **Stage 2a (Hot Path)** | `wafi-attack-student-v1` | SafeTensors (`f16`) | `< 150 µs` / value (CPU) | `~6.0 MiB` |
| **Stage 2b (Gray Zone)** | `wafi-attack-teacher-v1` (`DeBERTa-v3-xsmall`) | SafeTensors (`wafi-guard`) | `~2–5 ms` / value (CPU `f16`/`int8`) | `~44–88 MiB` |

## Training Data & Leakage Guarantees

- **Dataset**: [`huangyingting/wafi-datasets`](https://huggingface.co/datasets/huangyingting/wafi-datasets) snapshot `20261230_v1.2`, profile `semantic_cascade_v1`.
- **Zero Track A Leakage**: `wafi_cve_pocs`, `httpparams`, `blazehttp`, and `eval_temporal_cves` (2025–2026 CVEs) are strictly excluded from all training/validation shards.
- **Shortcut Purification (`v1.2`)**:
  - Slot-method metadata AUC: `0.5271` (random = `0.50`)
  - Length-only holdout AUC: `0.5023` (random = `0.50`)
  - Boilerplate header label leaks in attacks: `0`
  - Value SHA-256 train-vs-eval overlap: `0`

## Output Semantics & Calibration

- Both models are temperature-scaled strictly on the `val` split and ship explicit operating thresholds for `FPR <= 0.1%`, `FPR <= 0.5%`, and `FPR <= 1.0%`.
- Primary output is a continuous calibrated probability `p ∈ [0, 1]` mapped to a `0..100` Attack Score, accompanied by 13 independent multi-label language scores (`SQL`, `LOOKUP`, `PATH`, `XSS`, `SHELL`, `TEMPLATE`, `NOSQL`, `SSRF`, `XML`, `DESER`, `LDAP`, `XPATH`, `CODE`).
- **Deployment guidance**:
  1. Decode boundedly first (`wafi-semantic::decode`) before ML scoring so encoded benign values do not trigger false positives and multi-encoded attacks are normalized.
  2. Use sliding windows (`split_windows_model_input` / `wafi-guard` `window=510, overlap=64`) on payloads longer than `1024` bytes to eliminate large-payload tail-hiding.
  3. Calibrate thresholds per traffic channel/endpoint; never apply a hard-coded `0.5` cutoff across heterogeneous channels.

## Intended Use & Limitations

- Designed to complement — not replace — deterministic semantic parsers (`wafi-semantic`), OWASP CRS rules, and OpenAPI `ApiContract` authorization checks (IDOR / BOPLA business fields such as `paid` or `emailVerified`).
- Quoted-attack benign traffic (security tickets, WAF rule editors, code review comments) should be exempted by route policy or routed through Stage 2b with calibrated route thresholds.

## Evaluation Reports

Verified results on `huangyingting/wafi-datasets` snapshot `20261230_v1.2` (full JSON in [`reports/`](reports/README.md)):

### Blind Value-Level Splits (`val`-calibrated thresholds)

| Model | `locked_holdout` ROC-AUC | `locked_holdout` Recall @ 0.1% / 0.5% val FPR | `locked_holdout` Hard-Benign FPR @ 0.1% | `eval_temporal` (2025–2026 CVEs) Recall @ 0.1% / 0.5% |
| --- | ---: | ---: | ---: | ---: |
| `wafi-attack-student-v1` (6.01 MiB `f16`) | `0.99861` | `95.37%` / `98.00%` | `0.066%` | `69.60%` (0.0% FPR) / `83.20%` (1.5% FPR) |
| `wafi-attack-teacher-v1` (`DeBERTa-v3-xsmall`) | `0.99907` | `98.79%` / `99.25%` | `0.354%` | `88.27%` (1.5% FPR) / `94.80%` (6.2% FPR) |

### Zero-Shot Track A HTTP Request-Level OOD Benchmarks

| Benchmark (100% Unseen) | `wafi-attack-student-v1` (0.1% / 0.5% val FPR) | `wafi-attack-teacher-v1` (0.1% / 0.5% val FPR) |
| --- | --- | --- |
| `eval_temporal_cves` (1,007 2025–2026 CVEs) | `68.22%` / `80.54%` TPR | **`79.94%` / `86.20%` TPR** |
| `httpparams` (2,500 atk / 2,500 ben) | `80.88% @ 0.04% FPR` / `96.80% @ 0.52% FPR` | **`97.36% @ 0.24% FPR`** / `98.68% @ 1.08% FPR` |
| `blazehttp` (658 atk / 4,342 ben) | **`75.53% @ 0.35% FPR`** / `85.41% @ 3.04% FPR` | `81.00% @ 2.58% FPR` / `87.39% @ 6.36% FPR` |
| `wafi_cve_pocs` (35 atk / 6 ben) | `68.57% @ 0.00% FPR` / `80.00% @ 33.33% FPR` | `82.86% @ 16.67% FPR` / `85.71% @ 16.67% FPR` |

### Pure-Rust `wafi-guard` Native CPU Verification (`wafi-attack-teacher-v1`)

- Load time: `418 ms` (AVX-512 `x86-64-v4` SIMD, zero Python/ONNX runtime)
- Single-value CPU latency (4 threads): **`4.5–8.9 ms` (`f16`)**, **`3.2–5.4 ms` (`int8`)**
- `f16` vs `int8` probability parity on verification inputs: `<= 0.00024` delta.


# WaFi Model Card — `wafi-attack` Family (`v2` current / `v1` archived)

## Overview

The **`wafi-attack`** model family provides calibrated, low-FPR HTTP payload attack scoring
for WaFi's layered WAF cascade (`wafi-semantic` → `wafi-attack-student` → `wafi-guard`):

| Tier | Model | Format | Target Latency | Footprint |
| --- | --- | --- | --- | --- |
| **Stage 2a (Hot Path)** | `wafi-attack-student-v2` (byte 2/3/4/5-gram FNV-1a + LayerNorm MLP) | SafeTensors (`f16` / `int8`) | `< 150 µs` / value (CPU) | **`8.02 MiB` (`f16`) / `4.14 MiB` (`int8`)** |
| **Stage 2b (Gray Zone)** | `wafi-attack-teacher-v2` (`DeBERTa-v3-xsmall`, `max_len=384`) | SafeTensors (`wafi-guard`) | `~5–9 ms` / value (CPU `f16`/`int8`) | `~44–88 MiB` |

## Training Data & Leakage Guarantees (`v2.0`)

- **Dataset**: [`huangyingting/wafi-datasets`](https://huggingface.co/datasets/huangyingting/wafi-datasets) snapshot **`20261230_v2.0`** (fresh blind split salt **`wafi-split-v2`**), profile `semantic_cascade_v1`.
- **Zero Track A Leakage**: `wafi_cve_pocs`, `httpparams`, `blazehttp`, and `eval_temporal_cves` (1,007 2025–2026 CVEs) are strictly excluded from all training/validation shards.
- **Salt-Invariant Shortcut Purification (`v2.0`)**:
  - Slot-method metadata AUC on `locked_holdout`: **`0.5000`** (exact dyadic `3:5` slot balancing)
  - Slot-method metadata AUC on `val`: **`0.5000`** (`train_max_slot_rate_deviation = 0.0`)
  - Length-only holdout AUC: `0.5440` (train: `0.6355`, gate `<= 0.65`)
  - Boilerplate header label leaks, anon-hash leaks, Track A leaks & value-SHA overlap: **`0`**
  - Added symmetrically encoded benign (URL/Base64/Hex), quoted-attack support-ticket prose, 1–2 KiB long-context wrappers, and CRS rule-narrowing exploit cleanup.

## Output Semantics & Calibration

- Both models are temperature-scaled strictly on `val` and ship **global + per-HTTP-surface** (`uri_path`, `query`, `body_arg`, `raw_body`, `header`, `cookie`) operating thresholds for `FPR <= 0.1%`, `0.5%`, and `1.0%`.
- Primary output is a continuous calibrated probability `p ∈ [0, 1]` mapped to a `0..100` Attack Score, accompanied by 13 independent multi-label language scores (`SQL`, `LOOKUP`, `PATH`, `XSS`, `SHELL`, `TEMPLATE`, `NOSQL`, `SSRF`, `XML`, `DESER`, `LDAP`, `XPATH`, `CODE`).
- **Deployment guidance (verified by `wafi-ml eval-stress`)**:
  1. **Decode-first dual-view**: apply bounded 2-pass URL + HTML decoding and score clean decoded Base64/Hex sub-views independently (`max` pooling).
  2. **Focused tail-anchored sliding windows**: for long values (`> 384B`), slide `256B` overlapping windows + a tail-anchor window so 25-byte exploits buried in the middle or tail of 8–16 KiB prose are never diluted.
  3. **Two-tier gray-zone cascade**: escalate only Student's uncertain gray zone (`~1.3%` of values on BlazeHTTP) to `wafi-guard` Teacher.

## Evaluation Reports (`v2` on fresh `20261230_v2.0` / `wafi-split-v2`)

Full JSON reports live in [`reports/`](reports/README.md) (`waf_attack_*_v2.json` and archived `*_v1.json`).

### 1. Blind Value-Level Splits (`val`-calibrated thresholds; `v2.0` holdout is not comparable to `v1.x`)

| Model | `locked_holdout` ROC-AUC | `locked_holdout` Recall @ 0.1% / 0.5% val FPR | `locked_holdout` Hard-Benign FPR @ 0.1% | `eval_temporal` (2025–2026 CVEs) Recall @ 0.1% / 0.5% |
| --- | ---: | ---: | ---: | ---: |
| **`wafi-attack-student-v2`** (`8.02 MiB f16` / `4.14 MiB int8`) | `0.99709` | **`96.58%`** (`0.098%` FPR) / `97.98%` (`0.630%` FPR) | `0.148%` | **`81.60%`** (`2.1%` FPR) / **`90.13%`** (`3.2%` FPR) |
| **`wafi-attack-teacher-v2`** (`DeBERTa-v3-xsmall`, `384` tok) | `0.99829` | `89.77%` (`0.023%` FPR) / **`98.88%`** (`0.413%` FPR) | **`0.040%`** | `53.87%` (`0.0%` FPR) / **`90.93%`** (`3.2%` FPR) |

- Student v2 **`int8` quantization parity** (`4.14 MiB` vs `8.02 MiB f16`) across all 97,158 `locked_holdout` rows: **`mean_prob_delta = 0.00005`** (`max = 0.01138`).

### 2. Zero-Shot Track A HTTP Request-Level OOD Benchmarks & Real Two-Tier Cascade

| Benchmark (100% Unseen) | `Student v2` (0.1% / 0.5% val FPR) | `Teacher v2` (`per_surface` 0.1% / global 0.5%) | **Two-Tier Cascade (`balanced`)** |
| --- | --- | --- | --- |
| **`eval_temporal_cves`** (1,007 2025–2026 CVEs) | **`77.36%`** / **`85.90%`** TPR | `71.90%` / `83.32%` TPR | **`81.13%` TPR** (`10.9%` vals escalated) |
| **`blazehttp`** (658 atk / 4,342 ben) | **`86.47% @ 1.06% FPR`** / `92.86% @ 5.39% FPR` | `84.35% @ 3.34% FPR` / `89.97% @ 4.54% FPR` | **`87.54% @ 1.82% FPR`** (**`1.33%`** vals escalated!) |
| **`httpparams`** (2,500 atk / 2,500 ben) | `80.16% @ 0.04% FPR` / `92.48% @ 0.96% FPR` | **`99.36% @ 0.08% FPR`** / **`99.72% @ 0.20% FPR`** | **`93.00% @ 0.04% FPR`** (`4.72%` vals escalated) |
| **`wafi_cve_pocs`** (35 atk / 6 ben) | **`77.14% @ 0.00% FPR`** / `85.71% @ 16.67% FPR` | `71.43% @ 0.00% FPR` / **`85.71% @ 0.00% FPR`** | **`82.86% @ 0.00% FPR`** (`8.66%` vals escalated) |

### 3. JEV-Inspired Adversarial Stress Suite (`wafi-ml eval-stress`, `N=250` unseen pairs)

| Stress Test | `Student v2` (0.1% / 0.5% tier) | `Teacher v2` (0.1% / 0.5% tier) |
| --- | --- | --- |
| **8 KiB Large Payload — Naked** | `96.4% @ 0.0% FPR` / `96.8% @ 0.0% FPR` | `92.4% @ 0.0% FPR` / `98.8% @ 0.0% FPR` |
| **8 KiB Large Payload — Middle of 8 KiB prose** | **`70.0% @ 0.0% FPR` / `83.2% @ 0.0% FPR`** | **`83.2% @ 0.0% FPR`** |
| **8 KiB Large Payload — Tail of 8 KiB prose** | **`54.8% @ 0.0% FPR` / `79.2% @ 0.0% FPR`** | **`93.6% @ 0.0% FPR`** |
| **Encoded Symmetry — URL / Double-URL** | `96.4% @ 0.0%` / `89.2% @ 0.4% FPR` | `92.8% @ 0.0%` / `92.8% @ 0.0% FPR` |
| **Encoded Symmetry — Base64** | **`96.4% @ 0.4% FPR`** | **`92.4% @ 0.0% FPR`** |
| **Encoded Symmetry — Hex** | **`96.4% @ 0.0% FPR`** | **`92.4% @ 0.0% FPR`** (`98.8% @ 0.0%` @ 0.5%) |
| **Quoted-Attack Support Tickets (`8` unseen)** | `3/8` FP (hot-path escalates to Teacher) | **`0/8` FP (`0.0%` FPR, scores `0.004–0.033`)** |

### 4. Pure-Rust `wafi-guard` Native CPU Verification (`wafi-attack-teacher-v2`)

- Load time: `443 ms` (`int8`, AVX-512 `x86-64-v4`, zero Python/ONNX runtime)
- Single-value CPU latency (4 threads): **`7.1–9.6 ms` (`f16`)**, **`5.2–6.5 ms` (`int8`)**
- `f16` vs `int8` probability parity: `<= 0.00023` delta (`SQLi: 0.9892/0.9894`, `benign: 0.0054/0.0054`).



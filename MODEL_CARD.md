# WaFi Model Card — `wafi-attack` Family (`v3` current / `v2`, `v1` archived)

## Overview

The **`wafi-attack`** model family provides calibrated, low-FPR HTTP payload attack scoring
for WaFi's layered WAF cascade (`wafi-semantic` → `wafi-attack-student` → `wafi-guard`):

| Tier | Model | Format | Target Latency | Footprint |
| --- | --- | --- | --- | --- |
| **Stage 2a (Hot Path)** | `wafi-attack-student-v3` (byte 2/3/4/5-gram FNV-1a + LayerNorm MLP) | SafeTensors (`int8` / `f16`) | `< 150 µs` / value (CPU) | **`4.14 MiB` (`int8`) / `8.02 MiB` (`f16`)** |
| **Stage 2b (Gray Zone)** | `wafi-attack-teacher-v3` (`DeBERTa-v3-xsmall`, `max_len=384`) | SafeTensors (`wafi-guard`) | `~5–9 ms` / value (CPU `int8`/`f16`) | `~44–88 MiB` |

## Training Data & Leakage Guarantees (`v2.1`)

- **Dataset**: [`huangyingting/wafi-datasets`](https://huggingface.co/datasets/huangyingting/wafi-datasets) snapshot **`20261230_v2.1`** (blind split salt **`wafi-split-v2`**), profile `semantic_cascade_v1`.
- **Zero Track A Leakage**: `wafi_cve_pocs`, `httpparams`, `blazehttp`, and `eval_temporal_cves` (1,007 2025–2026 CVEs) are strictly excluded from all training/validation shards.
- **Shortcut Purification (`v2.1`)**:
  - Salt-invariant exact `3:5` dyadic slot balancing: `metadata_auc == 0.5000` on BOTH `locked_holdout` and `val` (`train_max_slot_rate_deviation == 0.0`).
  - Length-only AUC: `0.6064` (`train`) / `0.5503` (`locked_holdout`), gate `<= 0.65`.
  - Benign value-skeleton dedup (`train <= 5`, `eval <= 2`) preventing repeated browser telemetry/WS clones from hijacking `val` operating thresholds.
  - Strict URL/path fallback attribution, `hf_aiwaf` open-redirect filtering, CRS `| repeat` Go-template macro exclusion, and `3.3×` expanded `wafi_hard_benign` (2,790 unique requests).
- **Complementary `v3` Training Recipe**:
  - **`wafi-semantic` residual weighting**: probed all 208,621 unique `train` values through live `wafi-gateway`; upweighted `wafi-semantic`'s exact missed attacks (`2.2×`) and false positives (`2.5×`).
  - **8-language tail boost (`1.35×`)**: `deser`, `ssrf`, `code`, `lookup`, `ldap`, `xpath`, `template`, `nosql`.
  - **Smooth calibration (`label_smoothing = 0.015`)** + **9,348 benign mid/tail doc slices** (eliminating multi-window 8 KiB benign FP inflation) + **JSON `\u00XX` Unicode escape decoding**.

## Evaluation Reports (`v3` on `20261230_v2.1` / `wafi-split-v2`)

Full JSON reports live in [`reports/`](reports/README.md) (`waf_attack_*_v3.json`, plus archived `*_v2.json` and `*_v1.json`).

### 1. Blind Value-Level Splits (`val`-calibrated thresholds)

| Model | `locked_holdout` (83,578) ROC-AUC | `locked_holdout` Recall @ 0.1% / 0.5% val FPR | `eval_temporal` (2025–2026 CVEs + 3.3× Hard Benign) |
| --- | ---: | ---: | ---: |
| **`wafi-attack-student-v3`** (`4.14 MiB int8` / `8.02 MiB f16`) | `0.99664` | **`96.12%`** (`0.084%` FPR) / `97.62%` (`0.434%` FPR) | **`81.98% @ 0.00% FPR`** / **`88.12% @ 0.00% FPR`** (`AUC 0.97761`) |
| **`wafi-attack-teacher-v3`** (`DeBERTa-v3-xsmall`, `384` tok) | **`0.99867`** | **`97.66%`** (`0.096%` FPR) / **`99.27%`** (`0.481%` FPR) | **`79.57% @ 0.00% FPR`** / **`89.59% @ 0.00% HB-FPR`** (`AUC 0.98463`) |

- **All 13 Semantic Languages on `locked_holdout` (`Teacher v3`, 0.5% tier, actual FPR `0.481%`)**:
  `sql 99.7%` · `xss 99.7%` · `nosql 99.7%` · `xpath 99.6%` · `path 99.5%` · `xml 99.4%` · `ldap 99.2%` · `ssrf 98.4%` · `shell 96.5%` · `template 96.0%` · `code 95.2%` · `lookup 94.4%` · `deser 91.3%` (**every language >= 91.3%**, tail languages `+6.7%` to `+13.1%` over `v2`!).
- Student v3 **`int8` quantization parity** (`4.14 MiB` vs `8.02 MiB f16`): `mean_prob_delta = 0.000071` (`max = 0.00918`).

### 2. Zero-Shot Track A HTTP Request-Level OOD Benchmarks & Real Two-Tier Cascade

| Benchmark (100% Unseen) | `Student v3` (0.1% / 0.5% val FPR) | **`Teacher v3` (0.1% / 0.5% val FPR)** | **Two-Tier Cascade (`strict` / `balanced`)** |
| --- | --- | --- | --- |
| **`eval_temporal_cves`** (1,007 2025–2026 CVEs) | **`77.06%`** / `82.13%` TPR | **`73.98%`** / **`85.80%`** TPR | **`74.98%`** (`7.5%` vals) / **`82.22%`** (`8.3%` vals) |
| **`blazehttp`** (658 atk / 4,342 ben) | `79.94% @ 0.83% FPR` (`per_surf: 81.91% @ 0.78%`) | **`84.95% @ 0.88% FPR`** / `90.73% @ 7.05%` | **`80.70% @ 0.71% FPR`** (**`1.02%`** vals escalated!) |
| **`httpparams`** (2,500 atk / 2,500 ben) | `73.36% @ 0.00% FPR` / `85.60% @ 0.20%` | **`99.08% @ 0.00% FPR`** (`per_surf: 99.36% @ 0.00%`!) | **`85.48% @ 0.00% FPR`** / **`89.80% @ 0.00% FPR`** |
| **`wafi_cve_pocs`** (35 atk / 6 ben) | `77.14% @ 0.00% FPR` / `85.71% @ 16.67%` | **`80.00% @ 0.00% FPR`** / **`85.71% @ 0.00% FPR`** | **`80.00% @ 0.00% FPR`** / **`82.86% @ 0.00% FPR`** |

### 3. JEV-Inspired Adversarial Stress Suite (`wafi-ml eval-stress`, `N=250` unseen pairs)

| Stress Test | `Student v3` (0.1% / 0.5% tier) | **`Teacher v3` (0.1% / 0.5% tier)** |
| --- | --- | --- |
| **8 KiB Large Payload — Naked** | `98.0% @ 0.0% FPR` / `98.8% @ 0.0% FPR` | **`98.8% @ 0.4% FPR` / `99.6% @ 0.8% FPR`** |
| **8 KiB Large Payload — Middle of 8 KiB prose** | `63.2% @ 0.0% FPR` / `82.0% @ 0.0% FPR` | **`94.8% @ 0.0% FPR`** (0.5% FPR cut `100% -> 37.2%`) |
| **8 KiB Large Payload — Tail of 8 KiB prose** | `38.8% @ 0.0% FPR` / `50.4% @ 0.0% FPR` | **`97.6% @ 0.4% FPR` / `99.6% @ 2.0% FPR`** (cut from `100%`!) |
| **Encoded Symmetry — URL / Double-URL** | `96.8% @ 0.0%` / `73.6% @ 0.8% FPR` | **`98.8% @ 0.4%` / `91.2% @ 2.0% FPR`** |
| **Encoded Symmetry — Base64** | **`97.2% @ 0.4% FPR`** / `98.8% @ 0.8%` | **`98.8% @ 0.4% FPR` / `100.0% @ 2.8% FPR`** |
| **Encoded Symmetry — Hex** | **`97.6% @ 0.4% FPR`** / `98.8% @ 1.2%` | **`98.8% @ 0.4% FPR` / `100.0% @ 0.8% FPR`** |
| **Quoted-Attack Support Tickets (`8` unseen)** | `2/8` FP (escalates to Teacher) | **`0/8` FP @ 0.1% (`0.0%` FPR)** |

### 4. Pure-Rust `wafi-guard` Native CPU Verification (`wafi-attack-teacher-v3`)

- Load time: `452 ms` (`int8`, AVX-512 `x86-64-v4`, zero Python/ONNX runtime)
- Single-value CPU latency (4 threads, `int8`): **`5.1–9.4 ms`** (`SQLi: 0.9929` in `6.5 ms`, `benign: 0.0046` in `5.1 ms`, `2026 JSON SSTI CVE: 0.9434` in `9.4 ms`).



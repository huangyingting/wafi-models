# WaFi Model Card — `wafi-attack` family

> **Correction (2026-12-30).** Earlier versions of this card overstated `v3`. The three versions have since been
> re-scored on the same requests at the same false-positive rate. See
> [docs/04](docs/04-iterations-and-lessons.md) for every corrected claim.

## Intended use

Scores single HTTP field values as attack or benign, as a **supplement** to WaFi's deterministic `wafi-semantic`
engine. **Do not use the Student as the only blocking control:** simple rewrites evade it (see Limitations).

| Tier | Model | Size | CPU latency |
| --- | --- | --- | --- |
| 2a | `wafi-attack-student-v3` (byte 2–5-gram hashing + LayerNorm MLP) | `4.14 MiB` `int8` / `8.02 MiB` `f16` | `< 150 µs` is a design target, **not measured** (no Rust kernel yet) |
| 2b | `wafi-attack-teacher-v3` (`DeBERTa-v3-xsmall`, 384 tokens) | `~44–88 MiB` | `5.1–9.4 ms` measured in `wafi-guard` on short inputs (18–40 tokens, 4 threads) |

Weights are not published.

## Training data

[`huangyingting/wafi-datasets`](https://huggingface.co/datasets/huangyingting/wafi-datasets) snapshot
`20261230_v2.1`, profile `semantic_cascade_v1`, split salt `wafi-split-v2`.

- Exact value overlap with the external benchmarks (`blazehttp`, `httpparams`, `csic2010`, `wafi_cve_pocs`) is zero.
- Field-position AUC is `0.5000`; length-only AUC is `0.6064` (`train`) and `0.5503` (`locked_holdout`).
- `locked_holdout` is **no longer blind**: its errors guided the `v2.1` cleaning. In a sample of 1,500 holdout
  attacks, 82% have a near-duplicate in `train` (5-character shingle Jaccard ≥ 0.5).

## Results

### Request level: same requests, threshold set at 0.5% FPR on `blazehttp` benign traffic

| Model | `blazehttp` TPR [95% CI] | `httpparams` TPR | 2025–2026 CVE TPR |
| --- | ---: | ---: | ---: |
| Student `v3` | 69.6% [66.1–72.9] | 65.5% | 70.1% |
| Teacher `v3` | 80.9% [77.8–83.7] | 98.1% | 67.5% |
| TF-IDF + logistic regression | 75.4% [72.0–78.3] | 60.4% | 69.4% |
| `wafi-semantic` alone (own operating point, `blazehttp` FPR 0.23%) | 90.0% | 96.8% | 73.0% |

### Gain on top of `wafi-semantic`, at 0.1% additional FPR

| Suite | `wafi-semantic` | + Student `v3` | + Teacher `v3` | + TF-IDF |
| --- | ---: | ---: | ---: | ---: |
| `blazehttp` | 90.0% | 92.2% | 92.2% | 91.6% |
| 2025–2026 CVEs | 73.0% | 78.0% | 78.6% | 78.0% |
| `httpparams` | 96.8% | 98.4% | 98.8% | 97.7% |

`wafi-semantic` counts any rejection (400, 403 or 413) as detected. The public leaderboard counts only WAF blocks, so its
CVE figure is lower (61.97%).

### Value level (`locked_holdout`, thresholds calibrated on `val`)

| Model | ROC-AUC | Recall @ 0.1% / 0.5% `val` FPR |
| --- | ---: | ---: |
| Student `v3` | `0.99664` | `96.12%` / `97.62%` |
| Teacher `v3` | `0.99867` | `97.66%` / `99.27%` |

These numbers are optimistic because of the near-duplicates described above. Raw reports: [`reports/`](reports/README.md).

## Limitations

- **Evasion.** With up to 80 automated tries per payload, random letter case evades Student `v3` on 86.5% of 275 SQL
  injections, and appending ordinary words evades it on 99.3%. The rewritten SQL was not run against a database.
- **Long values.** Inside 4 KiB of varied benign text, Student `v3` detects about 35% of attacks. 88% of the Teacher's
  sampled long attack windows exceed 384 tokens and are truncated.
- **Seed variance.** Retraining Student `v3` with other seeds moves `blazehttp` TPR at 0.1% FPR between 42% and 58%.
- **Narrow sources.** About 88% of benign requests and 60% of attack requests come from one source each.
- **Calibration.** Thresholds are set per value, so request-level false positives are higher than the nominal rate.
- **"New CVE" suites** contain published 2025–2026 CVE templates, not zero-days.

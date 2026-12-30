# WaFi Model Card — `wafi-attack-student-v4`

## Intended use

Scores single HTTP field values as attack or benign, as a **supplement** to WaFi's deterministic `wafi-semantic`
engine. **Do not use it as the only blocking control:** automated rewrites still evade it in about a third of cases.

| Property | Value |
| --- | --- |
| Input | One field value (query, form or JSON leaf, path, header, cookie), up to 16 KiB |
| Method | Lowercased byte 2–5-grams hashed into 65,536 buckets, sum + max pooling, small MLP; maximum over 128-byte windows |
| Output | Attack probability and 13 attack-language scores |
| Size | `4.16 MiB` (`int8`), `8.03 MiB` (`f16`) |
| Speed | 4.0 µs for 40 bytes, 8.3 µs for 128 bytes, 0.61 ms for 4 KiB, 2.5 ms for 16 KiB |
| Weights | Not published |

Speed was measured with a single-core C reference kernel (SSE2 only, warm cache, AMD EPYC 9V84, decoding excluded). The
Rust kernel for the gateway is not written yet.

## Training data

[`wafi-datasets`](https://github.com/huangyingting/wafi-datasets) `v3.0`: 237,088 values (88,908 attack, 148,180 benign)
from 13 attack and 14 benign sources. The largest benign source holds 38%. Thresholds and model choices use `val` only.

## Results

Mean of three seeds. Thresholds allow the stated false-positive rate on 33,612 benign `val` **requests**.
`eval_fresh` contains sources that never enter training: honeypot captures (Aug–Oct 2025 and Oct–Dec 2026), afrog and Vulhub
proofs of concept, chat prompts and Kubernetes documentation.

| Suite | Budget | Student `v3` | **Student `v4`** (min–max over seeds) | TF-IDF baseline |
| --- | ---: | ---: | ---: | ---: |
| `eval_fresh` attacks (2,678) | 0.1% | 47.4% | **81.7%** (78.1–84.4) | 51.5% |
| `eval_fresh` attacks | 0.5% | 70.9% | **85.7%** (84.4–86.7) | 78.6% |
| 2025–2026 CVEs (1,007) | 0.1% | 23.7% | **60.8%** (59.0–62.6) | 49.7% |
| 2025–2026 CVEs | 0.5% | 47.3% | 63.9% (62.6–65.0) | **65.3%** |
| `blazehttp` (658) | 0.5% | 42.6% | **71.0%** (67.9–73.0) | 58.8% |
| `httpparams` (2,500) | 0.5% | 49.3% | **71.1%** (65.6–75.0) | 28.0% |

| Observed false positives at the 0.5% budget | `v3` | `v4` | TF-IDF |
| --- | ---: | ---: | ---: |
| `eval_fresh` benign (6,000) | 0.92% | 0.06% | 0.03% |
| `blazehttp` benign (4,342) | 0.12% | 0.38% | 0.67% |
| `locked_holdout` hard benign (5,000) | 0.36% | **2.30%** | 0.44% |

### Together with `wafi-semantic` (0.5% budget)

| Suite | Engine alone | + `v3` | + `v4` |
| --- | ---: | ---: | ---: |
| `eval_fresh` attacks | 82.0% | 85.9% | **92.3%** |
| 2025–2026 CVEs | 73.0% | 76.6% | **79.0%** |
| `httpparams` | 96.8% | 98.0% | **98.4%** |

The engine counts as detecting when it answers 400, 403 or 413.

### Evasion (0.5% budget, up to 80 automated tries per payload)

| Rewrite of 200 SQL injections | `v3` evaded | `v4` evaded |
| --- | ---: | ---: |
| Random letter case | 97.5% | **0%** |
| Comments between keywords | 17.8% | **0%** |
| Ordinary words appended | 100% | **31.7%** |
| Rewrites never used in training | 9.8% | 11.6% |
| All combined | 100% | **33.8%** |

Hidden inside 4 KiB of varied benign text, attacks are detected in 83.5% of cases (`v3`: 34.0%).

Full report: [`reports/waf_attack_evaluation_v4.json`](reports/waf_attack_evaluation_v4.json).

## Limitations

- **Evasion remains possible.** The rewrites were not executed against a database, so some may no longer work as attacks.
- **Hard benign text.** False positives on `locked_holdout` hard-benign requests are 2.3%, above the 0.5% budget.
- **Business-logic abuse is invisible.** Only 32% of the Vulhub requests are detected; many contain no attack syntax.
- **No production traffic.** Public data with clear licences contains almost no real multi-site traffic. Run the model in
  log-only mode on your own traffic before blocking.
- **Label bias.** Attack fields and two honeypots are labelled with explicit patterns, so attacks that those patterns
  miss are under-represented in both training and evaluation.
- **`eval_fresh` was opened twice** while finalising `v4`. Model selection used `val` only.

## Earlier versions

`v1`–`v3` reports remain in [`reports/`](reports/README.md). Several claims published for `v3` were wrong; the
corrections are listed in [docs/04](docs/04-iterations-and-lessons.md).

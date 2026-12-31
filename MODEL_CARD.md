# WaFi Model Card — `wafi-attack-student-v5`

## Intended use

Scores single HTTP field values as attack or benign, as a **supplement** to WaFi's deterministic `wafi-semantic`
engine. **Do not use it as the only blocking control:** automated rewrites still evade it in about 40% of cases.

| Property | Value |
| --- | --- |
| Input | One field value (query, form or JSON leaf, path, header, cookie), up to 16 KiB |
| Method | Lowercased byte 2–5-grams hashed into 65,536 buckets, sum + max pooling, small MLP; maximum over 128-byte windows |
| Output | Attack probability and 13 attack-language scores |
| Size | `4.16 MiB` (`int8`), `8.03 MiB` (`f16`) |
| Speed | 4.0 µs for 40 bytes, 8.3 µs for 128 bytes, 0.61 ms for 4 KiB, 2.5 ms for 16 KiB |
| Weights | Not published |

`v5` has the structure and training recipe of `v4`; only the data changed. Speed was measured on `v4` with a single-core C
reference kernel (SSE2 only, warm cache, AMD EPYC 9V84, decoding excluded). The Rust kernel for the gateway is not written yet.

## Training data

[`wafi-datasets`](https://github.com/huangyingting/wafi-datasets) `v3.1`: 267,008 values (100,128 attack, 166,880 benign).
Compared with `v3.0`, mislabelled families were repaired, and about 10,000 attacks and 14,000 benign values from public
projects were added. Labels of the added attacks were checked by hand on random samples: about 2% were clearly wrong.
Thresholds and model choices use `val` only.

## Results

Mean of three seeds, range over seeds in brackets. Thresholds allow the stated false-positive rate on 34,814 benign `val`
**requests**. `eval_2026` holds values first seen or published after October 2026 plus GoTestWAF; `eval_fresh` holds older
sources. Neither enters training.

| Suite | Budget | Student `v4` | **Student `v5`** | TF-IDF baseline |
| --- | ---: | ---: | ---: | ---: |
| `eval_2026` attacks (1,295) | 0.1% | 59.0% (55.2–62.2) | 60.9% (56.8–66.7) | 57.5% |
| `eval_2026` attacks | 0.5% | 69.7% (66.8–71.4) | **73.8%** (70.5–78.5) | 69.7% |
| `eval_fresh` attacks (2,678) | 0.5% | 85.7% (84.4–86.7) | 85.8% (84.7–88.1) | 81.2% |
| 2025–2026 CVEs (1,007) | 0.5% | 63.8% (62.6–65.0) | **66.1%** (64.3–67.6) | 63.1% |
| `blazehttp` (658) | 0.5% | 70.9% (67.9–72.8) | 72.2% (69.5–76.0) | 55.6% |
| `httpparams` (2,500) | 0.5% | 71.0% (65.6–75.0) | 73.1% (70.4–76.7) | 37.3% |

| Observed false positives at the 0.5% budget | `v4` | `v5` | TF-IDF |
| --- | ---: | ---: | ---: |
| `eval_2026` benign (3,573) | 0.06% | 0.06% | 0.14% |
| `eval_fresh` benign (6,000) | 0.06% | 0.08% | 0.02% |
| `blazehttp` benign (4,342) | 0.38% | 0.20% | 0.51% |
| `locked_holdout` hard benign (5,000) | 1.91% | **0.33%** | 0.88% |

### Together with `wafi-semantic` (0.5% budget)

| Suite | Engine alone | + `v4` | + `v5` |
| --- | ---: | ---: | ---: |
| `eval_2026` attacks | 90.7% | 94.7% | **95.2%** |
| `eval_fresh` attacks | 82.0% | **92.3%** | 91.6% |
| 2025–2026 CVEs | 73.0% | 79.0% | **79.7%** |
| `locked_holdout` hard benign, false positives | 3.44% | 5.31% | **3.73%** |

Engine: WaFi `dev` at `198bd70`. It counts as detecting when it answers 400, 403 or 413.

### Evasion (0.5% budget, up to 80 automated tries per payload)

| Rewrite of SQL injections | `v4` evaded | `v5` evaded |
| --- | ---: | ---: |
| Random letter case | 0.4% | 0.2% |
| Comments between keywords | 0% | 0% |
| Ordinary words appended | **32.4%** | 39.5% |
| Rewrites never used in training | 9.7% | 10.2% |
| All combined | **30.5%** (25.7–37.2) | 39.6% (33.9–47.5) |

Hidden inside 4 KiB of varied benign text, attacks are detected in 87.2% of cases (`v4`: 86.8%).

Full report: [`reports/waf_attack_evaluation_v5.json`](reports/waf_attack_evaluation_v5.json).

## Limitations

- **Evasion got worse than in `v4`**, mainly by appending ordinary words. The rewrites were not executed against a
  database, so some may no longer work as attacks.
- **Gains are modest.** Seed ranges overlap, and at the 0.1% budget `v5` equals `v4` within noise.
- **Some addresses alarm by themselves.** When the injection is removed from attack URLs, about 5% of the remaining
  harmless addresses still score above the threshold, for example `/openrtb2/auction`.
- **Business-logic abuse is invisible.** Only 41% of the Vulhub requests are detected; many contain no attack syntax.
- **Repetitive training data.** 76% of the training attacks come from two sources, many of them variants of a few payloads.
- **No production traffic.** Run the model in log-only mode on your own traffic before blocking.
- **Label bias.** Attack fields and the honeypots are labelled with explicit patterns, so attacks that those patterns
  miss are under-represented in both training and evaluation.
- **`eval_2026` was opened twice.** The first result was void, because about 1,500 SQL injections labelled benign had
  pushed the `v5` threshold to its maximum. The labels were fixed, the data rebuilt and `v5` retrained with the same recipe.

## Earlier versions

`v1`–`v4` reports remain in [`reports/`](reports/README.md). Several claims published for `v3` were wrong; the
corrections are listed in [docs/04](docs/04-iterations-and-lessons.md).

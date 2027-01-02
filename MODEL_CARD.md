# WaFi Model Card — `wafi-attack-student-v6`

## Intended use

Scores single HTTP field values as attack or benign, as a **supplement** to WaFi's deterministic `wafi-semantic`
engine. **Do not use it as the only blocking control:** automated rewrites still evade it in about a third of the cases.

| Property | Value |
| --- | --- |
| Input | One field value (query, form or JSON leaf, path, header, cookie), up to 16 KiB |
| Method | Lowercased byte 2–5-grams hashed into 65,536 buckets, sum + max pooling, small MLP; maximum over 128-byte windows |
| Output | Attack probability and 13 attack-language scores |
| Size | `4.16 MiB` (`int8`), `8.03 MiB` (`f16`) |
| Speed | 4.0 µs for 40 bytes, 8.3 µs for 128 bytes, 0.61 ms for 4 KiB, 2.5 ms for 16 KiB |
| Weights | Not published |

`v6` has the structure and training recipe of `v4` and `v5`; only the data changed. Speed was measured on `v4` with a single-core C
reference kernel (SSE2 only, warm cache, AMD EPYC 9V84, decoding excluded). The Rust kernel for the gateway is not written yet.

## Training data

[`wafi-datasets`](https://github.com/huangyingting/wafi-datasets) `v3.2`: 296,352 values (111,132 attack, 185,220 benign).
Compared with `v3.1`, rare attacks that the pipeline had dropped by mistake are kept, and ordinary content was added that
training lacked: legacy text encodings, PHP-serialized data, documents, and short values such as numbers.
Thresholds and model choices use `val` only.

## Results

Mean of three seeds, range over seeds in brackets. Thresholds allow the stated false-positive rate on 35,718 benign `val`
**requests**. `eval_2026` holds values first seen or published after October 2026 plus GoTestWAF; `eval_fresh` holds older
sources. Neither enters training. "Clear" means that the 95% interval over sites and seeds excludes zero.

| Suite | Budget | Student `v5` | **Student `v6`** | Difference | TF-IDF baseline |
| --- | ---: | ---: | ---: | --- | ---: |
| `eval_2026` attacks (1,295) | 0.1% | 60.9% (56.9–66.7) | **64.8%** (64.3–65.4) | not clear | 43.4% |
| `eval_2026` attacks | 0.5% | 74.9% (72.6–78.5) | 77.8% (77.3–78.5) | not clear | **79.9%** |
| `eval_fresh` attacks (2,678) | 0.5% | 86.4% (84.7–88.1) | 87.5% (86.9–88.0) | not clear | 85.6% |
| 2025–2026 CVEs (1,007) | 0.5% | 66.5% (65.6–67.6) | 67.5% (66.7–69.0) | not clear | **70.3%** |
| `blazehttp` (658) | 0.5% | 73.2% (71.3–76.0) | **78.7%** (78.4–79.3) | clear | 67.0% |
| `httpparams` (2,500) | 0.5% | 74.1% (72.2–76.7) | **83.3%** (81.3–85.7) | clear | 67.6% |

The `v5` numbers differ slightly from its own report, because the thresholds now come from the `v3.2` benign requests.

| Observed false positives at the 0.5% budget | `v5` | `v6` | TF-IDF |
| --- | ---: | ---: | ---: |
| `eval_formats`: ordinary formats and short values (2,247 values) | 7.85% | **0.06%** | 0.76% |
| Attack URLs with the injection removed (221 values) | 2.3% | 1.2% | **0.5%** |
| `eval_2026` benign (3,573) | 0.06% | 0.06% | 0.28% |
| `eval_fresh` benign (6,000) | 0.08% | 0.10% | 0.03% |
| `blazehttp` benign (4,342) | 0.20% | 0.14% | 0.60% |
| `locked_holdout` hard benign (5,000) | **0.21%** | 1.07% (0.24–1.94) | 0.38% |

### Together with `wafi-semantic` (0.5% budget)

| Suite | Engine alone | + `v5` | + `v6` |
| --- | ---: | ---: | ---: |
| `eval_2026` attacks | 90.7% | 95.3% | **96.0%** |
| `eval_fresh` attacks | 82.0% | 92.0% | **92.5%** |
| 2025–2026 CVEs | 73.0% | 79.8% | 79.8% |
| `locked_holdout` hard benign, false positives | 3.36% | **3.55%** | 4.36% |

Engine: WaFi `dev` at `198bd70`. It counts as detecting when it answers 400, 403 or 413.

### Evasion (0.5% budget, up to 80 automated tries per payload)

| Rewrite of SQL injections | `v5` evaded | `v6` evaded | TF-IDF evaded |
| --- | ---: | ---: | ---: |
| Random letter case, comments between keywords | 0% | 0% | 0%, 12.6% |
| Ordinary words appended | 40.4% (33.0–44.7) | **29.6%** (23.7–32.5) | 100% |
| Rewrites never used in training | 13.0% | 11.7% | 13.8% |
| All combined | 37.9% (33.5–42.0) | **32.0%** (28.4–35.1) | 99.4% |

Hidden inside 4 KiB of varied benign text, attacks are detected in 89.2% of cases (`v5`: 84.2%).

Full report: [`reports/waf_attack_evaluation_v6.json`](reports/waf_attack_evaluation_v6.json).

### Short values are not judged (added after the exam)

Values with fewer than 4 characters after URL decoding score 0 (`scoring.min_value_chars`); the rule engine still inspects
them. The weights are unchanged and the thresholds were set again on `val`. The tables above were measured **without** this
rule. `eval_2026` was not scored again.

| 0.5% budget | Without the rule | With the rule |
| --- | ---: | ---: |
| `locked_holdout` hard benign, false positives | 1.07% (0.24–1.94) | **0.28%** (0.24–0.36) |
| The same together with `wafi-semantic` | 4.30% | **3.50%** |
| `eval_fresh` attacks | 87.5% | 87.8% |
| 2025–2026 CVEs | 67.5% | 67.7% |
| `blazehttp` / `httpparams` attacks | 78.7% / 83.3% | 79.0% / 84.3% |

**What it costs.** The exams hold only 11 attacks this short in 61,000, and the engine blocks 10 of them (`;id`, `|id`, `|ls`).
A test by hand found one that works and is now missed by both: `&id`, which all three `v6` seeds recognised and the gateway's
default rules let through. Probes such as `1'` and `{{` are no longer flagged either.

The idea came from looking at the false alarms of this very exam, so expect less on other traffic. No difference is clear
at the 95% level: most of the gain comes from one site. Engine here: WaFi with #177 fixed (`47e7c0d`).
Full numbers: [`reports/waf_attack_short_values_v6.json`](reports/waf_attack_short_values_v6.json).

## Limitations

- **More false alarms on hard benign requests than `v5`** without the rule for short values. In one seed, 44 of the 54 additional alarms came from one cookie value,
  `||`, that a single shop sends with every page. Such a value blocks every visitor of that site.
- **More false alarms in long text.** Benign text padded to 14 KiB raises an alarm in 6.3% of cases (`v5`: 3.2%).
- **Evasion is still easy**, mainly by appending ordinary words. The rewrites were not executed against a database, so some may
  no longer work as attacks.
- **Gains on new attacks are not proven.** On `eval_2026` the difference to `v5` is within the error interval, and at the 0.5%
  budget a TF-IDF baseline detects slightly more there. That baseline fails at the 0.1% budget and against appended words.
- **Business-logic abuse is invisible.** Only 41% of the Vulhub requests are detected; many contain no attack syntax.
- **Repetitive training data.** Most of the training attacks come from two sources, many of them variants of a few payloads.
- **No production traffic.** Run the model in log-only mode on your own traffic before blocking.
- **Label bias.** Attack fields and the honeypots are labelled with explicit patterns, so attacks that those patterns
  miss are under-represented in both training and evaluation.
- **`v6` was scored on `eval_2026` twice.** The first `v6` raised false alarms on hard benign requests to 1.72%, mostly from the
  cookie value `0:`. The cause was that training held no short number. Short values were added and `v6` retrained; the table shows
  the second result. The first detected 73.7% of `eval_2026` at the 0.5% budget. Nothing was changed because of an `eval_2026`
  case, but the better second score may contain some luck. The next version needs a new exam.

## Earlier versions

`v1`–`v5` reports remain in [`reports/`](reports/README.md). Several claims published for `v3` were wrong; the
corrections are listed in [docs/11](docs/11-iterations-and-lessons.md).

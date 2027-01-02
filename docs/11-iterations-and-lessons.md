# 11. Iteration Retrospective (`v1 → v6`): Real Scores, Corrections, and Lessons

**English** · [中文](zh/11-iterations-and-lessons.md)

> **Prerequisites**: No ML training background required. This chapter answers three questions: what changed in each training iteration, whether it actually improved, and what we learned from it. If you want the bottom line right away, jump to [Section 8](#8-v6-getting-data-and-evaluation-right-before-training).
>
> **Correction (2026-12-30)**: An earlier revision of this chapter overstated the gains of `v3`. When we later evaluated all three versions on the **same exam** and retrained with multiple random seeds, several earlier claims did not hold up. [Section 2](#2-corrections-which-earlier-conclusions-do-not-hold) lists each correction explicitly.

---

## 1. What Changed Across the First Three Iterations

| Dimension | `v1` (data `v1.2`) | `v2` (data `v2.0`) | `v3` (data `v2.1`) |
| --- | --- | --- | --- |
| Split salt | Old salt | `wafi-split-v2` | `wafi-split-v2` |
| Position-only AUC | `0.5271` | `0.5000` | `0.5000` |
| Pre-decoding | None | URL + HTML + Base64/Hex sub-views | Added JSON `\u00XX` |
| Teacher | `256` tokens | `384` tokens | Added residual weighting, long-tail weighting, label smoothing, long-benign slicing |
| Student | 3–5 gram, `6.01 MiB` | 2–5 gram + LayerNorm, `4.14 MiB int8` | Same as `v2`, plus 256B window-aligned training |

Each version changed many variables at once and was trained with only a single seed. Consequently, **these three versions alone cannot tell us which individual change actually helped**. That was our biggest methodological mistake.

---

## 2. Corrections: which earlier conclusions do not hold

| Earlier conclusion | What actually happened |
| --- | --- |
| `v3` boosted long-tail languages by 6%–13% | Mostly because **the exam got easier**. Data `v2.1` simultaneously cleaned mislabeled questions out of `locked_holdout`. When `v2` Teacher took the cleaned exam, `ldap` jumped from 87.0% to 98.8% (`v3` was 99.2%) |
| The 8 KiB long-payload blind spot was solved | The old test used identical repeated filler text—too easy. With diverse realistic padding, Student detected only ~35% inside 4 KiB text |
| 0.00% hard-benign FPR proved strong generalization | The same 55 hard-benign templates appeared in both `train` and the exam with only topics and numbers swapped—not evidence of generalization |
| Student `v3` regressed because of window alignment | Retraining without window alignment produced no clear change in score |
| Standalone Student beat every engine on the leaderboard | Not true. Standalone `wafi-semantic` achieves 90.0% recall at 0.23% FPR on `blazehttp`, outperforming all of our models |
| Student inference takes `< 150 µs` | That was a **design target**, never measured. The Rust inference kernel has not been written yet |
| `eval_temporal` tests zero-day vulnerabilities | It contains **publicly disclosed** 2025–2026 CVEs and should be called "time-split newer CVEs" |

---

## 3. Real Scores of the First Three Versions on the Same Exam

Protocol: Every model scored the exact same set of requests, thresholds were aligned to 0.5% FPR on `blazehttp` benign requests, and recall was compared. Brackets show 95% confidence intervals.

| Model | blazehttp | httpparams | 2025–2026 CVE |
| --- | ---: | ---: | ---: |
| Student `v1` | 76.3% [72.9–79.6] | 81.0% | 69.8% |
| Student `v2` | 76.4% [73.1–79.8] | 72.4% | 72.1% |
| Student `v3` | 69.6% [66.1–72.9] | 65.5% | 70.1% |
| Teacher `v1` | 76.1% [72.8–79.5] | 89.6% | 65.2% |
| Teacher `v2` | 83.3% [80.7–85.9] | 97.9% | 70.2% |
| Teacher `v3` | 80.9% [77.8–83.7] | 98.1% | 67.5% |
| TF-IDF + Logistic Regression (simplest baseline) | 75.4% [72.0–78.3] | 60.4% | 69.4% |

How to read this table:

- **No consistent progress across the three Student versions.** Simply changing the random seed with the `v3` config swung `blazehttp` recall at 0.1% FPR between 42% and 58%, swallowing most version-to-version differences.
- **Teacher improved from `v1` to `v2`, with no clear gain from `v2` to `v3`.**
- **The TF-IDF baseline is surprisingly competitive**, which holdout AUC alone failed to reveal.

### How Much Extra Recall Do the Models Add on Top of `wafi-semantic`?

Online models assist `wafi-semantic`, so incremental detection is what matters most. The table below allows an extra 0.1% FPR:

| Benchmark | `wafi-semantic` alone | + Student `v3` | + Teacher `v3` | + TF-IDF |
| --- | ---: | ---: | ---: | ---: |
| blazehttp | 90.0% | 92.2% | 92.2% | 91.6% |
| 2025–2026 CVE | 73.0% | 78.0% | 78.6% | 78.0% |
| httpparams | 96.8% | 98.4% | 98.8% | 97.7% |

The models help, though the incremental lift is modest—and Teacher's edge over plain TF-IDF is tiny.

> Here `wafi-semantic` counts HTTP 400, 403, and 413 as blocked. The public leaderboard counts only active WAF blocks, which is why the CVE row shows 61.97% there.

---

## 4. Adversarial Testing: Student `v3` Was Easy to Bypass

An attacker can iteratively mutate a payload until the model lets it through. We ran automated rewrites against 275 previously detected SQL injection payloads:

| Rewrite technique | Bypasses Student `v3` | Notes |
| --- | ---: | --- |
| Mixed casing (`SeLeCt`) | 86.5% | Case-sensitive features turn mixed-case words into unseen n-grams |
| Appending a few ordinary words | 99.3% | Benign words dilute the attack features |
| Replacing spaces with comments | 18.5% | |

On the exact same rewritten attacks, `wafi-semantic` recall barely budged (87.6% → 88.0%). **The semantic engine must remain the primary defense; the ML model is supplementary.**

Teacher also suffered from truncation: long inputs were windowed at 1,152 bytes, yet the model only read 384 tokens. In a spot check, 88% of long attack windows exceeded 384 tokens and silently dropped the tail.

> Limitations: Rewritten SQL queries were not executed against a live database to confirm validity; padding text was assembled by concatenating benign fields.

---

## 5. Changing one thing at a time: which techniques actually help

Starting from the Student `v3` config and retraining one change at a time (averages at 0.5% FPR):

| Change | Seeds | blazehttp | httpparams | 4 KiB padded recall | Combined-rewrite bypass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 4 | 70% | 66% | 38% | 100% |
| **Lowercasing + noise injection during training** | 3 | **78%** | **90%** | **87%** | **35%** |
| Remove Teacher distillation | 3 | 67% | 64% | 43% | 100% |
| Remove residual & long-tail weighting | 1 | 70% | 66% | 41% | 100% |
| Remove window alignment | 1 | 71% | 66% | 37% | 100% |

- **What helped**: Lowercasing and training with injected noise. The trade-off was 4 KiB benign FPR rising from 1.3% to 3.4%.
- **No clear benefit**: Distillation, residual weighting, and window alignment.

---

## 6. v4: the first genuine gain after fixing the exam

`v4` was trained on `v3.0` data with the architectural fixes documented in [Document 10](./10-algorithms-and-training.md). Evaluation moved to the brand-new `eval_fresh` exam: live honeypot attacks, exploit samples written by independent authors, and unseen chat and technical docs—sources that never enter training.

Thresholds are calibrated on whole benign **requests**, making these numbers stricter than Section 3; the two tables are not directly comparable. `v4` results are 3-seed averages.

| Test | FPR budget | `v3` | **`v4`** | TF-IDF |
| --- | ---: | ---: | ---: | ---: |
| Attacks from unseen sources (2,678) | 0.1% | 47.4% | **81.7%** | 51.5% |
| Attacks from unseen sources | 0.5% | 70.9% | **85.7%** | 78.6% |
| 2025–2026 CVE | 0.1% | 23.7% | **60.8%** | 49.7% |
| 2025–2026 CVE | 0.5% | 47.3% | 63.9% | **65.3%** |
| blazehttp | 0.1% | 22.0% | **65.7%** | 28.6% |
| blazehttp | 0.5% | 42.6% | **71.0%** | 58.8% |
| Actual FPR on unseen benign requests | 0.5% | 0.92% | 0.06% | 0.03% |

### Combined with `wafi-semantic`

| Test (0.5% FPR budget) | Engine alone | + `v3` | **+ `v4`** |
| --- | ---: | ---: | ---: |
| Attacks from unseen sources | 82.0% | 85.9% | **92.3%** |
| 2025–2026 CVE | 73.0% | 76.6% | **79.0%** |
| httpparams | 96.8% | 98.0% | **98.4%** |

### Evasion resistance

| Attacker technique | `v3` | **`v4`** |
| --- | ---: | ---: |
| Bypass via mixed casing | 97.5% | **0%** |
| Bypass via splitting keywords with comments | 17.8% | **0%** |
| Bypass via appending ordinary words | 100% | **31.7%** |
| Unseen rewrite transforms not in training | 9.8% | 11.6% |
| Combined rewrites | 100% | **33.8%** |
| Recall when hidden inside 4 KiB text | 34.0% | **83.5%** |

### Contribution of each step

Measured on `val` attacks with no near-duplicates in `train`, macro-averaged across sources, 2 or more seeds:

| Step | 0.1% FPR tier | 0.5% FPR tier |
| --- | ---: | ---: |
| Initial `v4` (noise training) + old data | 9% | 21% |
| Switch to `v3.0` data | 75% | 87% |
| Fix amplification of unseen n-grams | 82% | 90% |
| Shrink window to 128 bytes | 83% | 90% |
| Strip comments and collapse whitespace | 82% | 90% |

The final two steps did not raise static recall, but cut the combined-rewrite bypass rate from 57% down to ~20% (measured on `val`).

> The first row is partly depressed because `val` added new sources absent from the old training data, putting the old data at a disadvantage.

### What is still not good enough

- **One-third of rewritten attacks still bypass detection**, so `v4` remains strictly an assistant to `wafi-semantic`, not a standalone blocker.
- **Smaller windows have a trade-off.** A larger-window variant scored 2.3 percentage points higher on unseen-source attacks (at 0.5% FPR), but had a 69.7% combined-rewrite bypass rate. We chose the harder-to-bypass version.
- **Holdout hard-benign FPR is 2.3%**, above the 0.5% budget, ranging from 1.2% to 3.1% across seeds.
- **Vulhub recall is only 32%.** Many Vulhub exploits abuse application logic without looking syntactically like injections at the field level.
- The new exam was opened twice during finalization. Model selection relied only on `val`, but the next version should still add fresh sources.

---

## 7. v5: fixing labels, then adding data

`v5` used the **exact same** model architecture and training recipe as `v4`, changing only the data (`v3.1`): first fixing the labeling pipeline, then adding ~10,000 new attacks and ~14,000 benign samples. See [Document 13](./13-troubleshooting-casebook.md#8-a-complete-investigation-how-v5-overturned-its-own-conclusion) for the full investigation.

The primary exam here was `eval_2026`: honeypot attacks first seen after October 2026, AI-agent penetration tests, attack suites from newly created repos, GoTestWAF, and benign requests from 48 web applications. All models took the same exam; numbers are 3-seed averages with seed ranges in parentheses.

| Test (0.5% FPR budget) | `v4` | **`v5`** | TF-IDF |
| --- | ---: | ---: | ---: |
| **2026 new attacks** (1,295) | 69.7% (66.8–71.4) | **73.8%** (70.5–78.5) | 69.7% |
| Attacks from unseen sources (2,678) | 85.7% (84.4–86.7) | 85.8% (84.7–88.1) | 81.2% |
| 2025–2026 CVE | 63.8% (62.6–65.0) | **66.1%** (64.3–67.6) | 63.1% |
| blazehttp | 70.9% (67.9–72.8) | 72.2% (69.5–76.0) | 55.6% |
| httpparams | 71.0% (65.6–75.0) | 73.1% (70.4–76.7) | 37.3% |
| **Hard-benign FPR** (lower is better) | 1.91% | **0.33%** | 0.88% |

At the stricter 0.1% FPR tier, `v5` and `v4` were effectively tied: 2026 new attacks went from 59.0% to 60.9%, smaller than the spread across seeds.

### Combined with `wafi-semantic`

| Test (0.5% FPR budget) | Engine alone | + `v4` | + `v5` |
| --- | ---: | ---: | ---: |
| 2026 new attacks | 90.7% | 94.7% | **95.2%** |
| Attacks from unseen sources | 82.0% | **92.3%** | 91.6% |
| 2025–2026 CVE | 73.0% | 79.0% | **79.7%** |
| Combined hard-benign FPR | 3.44% | 5.31% | **3.73%** |

Engine version: `dev` branch commit `198bd70`. HTTP 400, 403, and 413 are counted as blocked.

### How to read these results

- **The most certain gain was FPR**: hard-benign false positives dropped to one-sixth of their prior level, helped heavily by test requests from real web projects.
- **Recall edged up, but modestly.** Overlapping seed ranges mean part of the difference could be variance.
- **Evasion resistance regressed**: combined-rewrite bypass rose from 30.5% to 39.6%, driven mainly by appended ordinary words, with wide seed variance (33.9%–47.5%). That became a target for `v6`.
- **`val` overstated the gain.** On `val`, unseen attacks at 0.1% FPR jumped from 85.3% to 93.0%, whereas the fresh exam moved only +1.9 percentage points—because portions of the new sources also entered `val`. **Use `val` to pick candidates, and completely unseen sources to draw conclusions.**

### Note: this exam was opened twice

The first run was invalid: ~1,500 SQL injection requests mislabeled as benign had leaked into the benign threshold-calibration split, pushing `v5`'s threshold to the maximum score and yielding 0% recall at 0.1% FPR. After fixing labels, rebuilding data, and retraining, we ran the exam again without changing the model, recipe, or test questions. See [Document 06, Issue 20](./13-troubleshooting-casebook.md#issue-20-scoring-0-because-the-answer-key-was-wrong).

---

## 8. v6: getting data and evaluation right before training

`v6` used the **exact same** model architecture and training recipe as `v5`, changing only the data (`v3.2`). Before training, we audited the pipeline end to end: how many rare attacks actually made it into `train`, and which ordinary benign formats were completely missing. See [Document 13](./13-troubleshooting-casebook.md#11-pre-v6-data-health-check-8-new-issues) for all 8 issues discovered.

All models took the same exam; numbers are 3-seed averages with seed ranges in parentheses. "Significant" means the gap exceeds the 95% confidence margin accounting for both seeds and sites.

| Test (0.5% FPR budget) | `v5` | **`v6`** | Difference | TF-IDF |
| --- | ---: | ---: | --- | ---: |
| **2026 new attacks** (1,295) | 74.9% (72.6–78.5) | **77.8%** (77.3–78.5) | +2.9, inconclusive | **79.9%** |
| Attacks from unseen sources (2,678) | 86.4% (84.7–88.1) | 87.5% (86.9–88.0) | +1.1, inconclusive | 85.6% |
| 2025–2026 CVE (1,007) | 66.5% (65.6–67.6) | 67.5% (66.7–69.0) | +1.0, inconclusive | **70.3%** |
| blazehttp (658) | 73.2% (71.3–76.0) | **78.7%** (78.4–79.3) | **+5.5, significant** | 67.0% |
| httpparams (2,500) | 74.1% (72.2–76.7) | **83.3%** (81.3–85.7) | **+9.3, significant** | 67.6% |
| Special benign formats & short values, FPR (2,247) | 7.85% | **0.06%** | | 0.76% |
| Clean URLs, FPR (221) | 2.3% | **1.2%** | | 0.5% |
| Hard-benign FPR (5,000) | **0.21%** | 1.07% (0.24–1.94) | **+0.9, significantly worse** | 0.38% |
| Combined-rewrite bypass (lower is better) | 37.9% (33.5–42.0) | **32.0%** (28.4–35.1) | overlapping ranges | 99.4% |

> `v5` numbers differ slightly from [Section 7](#7-v5-fixing-labels-then-adding-data) because thresholds were recalibrated on `v3.2` benign requests.

At the stricter 0.1% FPR tier: 2026 new attacks went 60.9% → 64.8%, `httpparams` went 60.6% → 72.3% (significant), and all other differences were inconclusive; hard-benign FPR was 0.05% → 0.04%.

### Combined with `wafi-semantic`

| Test (0.5% FPR budget) | Engine alone | + `v5` | + `v6` |
| --- | ---: | ---: | ---: |
| 2026 new attacks | 90.7% | 95.3% | **96.0%** |
| Attacks from unseen sources | 82.0% | 92.0% | **92.5%** |
| 2025–2026 CVE | 73.0% | 79.8% | 79.8% |
| Combined hard-benign FPR | 3.36% | **3.55%** | 4.36% |

### How to read these results

- **The clearest win was stopping false positives on unusual benign formats.** Legacy-encoded Chinese/Russian strings and serialized PHP data triggered heavy false blocks in `v5`, but almost none in `v6`.
- **Recall did not regress on any exam**, and rose significantly on two external benchmarks. The +2.9 lift on 2026 new attacks sits within error bars and is not proven.
- **Seed variance shrank.** On the 2026 exam, spread narrowed from 5.9 percentage points to 1.2.
- **Hard-benign FPR worsened.** Inspecting one seed revealed 44 of the 54 new false positives came from a single e-commerce site's cookie value `||`—a real false positive, though localized rather than systemic.
- **Long-content FPR also rose**: padding benign text to 14 KiB increased FPR from 3.2% to 6.3%, while recall on attacks hidden inside rose from 86.2% to 90.5%.
- **TF-IDF scored higher on two exams**, yet at 0.1% FPR it catches only 43.4% of 2026 new attacks and is 100% bypassed by appending a few ordinary words—so it cannot replace `v6`.

### Post-exam rule: skip scoring very short values

Two- or three-character values like `||` or `0:` carry no reliable attack signal on their own, yet if one sits in a site's cookie, every single request to that site gets blocked. Values shorter than 4 characters after decoding are now scored `0` by the model and left to the deterministic engine. Model weights were untouched; thresholds were recalibrated on `val`.

| Test (0.5% FPR budget) | Without rule | With rule |
| --- | ---: | ---: |
| Hard-benign FPR | 1.07% | **0.28%** |
| Combined hard-benign FPR (with engine) | 4.30% | **3.50%** |
| Attacks from unseen sources | 87.5% | 87.8% |
| 2025–2026 CVE | 67.5% | 67.7% |

Because this rule was **devised after looking at this exam's errors**, its effect on other traffic may be smaller. The 2026 exam was not reopened.

### Note: `v6` was evaluated twice

After the first `v6` evaluation, hard-benign FPR spiked to 1.72%, mostly from a single cookie value `0:`. Tracing it showed zero short-integer benign values in `train`. After adding short values and retraining, we evaluated again. The table above reports the second run; the first scored 73.7% on 2026 new attacks.

Nothing was changed based on the 2026 exam questions between the two runs, yet the higher second score **may include some luck**. The next release needs a fresh exam.

---

## 9. Summary of Lessons

**Evaluation**

1. **Always compare versions on the exact same exam.** Data cleaning alters the exam too—higher scores do not prove a better model.
2. **Train at least 3 random seeds.** Otherwise improvement is indistinguishable from luck.
3. **Change one variable at a time.** Changing eight things at once hides which one worked.
4. **Compare against the simplest baseline and the existing engine first.** Comparing only against your previous version creates false confidence.
5. **Guard holdout splits against near-duplicates.** Sampling showed 82% of holdout attacks had near-duplicates in `train`; exact dedup is not enough.
6. **Always play the attacker.** A 99% static recall collapses under a few appended ordinary words.
7. **Default to benign when there is no evidence.** If short plain words like `Foo` score high, inspect the model architecture instead of pouring in more data.

**Data**

8. **Print false positives and misses and read them with your own eyes.** Most dirty data and `v4`'s structural bug were caught this way.
9. **Deduplicate both attacks and benign samples.** A few dozen near-identical benign requests can shove the 0.1% FPR threshold up to 0.98.
10. **Decode before scoring, and score decoded views independently with `max`.** Concatenating decoded text onto the raw string lets the wrapper dilute the payload.
11. **Formats must never leak the label.** Every format needs both attack and benign examples; filling only one side just flips the shortcut.
12. **Account for every dropped row.** Before `v6`, both our rarest attacks and our simplest plain integers were silently dropped by our own rules.

**Engineering**

13. **Load `DeBERTa-v3` explicitly in `float32`.** Default half precision produces `NaN` immediately.
14. **Read JSONL with `open(..., newline="\n")`.** Python's `splitlines()` splits mid-record on `\u2028`.
15. **Higher training loss does not mean a worse model.** Label smoothing and hard-example weighting both raise raw loss—judge by exam metrics.

---

> **Previous**: [10. Algorithms & Training Principles](./10-algorithms-and-training.md) · **Next**: [12. Industry Insights, Unified Evaluation Framework, and Roadmap](./12-industry-insights-and-roadmap.md)

# 03. The Data Journey: What We Saw, Why We Changed It, and What Happened Next

**English** · [中文](zh/03-data-journey.md)

> [Docs home](README.md) · [Playbook & conclusions](01-training-playbook.md) · [Model journey](02-how-we-got-here.md) · [Data journey](03-data-journey.md) · [Terms & scoring](00-terms-and-scoring.md)

**Most of the performance came from data, not architecture.** Even after the dataset snapshot was frozen, simply changing how benign samples were fed lifted capped scores by 14 to 23 points; switching architectures was worth only a fraction of a point to two points.

This document walks chronologically through how the dataset reached its current form. Every step answers five questions: **what we saw → how we reasoned → what we changed → what happened → how that decided the next step**.

- Not a single step was planned up front. After the initial release, **every change came either from reading the previous version's errors or from a targeted data audit**.
- The first half (Sections 1–4) modified **the dataset itself**: `v1.0` through `v3.4`, 10 versions built across 2026-12-30 and 2026-12-31.
- The second half (Section 6) froze the snapshot and changed **how training consumed it**, starting 2027-01-01.

Individual deep-dives live in [Doc 13](13-troubleshooting-casebook.md), the model thread in [Doc 02](02-how-we-got-here.md), and terminology in [Doc 00](00-terms-and-scoring.md).

```mermaid
flowchart TD
    A["v1.0-v1.2: close shortcuts<br/>guessing right without reading content"] --> B["v2.0-v2.1: fix balance & clones<br/>41 FP slots filled by one template"]
    B --> C["v3.0: fix source composition<br/>91% of benign data from one source"]
    C --> D["v3.1: fix labels & add attacks<br/>88% of command injection dropped by rule"]
    D --> E["v3.2: add pipeline accounting<br/>benign GBK, PHP, short numbers never taught"]
    E --> F["v3.3: read labels row by row<br/>build a verified answer-key exam"]
    F --> G["v3.4: match the gateway parser<br/>13% of attack values differed from production"]
    G --> H["Snapshot frozen; shift to benign feeding"]
    H --> I["All fields + hard mining + sqrt sampling<br/>269 of 282 FPs were one word"]
    I --> J["Padded samples<br/>attacks hidden in long text: only 9.6% caught"]
    J --> K["Synthetic unlabeled data for distillation<br/>inputs hurt score -> stopped"]
    K --> L["Next: collect new sources, stop recycling old data"]
```

---

## 1. The whole history in one table

| Version | What we saw | What we changed | Outcome |
| --- | --- | --- | --- |
| `v1.0` | Needed a reproducible, leak-free dataset | 12 sources, 1.44M requests, grouped splits by site, date, and CVE | Audit revealed high accuracy from field location alone without reading payload text |
| `v1.1` | Location-only AUC was 0.71 (0.5 = random) | Balanced attack/benign ratio identically at every field location | Dropped to 0.54 and became an automated gate |
| `v1.2` | Plain browser headers fired; attacks were short, benigns long | Attached labels only to fields containing actual attacks; wrapped some attacks in long benign text | Zero mislabeled headers |
| `v2.0` | Changing split seed pushed location AUC back to 0.675 | Switched to exact integer ratio 3 : 5 | Locked at 0.5000 across every split |
| `v2.1` | 5 of the top 8 false positives came from one template | Deduplicated benign samples by structural shape too | Dropped ~24k clones; blazehttp recall recovered 55% → 85% |
| `v3.0` | 91% of benign data from one source; 82% of exam attacks had near-duplicates in train | Capped per-source share, added 9 benign sources; built `eval_fresh` from sources excluded from train | Novel-attack recall jumped 9% → 75% (0.1% FPR) |
| `v3.1` | Command injection lagged; 0 matching shapes in train | Fixed overly broad exclusion rule; added 22 sources | Command injection 88.0% → 94.2%; hard-benign FPR 1.91% → 0.33%; rewrite bypass worsened |
| `v3.2` | Benign Russian, GBK Chinese, and PHP data heavily blocked | Added both benigns and attacks in every format; recovered dropped rare attacks | Special-format FPR 7.85% → 0.06%; two external exams +5.5, +9.3 |
| `v3.3` | Major prior errors mostly traced back to labels; stopped trusting old answer keys | Audited labels row by row, wrote targeted rules; created verified exam | Removed 7,792 scanner probes mislabeled as benign |
| `v3.4` | Python field extractor diverged from the real gateway parser | Exported fields directly via WaFi's gateway parser | Verified-exam leaks into train fell 50 → 0 |
| Benign feeding | 269 of 282 false positives were `base64` | Used all benign fields + hard benign mining + square-root sampling | Capped score: Student +15.6, CNN +14.3, Transformer +22.8 |
| Padding | Short attacks hidden in long text caught only 9.6% | Created padded copies of both attacks and benigns, mixed in at 3%–9% | 9.6% → 95.0% with no drop in capped score |
| Distillation inputs | Only 6,341 truly unlabeled fields left | Spliced 1.16M synthetic mixtures | Inputs themselves cost −3.4 points; stopped |

---

## 2. Cutting off shortcuts first (`v1.0`–`v2.1`)

**The guiding idea in this phase:** The biggest hazard in security datasets is not scarcity — it is **answers written outside the question**. We began by training "blindfolded" models given only field location or byte length, never content. If a blindfolded model scores high, the dataset is broken.

### `v1.0` → `v1.1`: guessing right from field location alone

- **What we saw.** Telling the model only "query parameter vs. Cookie" reached AUC up to 0.86 (0.71 under release-check settings).
- **Reasoning.** Real attacks concentrate in URL parameters, while benign traffic concentrates in Cookies and form bodies. Models happily learn "query parameter = attack."
- **What we did.** Matched the attack-to-benign ratio across every field location and topped up 8 sparse attack classes.
- **Outcome.** 0.71 → 0.54.
- **Next step.** Location was sealed; what other shortcuts remained? We inspected label granularity and length next.

### `v1.2`: wrong labeling unit, and length leaking the answer

- **What we saw.** Ordinary browser `User-Agent` and `Referer` headers triggered alarms. Meanwhile, 90% of attacks were under 215 bytes, whereas covering 90% of benign values stretched to 875 bytes.
- **Reasoning.** A single attack request has a dozen fields with only one malicious payload, yet we had labeled every field an attack. Length disparity also let models guess purely by byte count.
- **What we did.** Labeled only fields actually carrying attack syntax; capped identical shapes at 5; wrapped 15% of attacks inside benign prose ranging from 200 bytes to 2.2 KiB (beginning, middle, and end).
- **Outcome.** Zero mislabeled headers; length-only AUC fell to 0.55 on `locked_holdout` (never completely eliminated — Section 5's table still shows 0.58).
- **Lesson kept.** Choosing the right granularity for labels is the first decision to get right.

### `v2.0`: a two-parts-per-million difference

- **What we saw.** Because the old exam had been inspected too many times, we rotated the split seed — and location AUC suddenly spiked from 0.527 to 0.675.
- **Analysis.** Printing per-location attack rates showed 0.392441, 0.392439, 0.392435… virtually identical. Because AUC cares only about rank order, **even a two-parts-per-million gap separates groups**.
- **What we did.** Replaced floating-point proportions with an exact integer ratio of 3 : 5. We also noticed OWASP CRS tests treated "this rule should not fire" as "benign request," even though many were real attacks of another class, and fixed that too.
- **Outcome.** Locked at 0.5000 on every split, guarded by automated tests.

### `v2.1`: a few dozen clones dictating the entire threshold

- **What we saw.** Strict-tier threshold spiked to 0.980, crashing blazehttp recall to 55%.
- **Analysis.** Instead of tuning the model, we printed the 8 highest-scoring false positives: 5 came from the exact same template differing only in a random token or port. Across 40,000 benign requests, 0.1% FPR allows just **41 slots** — a few dozen clones filled them all.
- **What we did.** Deduplicated benign traffic by structural shape too: at most 5 per shape in training and 2 in exams. Expanded hard benigns from 852 to 2,790.
- **Outcome.** Removed ~24,000 clones and recall bounced back to 85%. **That mostly restored a sane threshold rather than making the model smarter.**
- **Next step.** Individual records looked clean, yet cross-site scores remained shaky — prompting a dataset-wide composition audit.

---

## 3. Making the data look like the real world (v3.0–v3.2)

### `v3.0`: individually clean, collectively skewed

- **What we saw.** By source, 91% of all benign traffic came from one source; `wamm` had 24,065 attacks but only 2,232 benigns; 82% of sampled `locked_holdout` attacks had a near-duplicate in training.
- **Reasoning.** The model could simply learn "looks like `wamm` = attack," and high scores might just reflect memorization.
- **What we did.** Capped per-source share (largest source dropped to 38%); required every source to contain both attacks and benigns; added 9 new benign sources (GitHub docs, security advisories, API examples, multilingual Q&A); annotated every exam item with its nearest-neighbor similarity to training; created `eval_fresh` strictly from sources absent from training.
- **Outcome.** Recall on attacks with no near-duplicate in training rose from 9% → 75% (0.1% FPR) and 21% → 87% (0.5% FPR) — the biggest jump in `v4`. The low starting point was partly harsh on old data because the exam included sources absent from earlier snapshots.
- **Next step.** With overall recall up, the weakest remaining class stood out clearly: command injection at ~87%.

### `v3.1`: not unable to learn — never taught

- **What we saw.** Missed command injections were full of trivial probes like `|echo ...`.
- **Analysis.** Counting that shape in training returned **0 rows**, versus 309 and 531 in the two exams. Tracing backward exposed an exclusion rule: 1,238 `wamm` command-injection requests had the wrong **subtype**, so the whole category had been tagged "noisy" and dropped — discarding 24,690 requests (88%).
- **Pulling that thread uncovered a cluster of labeling defects:**

| Finding | Fix |
| --- | --- |
| One attack tagged with five classes penalized five classes per miss | Assign only the specific class evident from payload syntax |
| Some filter rules ran on training but not on exams | Apply the exact same rules on both sides |
| Self-generated deserialization payloads entered both train and exam; 50% → 98% was fake | Restrict self-generated samples strictly to training |
| 161 .NET attacks from one repository all landed in the exam, 0 in train | Split large repositories by file |
| ~1,500 "benign" requests were actually SQL injections — better models got penalized harder, driving recall to 0% | Remove them at the earliest split stage |
| Asking the model to flag "likely mislabels" turned up 287 shapes, 70% of which were real attacks | Use model scores only to **prioritize review**; decide deletions by inspecting content |

- **Then add new data.** Only after repairing labels did we add 22 public sources (29,031 values), auditing three rounds until sampled mislabels fell from ~5% to ~2%.
- **Outcome** (identical model and recipe, data change only, `v4` → `v5`). Command injection 88.0% → 94.2%; hard-benign FPR 1.91% → 0.33%; fresh 2026 attacks 69.7% → 73.8%. **One regression**: mixed-rewrite evasion worsened from 30.5% → 39.6%.
- **Do we still need more data?** Retraining on 25%, 50%, and 100% of training data gave 69.8%, 77.4%, and 82.7% recall — still rising, but slowing down, showing **we need unseen shapes, not more rows**.
- **Next step.** If one rule silently dropped 88%, counting what we *collected* was not enough. We had to ask: **how much collected data actually reaches the training set?**

### `v3.2`: accounting for the pipeline, then testing with benign inputs

- **Two checks.** First, log every dropped attack with its reason and count. Second, hand-write a benign-input checklist and test `v5` directly on it.
- **What we saw.** Check 1: 2,186 of the rarest attacks were dropped for "insufficient evidence" because they lacked familiar syntax. Check 2 was worse: benign Russian (windows-1251) was blocked 100%, PHP serialized data 80%, GBK Chinese 42%, plain numbers 23%. **Transcode the exact same text to UTF-8, and zero were blocked.**
- **Analysis.** Counting benign vs. attack counts for each format in training made it obvious: they appeared almost exclusively inside attacks.

![Attack share across special formats in training, benign false-positive rates before and after fixing, and distinct attack shapes from v3.0 to v3.4](assets/data-path/01-what-train-held.svg)

**How to read it:** On the left, those formats were 87%–100% attack in `v3.1`; in the middle, the model therefore learned "weird format = attack," and adding both sides virtually eliminated the false alarms. On the right, distinct shapes among rarer attack classes grew sharply from `v3.0` to `v3.4`, led by command injection.

- **What we did.** Converted benign text into legacy encodings and rewrote JSON as PHP serialized strings (~8,650 rows), **and wrapped attacks in the exact same formats** (~3,900 rows). Added 1,616 frequent short values. Recovered the dropped rare attacks. Added a clean copy of every attacked URL.
- **Why attacks had to be added too.** Our first attempt added only benign PHP: false positives dropped, yet recall on attacks hidden inside PHP plunged from 99.8% to 92.3% — the model flipped to "PHP is always benign." Adding both sides restored recall to 97.1%.
- **Outcome** (data change only, `v5` → `v6`). Special-format FPR plunged from 7.85% → 0.06%; blazehttp +5.5, httpparams +9.3 (both outside error bars); mixed-rewrite evasion improved 37.9% → 32.0%. **One regression**: hard-benign FPR rose 0.21% → 1.07%, mostly one site's cookie value `||`.
- **Handling that regression.** Two- or three-character strings cannot be separated by content alone, **no matter how much data you add**. We resolved it with a rule: values under 4 characters after decoding bypass the model, bringing FPR down to 0.28%.
- **Next step.** Because most big setbacks stemmed from bad labels, we decided to read labels *before* training next.

Note: `v5`'s hard-benign FPR was listed as 0.33% in the prior subsection and 0.21% here because thresholds were recalibrated using `v3.2` benign requests.

---

## 4. Aligning labels, exams, and the gateway (`v3.3`–`v3.4`)

### `v3.3`: distrust the old answers and read them first

- **Reasoning.** Previously, we discovered bad labels only after a model tripped over them. This time we reversed the order: **audit labels before training**.
- **What we found and fixed:**

| What we read | Action taken |
| --- | --- |
| 7,792 scanner probes labeled benign in training (e.g., URLs with quotes and semicolons) | Drop outright; do not relabel as attack |
| 16,377 `wamm` requests labeled attack that were mere scanner noise containing no payload | Drop |
| Double-encoded attacks looked "clean" after a single decode pass | Decode twice; URL attacks jumped from 3 to 218 |
| Attacks hiding in uncommon HTTP headers went unchecked | Inspect all headers; header attacks rose 661 → 749 |
| 183 additional label errors, mostly test-suite titles and descriptions | Added to manual correction table (212 total) |

- **Dry-run every rule first.** Each candidate rule ran across the entire dataset first to inspect what it would delete. **Several first drafts would have deleted real attacks** and had to be narrowed before shipping.
- **New exam `eval_verified`.** Sampled 2,000 requests and audited every single one, dropping 35 mislabeled and 41 ambiguous rows to freeze 949 attacks and 975 benigns. Auditing was performed by an AI assistant, not manually by humans.
- **Outcome.** Training attacks shrank from 59,928 to 55,214 as payload-free noise and `wamm` variants were removed. No standalone model shipped on `v3.3`, so **we cannot assign it a point delta** — its value is making subsequent scores trustworthy.

### `v3.4`: training must see exactly what production sees

- **What we saw.** Training fields had been extracted by a Python script mimicking the gateway. Diffing it against the real gateway parser showed **13% of attack values and 29% of benign values were missing or truncated**.
- **Reasoning.** Training on text that never occurs in production guarantees train-serve skew no matter how good the model is.
- **What we did.** Replaced the Python mimic by calling WaFi's real parser directly. Re-running leakage checks *after* decoding caught 50 verified-exam items hiding under alternate encodings in train and 40 in val — all removed. Recovered ~370 attack labels lost to encoding mismatches between the two parsers.
- **Outcome.** Both leak counts dropped to 0. Training set: 53,379 attacks, 56,136 augmented attacks, and 182,525 benign samples. This became snapshot `20261231_v3.4`, shared across all four formal paths.
- **Next step.** With production-identical parsing and audited labels in place, serious model comparisons were finally worth running.

---

## 5. What each version's training set actually contained

The sections above describe what we *intended* to change; this table reports **measured counts**, recomputed with one uniform script:

| Metric | `v3.0` | `v3.1` | `v3.2` | `v3.3` | `v3.4` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attacks | 47,054 | 54,826 | 59,928 | 55,214 | 53,379 |
| Augmented attacks | 41,854 | 45,302 | 51,204 | 51,337 | 56,136 |
| Benign | 148,180 | 166,880 | 185,220 | 177,585 | 182,525 |
| Benign / attack source count | 14 / 13 | 20 / 23 | 21 / 20 | 21 / 20 | 21 / 20 |
| Largest benign source share | 38.3% | 36.1% | 33.3% | 34.8% | 39.0% |
| Top 2 attack sources combined | 84.5% | 75.9% | 72.1% | 69.8% | 70.9% |
| Command injection, distinct shapes | 2,151 | 3,475 | 3,727 | 3,694 | 3,494 |
| Template injection, distinct shapes | 1,444 | 2,256 | 2,632 | 2,643 | 2,513 |
| Deserialization, distinct shapes | 992 | 1,373 | 1,595 | 1,572 | 1,568 |
| NoSQL, distinct shapes | 679 | 823 | 1,052 | 1,064 | 915 |
| Pure numbers in benign set | 0 | 0 | 281 | 279 | 280 |
| Benign values ≤ 8 chars | 620 | 729 | 2,677 | 2,669 | 3,496 |
| Non-UTF-8 values, benign / attack | 51 / 1,929 | 69 / 1,937 | 3,654 / 1,896 | 3,642 / 1,896 | 5,853 / 1,373 |
| PHP serialized, benign / attack | 12 / 27 | 13 / 767 | 2,510 / 811 | 2,510 / 810 | 2,510 / 809 |
| Attacks > 512 bytes | 170 | 504 | 533 | 514 | 393 |
| Location-only AUC | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| Length-only AUC, train / `locked_holdout` | 0.51 / 0.59 | 0.50 / 0.58 | 0.51 / 0.59 | 0.50 / 0.59 | 0.51 / 0.58 |
| Parameter-name-only AUC (if exposed) | 0.89 | 0.88 | 0.92 | 0.92 | 0.92 |

**How to read it:**

- **Fewer attacks after `v3.2` was intentional.** Empty requests and duplicates were stripped while preserving rare attack shapes. More rows do not equal better data.
- **Two structural gaps remained** and later showed up as model weaknesses: two sources still supply 70% of all attacks, and attacks over 512 bytes remain in the low hundreds.
- **The bottom row explains why parameter names stay hidden by default.** Reaching 0.92 AUC from parameter names alone means identifying data sources, not attacks.

Numbers come from `reports/waf_attack_data_versions_v1.json`, computed by `experiments/data/count_dataset_versions.py`. Format counts differ slightly from Doc 13 due to stricter matching rules adopted later. Snapshots prior to `v3.0` were not archived on disk; only commit-log figures survive.

---

## 6. After freezing the snapshot: changing how we feed it

From here onward the snapshot stayed completely frozen — we changed only **which samples training draws, in what proportions, and how they are transformed**. The training pool holds 961,818 requests yielding 26.36M fields and 1.93M unique values: 53,034 attacks and 1,852,251 benigns.

### 6.1 Look at false positives, not averages

- **What we saw.** Previously reported overall recall was 95.8%; switching to full benign traffic and 13-class macro recall dropped it to 71.6%. Printing individual false positives revealed **269 out of 282 were the single word `base64`**.
- **Analysis.** Counting `base64` in the training pool showed 3,195 benign requests carried it, yet not one reached training — for two reasons: every benign value seen in the exam had been excluded unconditionally, and sampling only 1 field per benign request left it unpicked.
- **Fixing cause #1 first.** Common values appearing across ≥3 sites are not leakage; restoring 20,521 such values lifted overall score from 52.97 → 57.59.
- **Next step.** Cause #2 still remained, so we **fixed benign sampling before touching any architecture**.

### 6.2 Three steps on benign samples

Each step was chosen by inspecting whatever false positives remained after the step before:

| Step | What we saw | What changed | Overall score | Capped score |
| --- | --- | --- | ---: | ---: |
| Baseline | | Sample 1 field per benign request (168k values) | 57.0 | 76.6 |
| `a1` | Everyday benign values never seen | Use all fields (1.85M values) | 75.0 | 86.5 |
| `a2` | Remaining FPs were attack-like benigns | Replace 20% with current hardest false positives | 79.7 | 90.5 |
| `a3` | `base64` still ranked #3 in FPs because uniform sampling underweighted frequent tokens | Sample proportional to square root of request count | 88.3 | 91.0 |

(Seed 1. Across 3 seeds, capped score jumped from 76.07 → 91.71, +15.64, 95% CI [11.83, 19.07].)

- **Why square root.** 67% of unique benign values appear just once, whereas the top 1,000 values account for 32% of total occurrences. Linear sampling starves the long tail; square-root sampling trims the top 1,000 down to 2.2%.
- **What did not help.** Linear sampling by raw frequency, raising hard benign mining to 40% (on Student), and case/mutation augmentation did not beat `a3`.
- **Does it generalize across models?** Applying the exact same feeding recipe added +14.3 on CNN, +22.8 on Transformer, and roughly +14 / +9 percentage points on DeBERTa's selection half. **This is a property of the data, not a quirk of one model.**

Details in [Doc 04 §§5–6](04-student-path.md#5-where-the-baseline-actually-fell-short).

### 6.3 Padded samples: if the exam does not ask, you cannot see the hole

- **What we saw.** Across three architectures, long-attack miss rate refused to fall.
- **Analysis.** We paused training and read all 271 long attacks. Sixty-three came from one project, almost all missed, accounting for 58% of misses; beyond 512 bytes, longer length did not increase miss rate. **The problem was not "length," but two tangled issues**: unseen payload syntax, and short attacks drowned inside long benign content.
- **Isolating issue #2.** We embedded 2,000 short attacks verbatim inside six types of long benign wrappers. Standalone recall was ~97%, yet worst-case padded recall crashed to 1.6% (Student), 6.3% (CNN), and 9.6% (Transformer).
- **What we did.** Embedded both attacks and benign values inside long benign text during training. **Benign values must be wrapped too**, or splice boundaries become a shortcut for attacks — the same lesson learned when adding PHP in `v3.2`. Mixing in just 3% (Transformer, CNN) to 9% (Student) was enough.
- **Outcome.** Worst-case padding recall rose to 76.5% (Student), 91.4% (CNN), and 95.0% (Transformer) with zero drop in capped score. Retraining Transformer without padded copies crashed it back to 45.6%, confirming padding data drove the gain.
- **What did not help.** Synthetic filler and larger mixing ratios pushed long-field FPR over cap; duplicating attacks twice changed nothing.

> **In hindsight, we had actually stumbled onto this earlier.** Student's very first round (`a6`) included "hide inside long text" augmentation and hit 80.2% worst-case padding recall — yet without a padding exam, we looked only at overall score and discarded it. **If your exam does not measure a skill, you will throw away the fix even when you find it.**

Details in [Doc 06 §6](06-transformer-path.md#6-padding-short-attacks-hidden-in-long-content-bypassed-almost-everything).

### 6.4 Synthesizing unlabeled text: stopped

- **The idea.** Distillation needed unlabeled text; the plan assumed 3.43M available fields.
- **Checking before starting.** 3.43M was the pre-dedup figure. Benign training already used every field, leaving only **6,341 truly unlabeled fields**.
- **What we did.** Sliced and spliced training samples into 1.16M synthetic mixtures, drawing 300k per epoch.
- **Outcome.** Identical inputs without a teacher **lost 3.39 points**; adding the teacher gained back 3.95 points — a wash, with worse padding resistance.
- **Next step.** Slicing and remixing the data we already own adds zero new information. **Further gains require genuinely new data sources.**

Details in [Doc 07](07-distillation-and-teacher.md).

---

## 7. How we diagnosed issues and chose the next step each time

In retrospect, every major breakthrough followed the exact same diagnostic loop:

```mermaid
flowchart TD
    A["Scores look off:<br/>too bad, too good, or one weak class"] --> B["Print concrete examples:<br/>highest-scoring benigns & missed attacks"]
    B --> C{"Concentrated in a few<br/>repeating shapes?"}
    C -->|"Yes"| D["Count in training set:<br/>how many benigns vs. attacks match"]
    C -->|"No"| E["Group by source, length, and location"]
    E --> D
    D --> F{"What did the count show?"}
    F -->|"0 rows"| G["Audit pipeline:<br/>which rule dropped them?"]
    F -->|"Only one side present"| H["Add both sides"]
    F -->|"Labels are wrong"| I["Fix labels;<br/>use one rule for train & exam"]
    F -->|"Both sides present, still fails"| J["Now change the model<br/>or handle with a rule"]
    G --> K["Same exam, same model:<br/>change only data and re-compare"]
    H --> K
    I --> K
    K --> L["Turn into an automated check<br/>so it never recurs"]
```

**The single highest-leverage habit was "go count it in the training set."** Command injection, GBK Chinese, short numbers, and `base64` — our four biggest discoveries all came from that one step.

We prioritize fixes in this order:

1. **Fix anything that invalidates measurement**: leakage, mislabels, train/exam rule mismatches. Until those are fixed, every comparison is meaningless.
2. **Fix what the model has literally never seen**: zero rows, or one-sided presence.
3. **Tune proportions**: sampling weights and hard benign mining.
4. **Add more data last** — measuring only unseen sources and unseen shapes, never raw row counts.

---

## 8. Mistakes we made with data

| What we did at the time | What went wrong | Current rule |
| --- | --- | --- |
| Marked an entire class noisy because 5% had wrong subtypes | Dropped 88% of command injection, unnoticed until `v3.1` | Every exclusion rule logs exact drop counts and sample examples |
| Added only benign PHP data | Attacks could hide inside PHP | Apply format transforms identically to both attacks and benigns |
| Let self-generated attacks enter exams | Deserialization "98%" was fake | Self-generated payloads go into training only |
| Deduplicate numbers, skip short strings, prefer medium lengths (three sensible rules) | Combined, they left zero short numbers in training | Audit the final output distribution, not just individual rules |
| Excluded every benign value seen in the exam | `base64` was never taught and caused 95% of false positives | Exempt common values shared across multiple sites |
| Sampled 1 field per benign request | Used only 170k of 1.85M benign values | Include all fields, freshly resampled each epoch |
| Deduplicated attacks by shape, but not benigns | A few dozen clones consumed the entire FP budget | Deduplicate both sides by structural shape |
| Wrote a separate Python script to mimic the gateway | 13% of attack values differed from production | Export directly through the gateway's own parser |
| Cited the old "3.43M unlabeled fields" figure directly | Only 6,341 actually remained | Re-count against current data before starting work |

---

## 9. What data is still missing

Ranked by priority:

1. **Attacks from new sources.** Even our best model (`k2`) still misses 31% of unseen long attacks, nearly 80% of JavaScript sandbox escapes, and even the DeBERTa teacher catches only 73.3% of deserialization. All three small models fail on the same items — changing architectures will not fix this.
2. **Benign traffic from real production sites.** Public datasets offer almost no clean, permissively licensed multi-site traffic. The best source is anonymized traffic logged by the gateway in passive (`detect`) mode, which can also calibrate real-world thresholds.
3. **Attack-like benign content.** Source code snippets, security advisories, and search URLs containing words like `select` still trigger false alarms.
4. **Breaking the two-source concentration.** `wamm` and `openappsec_malicious` together still make up 70% of all attacks.
5. **Larger exam sets for rare classes.** The selection half holds just 34 XPath, 58 deserialization, and 61 LDAP attacks — too few to resolve real gains cleanly.
6. **Attacks invisible to our extraction regexes.** Identifying which field holds a payload relies heavily on regexes; syntax they miss is neither taught in training nor graded in exams. Only human spot-checks of discarded rows can catch them.

---

[00 Terms & scoring](00-terms-and-scoring.md) · [01 Playbook & conclusions](01-training-playbook.md) · [02 Model journey](02-how-we-got-here.md) · [Docs home](README.md)

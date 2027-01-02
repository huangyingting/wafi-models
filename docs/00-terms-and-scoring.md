# 00. Terms, Exams, and Scoring Rules

**English** · [中文](zh/00-terms-and-scoring.md)

Documents 01 through 07, the [round-by-round logs](rounds/student.md), and the [data tables](data/README.md) all use the same terminology and scoring rules, collected here in one place. **Come back here whenever you hit an unfamiliar term—no need to read this page cover to cover.**

---

## 1. Terms

**Requests and false positives:**

| Term | Meaning |
|---|---|
| Field | A single value inspected independently by the WAF inside an HTTP request—for example, one query parameter, one header, or one JSON value |
| Long field | A field longer than 512 bytes. Models inspect at most 512 bytes at a time, so longer values must be split into chunks |
| Threshold | The score above which an alert fires, derived backwards from an FPR budget |
| FPR budget | The allowable fraction of benign requests falsely flagged. Evaluated at two operating points—0.1% and 0.5%—counted per whole request |
| Recall / miss rate | The fraction of attacks detected versus missed; the two add up to 100% |
| New sources / unseen sources | Attack sources held out completely from training, used to test how the model handles unfamiliar traffic |

**Training:**

| Term | Meaning |
|---|---|
| Benign feeding / sampling recipe | Keeping the network unchanged and changing only which training samples are drawn and in what proportions |
| Hard benign (hard negative) | Benign values that the current model is most likely to false-positive on. Re-mined each epoch and shown more frequently |
| Padding / embedding | Inserting a value verbatim inside a large block of ordinary content. Attackers use this to evade detection; we also use it during training |
| Shape folding | Replacing long digits and random strings with uniform markers and scoring an additional view |
| Shifted patch grid | Models read input in fixed-size patches; shifting the starting offset randomly during training prevents overfitting to specific positions |
| Distillation / Teacher | Having a larger, slower model (the Teacher) score inputs to train a smaller Student model |
| Seed | The random starting point of a training run. Changing the seed changes final scores, so key conclusions are averaged over 3 seeds |

**Comparisons:**

| Term | Meaning |
|---|---|
| Recipe | A complete training configuration. Codes like `a3` or `k2` match the experiment ledger |
| Champion | The best recipe so far; replaced only when a challenger passes all promotion criteria |
| 95% confidence interval | The plausible range for the true difference. **If it includes 0, neither recipe can be declared better** |
| AUC | Given one random attack and one random benign value, the probability that the model ranks the attack higher. 0.5 is random guessing; 1.0 is perfect separation |

---

## 2. Exams and What Each One Is For

**Used across the four paths (Documents 01–07):**

| Exam | Size | Purpose | When inspected |
|---|---|---|---|
| **Selection half** | 9,808 attack, 60,992 benign requests | Compare recipes and select champions | Every run |
| **Held-out sources** | 18 sources, 14,649 attack requests | Entire sources removed from training to measure generalization to unseen sources | Every run, also part of selection |
| **Padding exam** | 2,000 short attacks, 6 padding types, 2 lengths | Test whether short attacks hidden in long content are still detected | Introduced midway through the Transformer path |
| **Confirmation half** | 11,258 attack, 65,505 benign requests | Verify that selection gains were not luck | Inspected once at the end of each path; **never used for selection** |
| **External suites** | BlazeHTTP, HttpParams, CSIC | Evaluate on third-party benchmarks | At wrap-up; never used for selection |

The selection half and confirmation half are two disjoint halves of the same validation pool split by site, so every site appears in only one half.

**Built into the dataset** (`wafi-datasets`, referenced in Documents 03, 09, 11, and 13):

| Name | Description |
|---|---|
| `train` | Training split, roughly 70% of the corpus |
| `val` | Routine model selection split, roughly 10%. The selection half and confirmation half above come from here |
| `locked_holdout` | Locked evaluation split, roughly 20%. Its errors were inspected during data cleaning, so it is **useful only for comparing versions, not as a truly unseen exam** |
| `eval_fresh` | Sources that never enter training, used to measure generalization |
| `eval_formats` | 2,247 unusual-format or very short benign values, used strictly for measuring FPR |
| `eval_verified` | 949 attacks and 975 benign requests, manually verified line by line and frozen; used to report final scores |

---

## 3. How scores are computed

### 3.1 Overall score

**The overall score is the average of 4 numbers**: 13-class macro recall computed on the selection half and on held-out sources, each evaluated at both the 0.1% and 0.5% FPR budgets.

- **Why average across classes?** SQL has thousands of examples while XPath has only dozens. Plain micro recall would hide a complete failure on rare attack classes.
- **Why include held-out sources?** Most sources in the selection half also appear in training; looking only at the selection half overestimates generalization.
- **Why evaluate at two FPR budgets?** False positives are expensive in a WAF, so checking only the looser operating point is not enough.

### 3.2 False positives are counted per whole request

In the selection half, a median benign request contains 15 distinct field values; if any single field false-positives, the entire request is blocked. Therefore the FPR denominator is the total number of benign requests, and all 60,992 benign requests in the selection half are counted. A 0.1% budget allows at most 60 false-positive requests; 0.5% allows at most 304.

### 3.3 Capped score (cap 10): preventing one word from deciding the winner

A single benign value can be sent repeatedly across hundreds of requests. When that happens, a tiny score shift on one word can swing the overall score wildly and mask the model's real detection ability. When comparing two recipes, we therefore also compute a **capped score (cap 10)**: any single distinct value counts for at most 10 false positives.

There is no single naturally "correct" cap value, and the baseline score varies drastically with the cap, so we enforce two safeguards:

- The capped score is **used only for comparing recipes**; all externally reported recall and FPR numbers count every single false positive.
- To replace a champion, a candidate must not regress under any of four cap settings: cap 3, cap 10, cap 30, and uncapped.

![The baseline score swings dramatically with the scoring cap, while a3 stays stable](assets/student-path/03-caps.svg)

**How to read this:** Student's baseline drops all the way from 83.8 down to 57.6, showing that its false positives are heavily concentrated on repeated values. `a3` drops only from 94.1 to 89.7.

---

## 4. What Counts as a Win

A new recipe must satisfy **all** of the following criteria to replace the current champion:

1. Complete all 3 seeds and be compared by 3-seed average against the champion's 3-seed average.
2. Improve capped score (cap 10) by at least 0.3 points, with the lower bound of the 95% confidence interval strictly above 0.
3. Show no regression under any of the four cap settings (cap 3, cap 10, cap 30, uncapped).
4. Increase long-field miss rate by at most 2 percentage points at both FPR budgets.
5. Keep long-field-induced FPR on benign requests containing long fields within 1.25× of the champion, or at most 0.1%.
6. Regress on padding resistance by at most 2 percentage points.
7. Keep both CPU P50 and P95 latency within 1.5× of that path's baseline.

**One exception:** When padding resistance improves by more than 10 percentage points at both FPR budgets, criterion 2 is relaxed to mean capped score not regressing and CI lower bound above −1, and criterion 3 is relaxed to a maximum drop of 0.5 points.

Confidence intervals are computed by bootstrap resampling sites (or source groups) 200 times, re-calibrating the threshold and recomputing the score difference between the two recipes on each resample. Resampling by site rather than individual request accounts for correlation within the same site; per-request resampling would look artificially overconfident.

**Stopping rule**: All planned directions have been tested, and the last 5 consecutive recipes failed to win.

The rules above are the **final version**. They were revised six times along the way; see [Document 02, Section 3](02-how-we-got-here.md#3-locking-the-rules-before-walking-each-path) for what prompted each revision.

---

## 5. Common Pitfalls When Reading Numbers

- **Never compare two recall numbers measured at different FPRs.** Align the FPR first.
- **Single-seed results are for screening only.** Run-to-run variance is roughly 1 point.
- **The selection half has only 58 long attacks**, so a single request equals 1.7 percentage points. Always read it alongside the 271 long attacks in held-out sources.
- **Compare millisecond latencies only within the same table.** Different tables may use different timing harnesses or request sets.
- **Scores from `v1`–`v6` cannot be compared with scores from the four paths**, because both the exams and the scoring rules changed.

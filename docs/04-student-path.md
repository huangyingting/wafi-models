# 04. Student Path Retrospective: Same Model, Only Benign Feeding Changed

**English** · [中文](zh/04-student-path.md)

> [Docs Home](README.md) · [Playbook & Conclusions](01-training-playbook.md) · [Full Model Journey](02-how-we-got-here.md) · [Full Data Journey](03-data-journey.md) · [Terms & Scoring](00-terms-and-scoring.md)
>
> For this path: [**Round-by-Round Log**](rounds/student.md) (what we hypothesized and changed each round) · [**Full Data Tables**](data/student.md) (per-seed numbers, both FPR budgets, 13-class recall, padding, CPU, training loss)

**Student's final champion is `t2_pad3`, with a capped score (cap 10) of 92.00. Its network is identical to the baseline—every bit of the gain came from training data**, with zero change in CPU latency. That happened in two steps:

1. **Change benign feeding** (`a3_freq`): capped score 76.07 → 91.71. This was the biggest leap.
2. **Add padded samples** (`t2_pad3`): overall score stayed flat, but when short attacks are hidden inside long content, worst-case recall jumped from 1.6% to 76.5%.

A larger network, longer training, and whole-request aggregation brought no reliable gains, which means **this architecture is essentially tapped out**.

| 3-seed mean, 0.5% FPR budget | Baseline `s0` | `a3_freq` | **`t2_pad3`** |
|---|---:|---:|---:|
| Capped score (cap 10) | 76.07 | 91.71 | **92.00** |
| Selection half, 13-class macro recall | 71.6% | 95.7% | **97.0%** |
| Held-out sources, 13-class macro recall | 49.2% | 86.7% | **88.0%** |
| Confirmation half (touched once), 13-class macro recall | 79.5% | 96.0% | **96.3%** |
| Held-out sources, long-field attack miss rate | 71.6% | 50.2% | **49.9%** |
| Short attack hidden in long content, worst recall of 6 styles | Not tested | 1.6% | **76.5%** |
| Single-threaded CPU, P50 / P95 | 0.47 / 2.35 ms | Same | Same |

**Among the three small models, Student is the fastest but detects the least**; our final choice is Transformer `k2`, see [Doc 01, Section 1](01-training-playbook.md#1-final-conclusions). Use Student only when CPU is a hard constraint—and even then, not for direct blocking: it misses half of long attacks from unseen sources, and the strictest 0.1% FPR budget overflows when moved to new traffic.

**How to read this document: Sections 1–14 were written when `a3_freq` became champion and report its numbers; `t2_pad3` is covered in [Section 15](#15-follow-up-retraining-with-padding-data-new-champion-t2_pad3).** For the overall track see [wafi-models#1](https://github.com/huangyingting/wafi-models/issues/1); for the contemporaneous log see [wafi-models#2](https://github.com/huangyingting/wafi-models/issues/2).

---

## 1. Background

We set out to train a small model whose goal is to **detect as many attacks as possible on its own**. How much incremental catch it adds on top of WaFi's existing CRS rules and semantic engine is deferred until all four paths finish. The plan tries four paths in sequence: **Student → CNN → Transformer → Distillation**. Every path uses the same champion-challenger protocol: establish a baseline, compare each new trial strictly against the current champion, promote only when it wins, and stop once headroom is gone.

Definitions of fields, FPR budgets, seeds, selection half, confirmation half, held-out sources, and long fields live in [Doc 00](00-terms-and-scoring.md).

Trial codes (`s0`, `a3`, `c1`, ...) match the experiment ledger. Each is explained on first mention, and the full list is in [Appendix A](#appendix-a-all-trials).

---

## 2. How the data was prepared and why

All data comes from dataset snapshot `20261231_v3.4`. The preparation pipeline works as follows:

```mermaid
flowchart TD
    A["Full HTTP requests<br/>Training pool: 961,818 · Validation pool: 147,571"] --> B["Split into fields using WaFi's own parser<br/>Training pool: 26.36M fields, 1.93M distinct values"]
    B --> C["Clean<br/>Drop anonymization placeholders, external-suite duplicates, verified mislabels"]
    C --> D{"Which pool?"}
    D -->|"Training pool"| E["Training set<br/>53,034 attack values<br/>1,852,251 benign values"]
    D -->|"18 smaller training-pool sources"| F["Held-out sources eval<br/>14,649 attack requests across 3 rotated folds"]
    D -->|"Validation pool, split 50/50 by site"| G["Selection half<br/>9,808 attacks · 60,992 benign"]
    D -->|"Validation pool, split 50/50 by site"| H["Confirmation half<br/>11,258 attacks · 65,505 benign"]
    G -.->|"Attack values in eval sets never enter training"| E
    H -.->|"Attack values in eval sets never enter training"| E
```

### 2.1 Why we split fields with WaFi's own parser

In production, the model sees fields extracted by WaFi. If training used a separate Python parser with different splitting rules, the model would learn inputs it never sees online. Therefore `export_pool.py` calls WaFi's `classifier_fields --structured` directly and **keeps every field of every request**, not just the ones that look suspicious.

Values shorter than 4 characters after decoding are dropped: there is too little signal and labels are unreliable, so those are left to rules.

### 2.2 Every rule and its rationale

| Rule | Why | Impact |
|---|---|---|
| Deduplicate by "lowercase + collapsed whitespace" | The same value differing only in casing or spaces should not count as two examples | Out of 1.87M distinct benign values, this merges roughly 4,000 |
| Attack values appearing in any eval set are excluded from training | Otherwise the exam measures memorization rather than recognition | |
| Benign values appearing in an eval set are excluded by default—**except those sent by at least 3 training sites** | Common words like `base64` and `localhost` appear everywhere and are not data leakage; removing them all blinds the model to ordinary vocabulary (see Section 5) | Restores 20,521 values |
| Drop benign values identical to any attack value | The same string cannot be labeled both attack and benign | Together with eval overlaps, external-suite duplicates, and manually confirmed mislabels, removes 17,719 values |
| Unused unannotated fields inside attack requests are dropped | We have evidence neither that they are malicious nor that they are benign | |
| Every field of a benign request is treated as a benign sample | If the whole request is benign, every field inside it is benign | All subsequent gains build on this |
| Use only attacks that pass label verification | Labels on remaining attack requests are unreliable | All benign requests are exported |
| Drop requests duplicated in external suites | External suites are for final evaluation only and must not leak into training | Fingerprinted against BlazeHTTP, HttpParams, CSIC, and CVE PoCs |

Each attack value carries a 13-bit multi-label tag indicating which attack classes it belongs to (a single value can belong to multiple classes). Benign values have no class tag.

### 2.3 What the training set looks like

- **53,034 attack values from 20 sources, heavily imbalanced.** SQL has 19,565 values while XPath has only 721. Two sources—`wamm` and `openappsec_malicious`—account for 71%.
- **1,852,251 benign values occurring ~25.25M times total, with extreme frequency skew.** 67% of values appear only once, whereas the top 1,000 most frequent values account for 32% of all occurrences.
- **Long attacks are rare.** Only 388 attack values exceed 512 bytes (0.7%), compared with 6.7% of benign values.

The latter two observations correspond directly to this path's biggest win (Section 6) and its biggest remaining gap (Section 9).

### 2.4 Four evaluation suites

1. **Selection half and confirmation half.** The validation pool is split in two by site so any given site lands on only one side. Day-to-day development only looks at the selection half.
2. **Held-out sources.** The 18 smaller sources in the training pool are grouped into 3 folds with roughly balanced class shares. We train 3 models, each holding out one fold and evaluating on the held-out fold. Requests sharing a site or template with sources in other folds are excluded from scoring to prevent leakage. `wamm` and `openappsec_malicious` are too large to leave out without breaking the training distribution, so they are excluded from rotation.
3. **Unseen sources.** `internet_noise`, `indonesia_web_logs`, and `http_tarpit` exist only in the validation pool and never appear in training. There are 474 such requests in the selection half, used as a supporting check.
4. **External suites.** BlazeHTTP, HttpParams, and CSIC. Evaluated only at the end, never used to select trials.

Consequently, **every trial and every seed trains 4 models**: 1 on all training data plus 3 leave-one-fold-out models.

---

## 3. Model

Student is a compact model of about 4.22M parameters that scores each field independently:

```mermaid
flowchart LR
    A["Single field<br/>Lowercased"] --> B["Slice into 512-byte windows<br/>256-byte overlap"]
    B --> C["Extract all 2–5 byte<br/>n-grams per window"]
    C --> D["Hash each n-gram into<br/>65,536 buckets<br/>64 floats per bucket"]
    D --> E["Sum ÷ √n-gram count<br/>concatenated with element-wise max"]
    E --> F["Small MLP<br/>Hidden size 96"]
    F --> G["1 attack score<br/>+ 13 class scores"]
    G --> H["Field score = max window<br/>Request score = max field"]
```

- **Strength: speed.** It just does table lookups, additions, and a tiny MLP.
- **Weakness: no order awareness.** It knows which short n-grams appear in a window, not their order or spacing.
- Class scores assist training only and are not used for alerting.

Baseline `s0_start` carries over the previous best Student recipe: sample 1 field per benign request and train for 3 epochs. To confirm the new harness did not alter model behavior, we first re-scored the legacy weights in the new code—matching legacy scores within 0.001—before running any experiments.

---

## 4. How we evaluated

All four paths share the same rules; full details and rationale are in [Doc 00, Sections 3 and 4](00-terms-and-scoring.md#3-how-scores-are-computed). Key points:

- **Overall score**: average of 4 numbers—13-class macro recall on the selection half and on held-out sources, each at 0.1% and 0.5% FPR budgets.
- **Capped score (cap 10)**: any single distinct benign value counts for at most 10 false positives. Promotion uses this metric.
- **Promotion bar**: full 3 seeds, capped score at least +0.3 higher with a 95% confidence interval excluding 0, and long-field miss rate, long-field FPR, and CPU all within limits.

### Three rule changes along the way

Evaluation rules changed mid-flight. Because rule changes can decide who wins, we record exact timestamps:

| When | What changed | Why |
|---|---|---|
| After reviewing baseline scores, before running new trials | Added capped score; allowed common benign values in training | Baseline false positives came almost entirely from one word |
| **After reviewing `a3` scores** | Long-field FPR counts only alarms triggered by the long field **itself** | Previously it counted any "request containing a long field." Inspecting requests one by one showed nearly all alarms were triggered by short sibling fields—e.g., a 23-byte config path caused 136 alarms. Under the old rule `a3` would have been blocked |
| After reviewing whole-request models | Whole-request models must be scored with transplanted backgrounds; all comparisons are against the champion's 3-seed mean | Whole-request models scored by recognizing the source (Section 8); the champion's seed 1 was weak, so comparing only against seed 1 overstated challengers |

The second change directly affected whether `a3` could become champion and deserves the most scrutiny. To guard against selection bias, we added two extra checks at the end: the untouched confirmation half and a stricter data split (Section 10). `a3` won decisively on both.

---

## 5. Where the baseline actually fell short

**On all benign traffic, the baseline scored far below the previously reported 95.8%.** Earlier evals used only a subsample of benign requests. Switching to all 60,992 benign requests gave 92.5% overall recall at 0.5% FPR—and only 71.6% 13-class macro recall.

We then listed the highest-scoring benign requests one by one to see which field fired. The picture was unmistakable:

> On seed 1 under the 0.5% budget, the baseline produced 282 false positives—**269 of them from a single word: `base64`**. The other two seeds behaved the same way.

![Baseline false positives are concentrated in a single repeated value](assets/student-path/02-repeated-values.svg)

The x-axis orders distinct benign values from highest score to lowest; the y-axis shows cumulative false-positive requests. A tall vertical jump means that single value is repeated across many requests.

Having `base64` ranked near the top caused two problems:

- **The 0.1% budget couldn't be spent.** The budget allows 60 requests, but lowering the threshold below `base64` adds 269 alarms in one jump, forcing the threshold to stay above it. The three seeds ended up spending only 10, 22, and 4 of their 60 allowed alarms, missing every attack that scored below `base64`.
- **The 0.5% budget was almost entirely consumed by `base64`.** Out of 304 allowed false alarms, it took 269.

Why did the model give `base64` such a high score? Because **it was absent from the baseline's training set—nothing ever taught the model that the word is benign**. It actually appeared in 3,195 benign requests in the training pool, yet missed training for two reasons:

- The old rule stripped every benign value that also appeared in eval sets;
- The baseline sampled only 1 field per benign request, leaving most values in a request unseen.

Meanwhile, attacks frequently contain strings like `base64_decode` and `| base64 -d`, so the model naturally treated `base64` as suspicious.

Fixing the first cause via the data rule (Section 2.2) raised the baseline's overall score from 52.97 to 57.59. The second cause dictated our next move: **fix benign sampling before touching the model.**

---

## 6. The three steps that worked: benign data only

![Score progression across the three benign-data steps](assets/student-path/01-ladder.svg)

| Step | What changed | Why | Overall score (seed 1) | Capped score |
|---|---|---|---:|---:|
| `s0` | Sample 1 field per benign request (168,485 values) | Baseline | 57.0 | 76.6 |
| `a1` | Use **all fields** of benign requests (1.85M values; sample 600K per epoch) | Expose the model to the full variety of real benign values | 75.0 | 86.5 |
| `a2` | From epoch 2 onward, replace 20% of benign samples with the current highest-scoring benign values (hard benign mining) | Focus training capacity where the model makes false alarms | 79.7 | 90.5 |
| **`a3`** | Sample benign values proportional to the **square root** of how many requests sent them | FPR is measured per request, so misclassifying a frequent value is expensive | **88.3** | **91.0** |

**The first two steps improved recognition; the third mainly tamed repeated values.** Step 3 raised capped score by only 0.5 while lifting overall score by 8.6. A 2-seed check confirmed the same pattern: overall score +10.0 vs. capped score +1.0 (95% CI [0.2, 2.4]). After `a2`, `base64` was still #3 among false positives; after `a3`, it dropped to #24 on seed 1 and #84 on seed 2.

**Why square-root frequency instead of raw frequency?** Sampling proportional to raw counts hands 32% of the budget to the top 1,000 values, starving rare benign values. Taking the square root trims their share to 2.2%—frequent values still get extra attention without crowding out the tail. Full raw-frequency sampling (`a7`) was also tested and did no better (88.3 / 90.8).

Other ideas tested in the same batch were not adopted:

- `a5`: raising hard benign share from 20% to 40%. Score unchanged, while long-field miss rate worsened (19.0% vs. 12.1%).
- `a4`, `a6`: adding rewritten variants (case changes, whitespace swaps, embedding into long text) to both attacks and benigns. `a6` gained only +0.1 capped score while long-field FPR jumped from 0.026% to 0.134%.
- `a8`: preserving character case. No help.

Whenever rewrites are applied, attacks and benigns must receive the exact same transforms; otherwise the model learns "rewritten = attack." Case randomization was restricted to SQL, Expression, and XSS, because `cAt /ETC/passwd` cannot execute on Linux and should not be labeled an attack.

### Three-seed average for `a3`

Overall score jumped **57.59 → 89.68**. Capped score jumped 76.07 → 91.71 (+15.6, 95% CI [11.8, 19.1]).

![Detection recall across false-positive-rate budgets](assets/student-path/04-detection-curve.svg)

Shading shows the 3-seed range. The baseline curve stays nearly flat below 0.5% FPR because `base64` blocks the threshold; `a3` dominates at every budget.

![Per-class recall for baseline vs a3](assets/student-path/05-classes.svg)

The biggest gains came on previously weak classes. On held-out sources, the weakest classes remain **Deserialization (69%) and NoSQL (79%)**.

---

## 7. Why none of the follow-up trials won

After promoting `a3`, we tested 19 more per-field trials across four directions. Only conclusions are summarized here; round-by-round comparison tables and decisions live in [Round-by-Round Log, Section 4 onward](rounds/student.md#4-round-b-four-single-change-trials).

![Overall and capped scores across all Student trials](assets/student-path/06-all-trials.svg)

Left: overall score; right: capped score used for promotion. Light blue shading marks `a3`'s 3-seed range.

**Data and inputs**

- Upsampling rare classes (`b2`), adding decoded views (`b4`), and combining both (`c1`). On seed 1, `c1` beat the champion by +1.3 and looked like a winner; across 3 seeds the gain shrank to +0.3 with CI [−0.5, 1.0]—a tie.
- Shape folding of digits and random strings (`b3`, `c3`, `d1`, `d2`). **This was the only direction with a reliable 3-seed gain**: `d1` improved capped score by +1.2 (CI [0.2, 2.4]). However, its CPU P95 was 2.5× baseline and its 0.1%-budget long-field FPR slightly exceeded the cap, so it was rejected.

**Training recipe**

- 6 epochs (`b1`), EMA weight averaging (`e2`), lower n-gram dropout (`e3`), halved learning rate (`h2`), and plain cross-entropy loss (`h3`) produced no reliable gain.

**Model capacity**

- 4× hash buckets (`f1`), n-grams up to 6 bytes (`f2`), and a wider MLP (`f3`) all stayed within noise. **This indicates the bottleneck is probably not model size.**

**Windows**

- Shrinking window size to 256 bytes (`h1`) dropped capped score by 1.9 below the champion mean.
- Reducing window overlap from 256 to 64 bytes (`h4`): same score, slightly faster P95 (0.95×). Useful, though not a promotion-worthy gain.

`e1` combined `c1` with 64-byte overlap to bring CPU back under the limit (1.46×). It tied `a3` and served as the base for several later trials (`e2`, `e3`, `f1`–`f3`, `g1`).

---

## 8. Whole-request aggregation: higher score, half from recognizing the source

Per-field scoring cannot see relationships across fields. We therefore tried a second stage: keep Student frozen and add a small head that combines all field scores, field names, and positions from a request.

We first tested this on a rerun of `a3` (`a3_again`, seed 1). The first version, `r1`, scored 93.14 directly—+5.6 above its base—which looked like a breakthrough. One suspicion remained: **was it understanding the attack, or recognizing which dataset source the request came from?** Requests from the same source often share field names and headers.

We ran two controls:

1. **Strip only the attack field** while keeping the rest of the request intact. If it still fires, it is matching the background.
2. **Transplant the attack field into a real benign request.** If it stops firing, it was relying on the background.

![Detection recall after transplanting requests onto benign backgrounds](assets/student-path/08-request-background.svg)

| Held-out sources recall, 0.1% FPR budget, seed 1 | Original request | Attack field stripped | Transplanted into benign request |
|---|---:|---:|---:|
| Per-field Student (base) | 79.6% | 2.4% | 79.0% |
| `r1` whole-request aggregation | 88.5% | 3.8% | **83.4%** |

Stripping the attack field rarely triggered alarms, so the model wasn't looking solely at the background. Still, transplanting the background cut the gain from 8.9 percentage points to 4.4—**roughly half the gain came from request background**. Real attackers will not carry our dataset's headers, so all whole-request models are scored exclusively with transplanted backgrounds.

We next tried transplanting half of training attacks into benign requests (`r2`), dropping field names (`r3`), and transplanting 90% (`r4`). They relied less on background than `r1`, but true gains stayed similar.

Finally we put `r2` on top of `e1` for 3 seeds (`g1`): overall score 90.36, capped score +0.5 over `a3` with CI [−0.4, 1.4] (inconclusive), and ~4.5× higher long-field FPR. Rejected.

---

## 9. Biggest remaining gap: long fields

![Miss rate rises with payload length while long attacks are scarce in training](assets/student-path/07-length.svg)

Left: on held-out sources, miss rate starts climbing past 128 bytes and reaches 50% above 512 bytes.

Right: the most plausible lead—**long attacks are scarce in training**. Only 388 training attacks exceed 512 bytes, mostly Shell (139), Deserialization (132), and Template (70); NoSQL has 2, and LDAP has 0.

To be clear: **this is a lead, not yet a proven cause.** Long attacks may also be intrinsically harder. Proving it requires retraining with added long-attack samples.

What we tried and what happened:

![Long-field miss rate versus CPU latency](assets/student-path/11-long-miss-cpu.svg)

- **Shape folding** (`d1`) helped most, cutting held-out long-field miss rate from 50.2% to 43.9%, but blew the CPU budget.
- **Decoded views** (`c1`, `e1`) cut selection-half long-field miss rate from 9.2% to 4.0% and 5.2%. But the selection half has only 58 long attacks (2–3 fewer misses on average); on the larger held-out set (271 attacks), miss rate moved only slightly, to 47.5% and 49.4%.
- **Decoding only short fields to save CPU** was abandoned outright: an attacker can pad a payload past the cutoff and bypass decoding.

---

## 10. Final evaluation

All checks below ran strictly after the champion was locked and played no part in selection.

### 10.1 Confirmation half

Touched once, 3-seed mean:

| | Baseline, 0.1% FPR | `a3`, 0.1% FPR | Baseline, 0.5% FPR | `a3`, 0.5% FPR |
|---|---:|---:|---:|---:|
| 13-class macro recall | 69.2% | **87.1%** | 79.5% | **96.0%** |
| Held-out sources, 13-class macro recall | 44.0% | **68.8%** | 57.8% | **85.4%** |
| Overall recall | 89.2% | **95.4%** | 92.9% | **98.7%** |
| Unseen sources (496 requests), overall recall | 49.5% | **69.2%** | 59.4% | **86.2%** |
| Long-field miss rate (155 requests) | 44.7% | **32.9%** | 37.0% | **25.4%** |

Overall score rose **62.62 → 84.32**; capped score improved by +12.3 (95% CI [8.9, 17.6]). **The improvement holds.**

- `a3` scored 5.4 points lower than its 89.68 on the selection half, mostly at the 0.1% tier; the 0.5% tier held steady.
- "Held-out sources" uses the same attacks as during selection, merely re-thresholded on confirmation benigns, so that row is not independent new evidence.
- **`e1` scored 86.63 on the confirmation half, 2.3 points above `a3`.** It ran alongside as a reference, not a challenger: on the selection half it tied `a3` (89.44 vs. 89.68) at +46% CPU. Switching to it now would turn the confirmation half into a selection set and invalidate it, so we did not switch. Still, it suggests "decoded views + rare-class upsampling" may generalize better to new sites and is worth revisiting on later paths.

### 10.2 Do thresholds transfer?

In production, thresholds must be set ahead of time. Applying selection-half thresholds directly to the confirmation half:

| FPR budget | Actual FPR | Overall recall | Long-field miss rate |
|---|---:|---:|---:|
| 0.1% | **0.30%** | 98.4% | 26.7% |
| 0.5% | 0.39% | 98.6% | 25.8% |

The 0.5% tier stayed under budget; **the 0.1% tier overflowed to 3× its budget**. At 0.1%, the allowance is only a few dozen requests, so a handful of repeated site-specific values can break it. Thresholds must be recalibrated on the target site's own traffic before rollout.

### 10.3 Did the gains come from seeing common benign words?

Partly. We retrained under a stricter rule: any benign value appearing in an eval set—no matter how common—is excluded from training.

![Overall scores across four evaluation protocols](assets/student-path/09-exams.svg)

| Overall / Capped score | Baseline | `a3` |
|---|---:|---:|
| Selection half, standard rule | 57.59 / 76.07 | **89.68 / 91.71** |
| Selection half, strict rule | 52.97 / 75.76 | **72.19 / 88.69** |
| Confirmation half, strict rule | 58.33 / 72.82 | **76.19 / 83.88** |

`a3` wins decisively under both rules. Still, on sites with completely unfamiliar vocabulary, real-world scores may fall below 89.68—treat **72.19 as a conservative floor**.

### 10.4 External suites

![External benchmark results](assets/student-path/10-external.svg)

Standalone `a3` trails the existing WAF, while **combining them catches additional attacks**. Below are results at the 0.1% FPR threshold, formatted as "recall / FPR":

| | WAF only | Baseline only | `a3` only | WAF + Baseline | WAF + `a3` |
|---|---:|---:|---:|---:|---:|
| BlazeHTTP | 91.0% / 5.02% | 57.2% / 0.27% | 78.1% / 0.68% | 94.0% / 5.21% | **94.9%** / 5.56% |
| HttpParams | 97.2% / 0% | 60.9% / 0% | 86.5% / 0.04% | 98.3% / 0% | **98.8%** / 0.04% |
| CSIC | No WAF result | 9.3% / 0% | 16.0% / 0.03% | | |

Two candid caveats:

- **When paired with the WAF, `a3` adds only +0.9 and +0.5 percentage points over the baseline.** Standalone `a3` is much stronger, but most of the extra attacks it catches were already blocked by the WAF.
- **`a3`'s FPR on BlazeHTTP is 0.68%—far above the 0.1% budget** and higher than the baseline's 0.27%. This is the same threshold-transfer issue seen above.

`e1` scored higher on BlazeHTTP (86.7% standalone), but external suites cannot be used to choose models without ceasing to be independent, so we kept `a3`. WAF numbers here come from the `20261230_v2.1` replay, not the latest build.

### 10.5 CPU

Single-threaded on 2,000 benign requests, model inference only (excluding request parsing):

| Trial | P50 | P95 | P95 relative to baseline |
|---|---:|---:|---:|
| Baseline, **`a3`** | 0.47 ms | 2.35 ms | 1.00× |
| `h4` reduced window overlap | 0.46 ms | 2.22 ms | 0.95× |
| `e1` decoded views + reduced overlap | 0.49 ms | 3.44 ms | 1.46× |
| `c1` decoded views | | | 1.82× |
| `d1` decoded views + shape folding (fast variant) | | | 2.49× |
| `c3` decoded views + shape folding | | | 3.72× |

Blank cells had only their ratio formally recorded.

---

## 11. Diagnostic methodology: how each question was investigated

| Question | Method | Finding |
|---|---|---|
| Where do false positives come from? | List top-scoring benign requests, isolate the firing field, aggregate counts by distinct value | 269 alarms came from `base64` |
| Are scores skewed by a few values? | Re-score the same predictions while varying the per-value false-positive cap | Baseline swung from 83.8 to 57.6; `a3` stayed steady |
| Which classes and sources are weakest? | Compute recall broken down by all 13 classes and 18 held-out sources | Deserialization, NoSQL, and `phpggc_objects` were weakest |
| Do long fields actually cause "long-request" FPs? | Inspect flagged requests one by one and check the length of the highest-scoring field | Almost all were short sibling fields |
| Are gains real or random noise? | Rerun the same trial/seed; run 3 seeds; bootstrap CIs by site | Same-seed reruns vary by ~0.7 pts; across seeds by ±1 pt |
| Is the whole-request model spotting attacks or sources? | Strip attack fields; transplant attack fields into benign requests | Roughly half of the gain came from request background |
| Can we save CPU without retraining? | Keep weights fixed; adjust inference window overlap and max decoded length | Less overlap didn't hurt; capping decode length is bypassable |
| Why are long fields weak? | Bucket miss rate by payload length and compare against training length distribution | Very few long attacks in training (clue, not yet proven) |
| Do gains rely on memorizing common words? | Retrain baseline and `a3` under the strict no-overlap benign rule | Partly, yet `a3` still leads decisively |

Length-bucketed miss rates, per-source scores, `base64` ranks, and the 2-seed `a2` vs. `a3` comparison were computed retrospectively from archived scores while writing this report and were not used to select trials.

---

## 12. Lessons learned

1. **Inspect which benign values trigger false positives before redesigning the model.** The baseline's flaw was never learning that `base64` is benign; a larger network wouldn't fix that.
2. **Match training sampling to the false-positive metric.** FPR is counted per request, so sampling must reflect how many requests send each value.
3. **Never trust a single seed.** `c1` gained +1.3 on seed 1, only to shrink to +0.3 across 3 seeds.
4. **Suspect shortcuts whenever scores jump suddenly.** Whole-request aggregation jumped +5.6, largely by recognizing dataset sources.
5. **Make eval sets representative of production.** The exact same baseline scored 95.8% on subsampled benigns, 92.5% on all benigns, and only 71.6% macro-averaged across 13 classes.
6. **Timestamp every rule change** and verify the outcome on untouched data.
7. **Null results are real results.** Wider layers, more buckets, and longer training all failed to move the needle—telling us per-field Student is near its ceiling and it's time to move on.

---

## 13. Final recipe and how to reproduce

Only the first five rows differ from the baseline:

| Item | Baseline | `a3_freq` |
|---|---|---|
| Benign pool | 1 sampled field per request | **All fields** |
| Benign samples per epoch | 168,485 | **600,000** |
| Benign sampling probability | Uniform per distinct value | **Proportional to √(request count)** |
| Hard benign mining | None | **20% of benigns from epoch 2 onward** |
| Batch size | 512 | **1,024** |
| Attack samples | 53,034 per epoch, once each | Same |
| Epochs & optimizer | 3 epochs, AdamW, peak LR 0.004, weight decay 0.0001 | Same |
| Loss | Focal (gamma 1) + 0.3 × class loss | Same |
| N-gram dropout | 40% | Same |

The full recipe lives in `experiments/student/champion.json`. One seed trains 4 models and takes 46–230 seconds depending on GPU contention.

```bash
uv run --no-sync python experiments/data/export_gateway_fields.py           # extract fields
uv run --no-sync python experiments/data/build_train_eval_sets.py           # build training and eval sets
uv run --no-sync python experiments/student/train_student.py champion       # retrain champion, seeds 1 2 3
uv run --no-sync python experiments/student/train_student.py try NAME key=value  # run a new trial (seed 1); add --seeds 1 2 3 for all 3 seeds
uv run --no-sync python experiments/student/train_student.py promote NAME   # promote only if all gates pass; measure CPU separately
CUDA_VISIBLE_DEVICES="" uv run --no-sync python experiments/student/bench_student_cpu.py a3_freq  # measure CPU
```

To regenerate the charts in this document, run from the repository root:

```bash
uv run --no-sync --with matplotlib python experiments/student/plot_student_figures.py
```

Scripts expect local `/data/wafi-work` and `/data/wafi-datasets` (overridable via `WAFI_WORK` and `WAFI_DATASETS`). Raw traffic and weights are not committed to the repo. Training is stochastic, so reruns vary by roughly ±1 point on overall score.

`eval_student_confirm.py` opens the confirmation half. **This confirmation half has already been touched once and must not be reused to select Student trials.**

---

## 14. Open problems and advice for the next three paths

**Open problems**

- Long-field attacks from unseen sources still have a 50.2% miss rate.
- Deserialization (69%) and NoSQL (79%) remain weakest on held-out sources.
- Thresholds at the 0.1% FPR tier do not transfer cleanly across traffic distributions.
- Paired with the WAF, incremental catch over the baseline is under 1 percentage point. The training objective was "detect all attacks" rather than targeting WAF misses; that trade-off is deferred for later review.
- Several eval classes are small: selection half has only 34 XPath, 58 Deserialization, 61 LDAP, and 70 NoSQL requests, making per-class numbers noisy.

**For subsequent paths**

- **CNN and Transformer should adopt `a3`'s benign feeding directly.** Otherwise comparisons confound data changes with model changes.
- **Numbers to beat**: overall score 89.68, strict-rule score 72.19, held-out long-field miss rate 50.2%.
- **Focus on long fields.** Order-aware and longer-context architectures have their clearest advantage over Student here—though long-attack training samples must also be expanded or they may hit the same ceiling.
- **Any model using field names or whole requests must pass the transplanted-background control.**
- **Select models purely on standalone recall.** Incremental gain over the WAF will be judged after all four paths finish, using the dataset's own WAF baseline rather than selecting on external suites.

The next path is CNN: [wafi-models#3](https://github.com/huangyingting/wafi-models/issues/3).

---

## 15. Follow-up: retraining with padding data, new champion `t2_pad3`

**Motivation.** During the Transformer path, we added a padding evasion test: take 2,000 unseen short attacks that models detect at ~97% standalone, embed each inside 1,024 or 8,192 bytes of ordinary text, and measure how many survive. `a3_freq` missed almost all of them. Since an attacker can bypass it merely by prepending filler, retraining specifically for padding resilience was worthwhile.

**Method.** Each epoch, replace roughly 9% of both attack and benign samples with padded versions: the original value is inserted verbatim at a random word-boundary position inside 200–3,000 bytes of benign content. Padding uses four styles—real long text, random words, form fields, and repeated characters—and a portion of benign samples consist purely of padding with no inner payload so the model does not learn "padded = attack." Architecture, epochs, and the rest of the feeding recipe stayed unchanged.

| 3-seed mean, 0.5% FPR budget | `a3_freq` | `t2_pad3` |
|---|---:|---:|
| Capped overall score (cap 10) | 91.71 | 92.00 |
| Held-out sources, 13-class macro recall | 86.7% | 88.0% |
| Attacks standalone | 97.0% | 97.4% |
| Hidden in the 4 trained padding styles | 17.5% | **86.3%** |
| Hidden in 2 unseen padding styles | 3.9% | **79.2%** |
| Worst recall across all 6 padding styles | 1.6% | **76.5%** |
| Pure repeated characters (no attack) false-alarm rate | 33.9% | **0.1%** |
| Long-field benign request FPR | 0.026% | 0.041% |
| Held-out sources, long-field attack miss rate | 50.2% | 49.9% |

- **We cannot claim the overall score improved**: +0.29 with CI [−0.44, 0.92]. Promotion was justified by the dramatic jump in padding resilience without hurting overall score.
- **Unseen padding styles also jumped**, showing the model learned "an attack can appear anywhere inside surrounding text" rather than memorizing the four training padding styles.
- **Held-out long-field miss rate did not budge.** Out of 271 attacks, it missed an average of 135—59 of which (44%) were JavaScript sandbox-escape snippets (63 total in the set, nearly all missed). Holding out that source removed most similar training samples, so padding could not help.
- Two other variants were tried for 1 seed each: only ~3% padded (`t1_pad1`) and raising hard benign share to 40% (`t3_pad3hard`). Both scored slightly worse on padding resilience and were not adopted.

**Confirmation half and external suites.** Evaluated once alongside the Transformer wrap-up, never used for selection:

| 3-seed mean | `a3_freq`, 0.1% / 0.5% | `t2_pad3`, 0.1% / 0.5% |
|---|---:|---:|
| Confirmation half, 13-class macro recall | 87.1 / 96.0% | **90.3 / 96.3%** |
| Confirmation half, unseen sources overall recall | 69.2 / 86.2% | **71.4 / 87.6%** |
| Confirmation half, long-field attack miss rate | **32.9** / 25.4% | 40.9 / **20.2%** |
| Held-out sources (confirmation thresholds), 13-class macro recall | 68.8 / **85.4%** | **71.9** / 82.2% |
| BlazeHTTP, recall | 78.1 / 79.6% | **79.6 / 83.3%** |
| BlazeHTTP, FPR | 0.68 / **0.82%** | **0.46** / 1.20% |
| HttpParams, recall | 86.5 / 88.5% | **89.4 / 95.1%** |
| HttpParams, FPR | 0.04 / **0.05%** | **0.01** / 33.36% |

- Results trade blows, matching the selection-half conclusion: **standalone recall barely changed; the switch is for padding resilience.**
- **The 33.36% FPR on HttpParams reveals a real operational risk.** The harness attaches the same `Host: bench.test` header to every request. Seed 1 scored that hostname just 0.037 above the 0.5% threshold, causing every single request to fire; the other two seeds had 0.04% FPR. In production, if a site's own domain happens to cross the threshold, **the entire site will false-alarm**. Pre-score each site's domain before rollout, or prevent `Host` from triggering alerts on its own.

**We also tried retraining Student on Transformer champion `k2`'s data (`u1_k2data`, 1 seed) with no gain**: capped score 91.31 and 73.5% recall across the 4 trained padding styles—both below `t2_pad3`. That same data did produce a new CNN champion; see [Doc 05, Section 15](05-cnn-path.md#15-follow-up-switching-to-transformers-data-new-champion-u1_k2data). Distillation also failed to improve Student; see [Doc 07](07-distillation-and-teacher.md).

The recipe adds `copies=padded augment=0.3 even_copies=true` to `a3_freq`. Scripts: `experiments/data/build_padded_spliced.py` (generates padded samples) and `experiments/eval/eval_padding_evasion.py` (padding evasion test).

---

## Appendix A: All trials

Long-field miss rate is on the selection half at the 0.5% FPR budget (only 58 attacks, so 1 request = 1.7 percentage points). "Gain" is capped score minus the active champion on matching seeds; brackets show 95% CIs. Because the champion's seed 1 was weak, 1-seed trials look slightly stronger than their 3-seed expectation. `a2` ran on seeds 1 and 2—seed 1 is listed here, whereas the [full data tables](data/student.md) average both seeds, explaining small differences. Padding trials `t1`–`t3`, `u1`, and background-transplanted `r1` are also in the data tables.

| Trial | What changed | Seeds | Overall | Capped | Long miss | Gain | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| `s0_start` | Baseline | 3 | 57.59 | 76.07 | 24.7% | | |
| `a1_all_benign` | All fields of benign requests, 600K/epoch | 1 | 74.96 | 86.54 | 22.4% | +9.9 [8.4, 14.0] | Surpassed by `a2` |
| `a2_hard` | `a1` + 20% hard benign mining | 1 | 79.67 | 90.51 | 12.1% | +13.9 [10.8, 18.0] | Surpassed by `a3` |
| `a5_hard40` | `a1` + 40% hard benign mining | 1 | 79.65 | 90.70 | 19.0% | +14.1 [11.0, 18.1] | Rejected |
| `a4_augment` | `a2` + rewritten variants | 1 | 81.15 | 91.37 | 8.6% | +14.8 [11.1, 19.1] | Merged into `a6` |
| `a3_freq` | `a2` + √(request count) sampling | 3 | 89.68 | 91.71 | 9.2% | +15.6 [11.8, 19.1] | **Champion** |
| `a6_freq_augment` | `a3` + rewritten variants | 1 | 89.52 | 91.06 | 8.6% | +0.1 [−1.7, 2.0] | Rejected, higher long-field FPR |
| `a7_freq1` | `a3` with raw request-count sampling | 1 | 88.31 | 90.84 | 8.6% | −0.1 [−1.6, 1.0] | Rejected |
| `a8_freq_case` | `a3` + preserve case | 1 | 88.13 | 90.34 | 10.3% | −0.6 [−1.9, 0.5] | Rejected |
| `a3_again` | Exact rerun of `a3` | 1 | 87.58 | 90.61 | 8.6% | −0.4 [−1.2, 0.4] | Variance check |
| `b1_epochs6` | Train 6 epochs | 1 | 88.83 | 91.86 | 8.6% | +0.9 [−1.4, 2.1] | Rejected |
| `b2_weak_classes` | Upsample rare classes (up to 8×) | 1 | 89.33 | 91.58 | 6.9% | +0.6 [−0.6, 1.5] | Merged into `c1` |
| `b3_shape` | Shape folding of digits & random strings | 1 | 89.54 | 91.32 | 6.9% | +0.4 [−1.0, 1.8] | Merged into `c3` |
| `b4_views` | Add decoded views | 1 | 89.94 | 92.12 | 5.2% | +1.2 [−0.1, 2.2] | Merged into `c1` |
| `c1_views_weak` | `b2` + `b4` | 3 | 89.80 | 92.03 | 4.0% | +0.3 [−0.5, 1.0] | Tie, CPU over cap |
| `c2_views_weak_long` | `c1` + 6 epochs | 1 | 90.35 | 92.00 | 3.4% | +1.0 [−0.5, 2.8] | Rejected |
| `c3_all` | `c2` + shape folding | 1 | 92.23 | 93.59 | 3.4% | +2.6 [1.1, 4.0] | CPU over cap |
| `d1_shape_diff` | Fast variant of `c3`, window overlap 64 | 3 | 90.22 | 92.93 | 4.6% | +1.2 [0.2, 2.4] | CPU & long-field FPR over cap |
| `d2_shape_diff_3ep` | `d1`, 3 epochs only | 3 | 90.64 | 92.42 | 4.6% | +0.7 [−0.1, 1.7] | Uncertain gain, CPU over cap |
| `e1_base` | `c1` + window overlap 64 | 3 | 89.44 | 91.62 | 5.2% | −0.1 [−1.0, 0.7] | Tie |
| `e2_ema` | `e1` + EMA weight averaging | 1 | 89.25 | 91.75 | 3.4% | +0.8 [−0.9, 1.9] | Rejected |
| `e3_drop2` | `e1` + n-gram dropout 40% → 20% | 1 | 88.50 | 91.18 | 3.4% | +0.2 [−2.0, 1.5] | Rejected |
| `f1_buckets` | `e1` + 4× hash buckets | 1 | 88.99 | 91.75 | 5.2% | +0.8 [−1.5, 2.2] | Rejected |
| `f2_six` | `e1` + n-grams up to 6 bytes | 1 | 89.03 | 91.54 | 3.4% | +0.6 [−0.4, 1.9] | Rejected |
| `f3_wide` | `e1` + wider MLP (96 / 192) | 1 | 89.73 | 92.19 | 3.4% | +1.2 [−0.3, 2.4] | Rejected |
| `g1_request` | `e1` + whole-request head, transplanted background | 3 | 90.36 | 92.22 | 3.4% | +0.5 [−0.4, 1.4] | Uncertain gain, long-field FPR over cap |
| `h1_window` | 256-byte window, overlap 64 | 1 | 87.16 | 89.81 | 6.9% | −1.2 [−2.1, 0.3] | Rejected |
| `h2_lr` | Halved learning rate | 1 | 87.47 | 91.03 | 8.6% | +0.1 [−1.5, 0.6] | Rejected |
| `h3_focal0` | Plain cross-entropy loss | 1 | 87.31 | 90.54 | 8.6% | −0.4 [−1.7, 0.3] | Rejected |
| `h4_overlap` | Window overlap 64 | 1 | 89.45 | 91.93 | 8.6% | +1.0 [−0.5, 2.0] | Tie, slightly faster |

Whole-request aggregation trials built on `a3_again` (seed 1; transplanted-background overall 87.31, capped 90.30), all scored with transplanted backgrounds:

| Trial | What changed | Overall | Capped |
|---|---|---:|---:|
| `r1_request_b` | Whole-request head; randomly mask field names & positions on 30% of requests in training | 90.86 | 92.03 |
| `r2_move` | `r1` + transplant 50% of training attacks into benign requests | 90.69 | 92.14 |
| `r3_blind_move` | `r2`, dropping field names and positions entirely | 89.64 | 91.72 |
| `r4_move9` | `r2`, raising transplant ratio to 90% | 90.50 | 92.27 |

## Appendix B: Per-class attack recall

0.5% FPR budget, 3-seed mean, in %.

| Class | Training attack values | Selection count | Baseline → `a3` | Held-out count | Baseline → `a3` | Confirmation count | Baseline → `a3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| SQL | 19,565 | 4,747 | 96.4 → 98.9 | 2,378 | 69.8 → 93.5 | 5,394 | 96.1 → 99.5 |
| XSS | 12,301 | 2,163 | 97.4 → 99.6 | 1,893 | 65.4 → 92.4 | 2,265 | 98.1 → 99.8 |
| Path | 10,707 | 1,543 | 94.1 → 99.1 | 2,218 | 53.5 → 88.8 | 1,974 | 92.5 → 99.0 |
| Expression / Log4j | 2,343 | 248 | 61.4 → 94.0 | 2,211 | 54.0 → 89.2 | 292 | 72.9 → 92.6 |
| Shell | 4,278 | 821 | 64.1 → 93.2 | 2,585 | 42.5 → 84.6 | 882 | 72.7 → 92.0 |
| Template | 2,730 | 261 | 61.7 → 93.4 | 2,532 | 48.2 → 87.4 | 264 | 71.7 → 91.0 |
| Code | 1,641 | 158 | 55.7 → 94.3 | 1,572 | 44.1 → 86.4 | 186 | 76.3 → 91.4 |
| SSRF | 1,256 | 171 | 62.4 → 90.8 | 1,100 | 40.4 → 87.8 | 141 | 69.0 → 96.7 |
| XML | 1,022 | 137 | 89.3 → 99.8 | 790 | 64.4 → 92.1 | 123 | 90.5 → 99.2 |
| NoSQL | 1,015 | 70 | 61.9 → 98.6 | 1,000 | 32.7 → 79.5 | 114 | 63.5 → 95.9 |
| LDAP | 958 | 61 | 66.7 → 97.8 | 950 | 44.1 → 87.9 | 56 | 73.2 → 95.8 |
| XPath | 721 | 34 | 59.8 → 99.0 | 713 | 53.3 → 89.0 | 52 | 78.8 → 98.1 |
| Deserialization | 1,895 | 58 | 59.8 → 86.2 | 1,860 | 28.0 → 69.1 | 53 | 77.4 → 97.5 |

## Appendix C: Recall across the 18 held-out sources

0.5% FPR budget, 3-seed mean, in %, sorted from lowest to highest `a3` recall.

| Source | Fold | Requests | Baseline | `a3` |
|---|---:|---:|---:|---:|
| `phpggc_objects` | 3 | 849 | 11.3 | 59.5 |
| `wafi_evasion_synth` | 1 | 113 | 26.8 | 66.1 |
| `sandbox_escape_snippets` | 1 | 118 | 29.7 | 80.5 |
| `github_security_tests` | 1 | 3,207 | 40.8 | 83.9 |
| `wordpress_scans` | 3 | 216 | 48.1 | 84.3 |
| `hf_aiwaf` | 2 | 1,044 | 56.5 | 87.1 |
| `modsec30d` | 1 | 1,044 | 41.1 | 87.5 |
| `metasploit_requests` | 3 | 1,063 | 58.9 | 88.9 |
| `nemesida` | 1 | 486 | 46.1 | 90.0 |
| `payloads_curated` | 1 | 917 | 66.5 | 90.8 |
| `wafi_rare_families` | 2 | 1,698 | 65.0 | 92.3 |
| `crs_regression` | 2 | 508 | 43.8 | 93.2 |
| `wstg_examples` | 2 | 199 | 62.5 | 93.3 |
| `nuclei_cves` | 3 | 928 | 80.4 | 93.9 |
| `waftester` | 3 | 1,071 | 72.6 | 94.4 |
| `nuclei_vulns` | 2 | 224 | 80.7 | 94.6 |
| `community_payloads` | 3 | 612 | 70.9 | 96.5 |
| `vps_honeypot` | 2 | 352 | 73.5 | 98.0 |

## Appendix D: Scripts and result files

| File | Purpose |
|---|---|
| `experiments/data/export_gateway_fields.py` | Split full HTTP requests into fields |
| `experiments/data/build_train_eval_sets.py` | Deduplicate, prevent leakage, build training and eval sets |
| `experiments/data/augment_rewritten.py` | Generate rewritten variants (used by `a4`, `a6`) |
| `experiments/student/student_model.py` | Model, training loop, scoring, and comparison rules |
| `experiments/student/train_student.py` | Train, compare, promote champion, write ledger |
| `experiments/student/train_student_request_stage.py`, `eval_student_request_stage.py` | Whole-request aggregation and transplanted-background control |
| `experiments/student/eval_student_confirm.py` | Confirmation half evaluation (touched once) |
| `experiments/student/eval_student_external.py` | External benchmark suites |
| `experiments/student/bench_student_cpu.py` | Single-threaded CPU latency benchmark |
| `experiments/student/check_student_parity.py` | Verify score parity between new code and legacy weights |
| `experiments/student/plot_student_figures.py` | Generate the figures in this document |
| `reports/waf_attack_student_path_v1.json` | Formal results |
| `reports/waf_attack_student_figures_v1.json` | Numbers plotted in figures |

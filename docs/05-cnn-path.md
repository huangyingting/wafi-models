# 05. CNN Path Retrospective: Benign Feeding, Shape Folding, and Shifted Grids to Reliably Beat Student

**English** · [中文](zh/05-cnn-path.md)

> [Docs Home](README.md) · [Playbook & Conclusions](01-training-playbook.md) · [Full Model Journey](02-how-we-got-here.md) · [Full Data Journey](03-data-journey.md) · [Terms & Scoring](00-terms-and-scoring.md)
>
> For this path: [**Round-by-Round Log**](rounds/cnn.md) (what we hypothesized and changed each round) · [**Full Data Tables**](data/cnn.md) (per-seed numbers, both FPR budgets, 13-class recall, padding, CPU, training loss)

**CNN's final champion is `u1_k2data`, with a capped score (cap 10) of 93.81.** It got there in three steps:

1. **Adopt Student's benign feeding** (`n1`): 78.64 → 92.95, the largest jump.
2. **Play to CNN's own strengths** (`j2_shape_slide`): fold long digits and random strings, and randomly shift the patch grid during training → 93.78.
3. **Switch to Transformer champion's training data** (`u1_k2data`): overall score stayed flat, while worst-case recall for attacks hidden inside long content climbed from 6.3% to 91.4%.

| 3-seed mean, 0.5% FPR budget | CNN baseline | Student `a3` | CNN `j2` | **CNN `u1`** |
|---|---:|---:|---:|---:|
| Capped score (cap 10) | 78.64 | 91.71 | 93.78 | **93.81** |
| Selection half, 13-class macro recall | 71.8% | 95.7% | 97.5% | **98.3%** |
| Held-out sources, 13-class macro recall | 62.3% | 86.7% | 88.0% | **88.8%** |
| Confirmation half (touched once), 13-class macro recall | 82.6% | 96.0% | **98.1%** | 98.0% |
| Confirmation half, long-field attack miss rate | 38.7% | 25.4% | 5.8% | **3.0%** |
| Held-out sources, long-field attack miss rate | 78.1% | 50.2% | 45.3% | **36.0%** |
| Short attack hidden in long content, worst recall of 6 styles | Not tested | 1.6% | 6.3% | **91.4%** |
| Single-threaded CPU, P50 / P95 | 2.22 / 9.64 ms | 0.86 / 3.48 ms | 2.78 / 12.13 ms | 2.77 / 12.12 ms |

**What is certain and what is not:**

- **At the 0.5% FPR budget, `j2` outperforms Student `a3` across all four evaluation protocols**, with every 95% confidence interval excluding 0.
- **At the 0.1% FPR budget, moving to new sites makes the gap inconclusive.** On the confirmation half, `j2` averaged +2.9 points over `a3`, but the confidence interval included 0. Comparing `u1` against Student `t2` on confirmation-half capped score was also a tie (−0.5, [−4.1, 3.1]).
- **CPU latency is ~3.2–3.5× Student**, roughly on par with Transformer—yet Transformer `k2` leads by +5.1 points ([0.4, 11.1]) on the confirmation half. Therefore **CNN was not selected**; see [Doc 01, Section 1](01-training-playbook.md#1-final-conclusions).
- **Paired with the existing WAF, `j2` adds very few extra catches over Student**: out of 11,258 confirmation attacks, it catches 13 more at 0.5% FPR and about 7 more at 0.1% FPR.

All CPU numbers in this table were timed with the same harness on the same requests. Student's 0.47 / 2.35 ms in [Doc 04](04-student-path.md) used a different timing harness and cannot be compared directly across documents.

**How to read this document: Sections 1–14 were written when `j2` became champion and report its numbers; `u1` is covered in [Section 15](#15-follow-up-switching-to-transformers-data-new-champion-u1_k2data).** For the overall track see [wafi-models#1](https://github.com/huangyingting/wafi-models/issues/1); for the contemporaneous log see [wafi-models#3](https://github.com/huangyingting/wafi-models/issues/3).

---

## 1. Data: identical to Student, only input representation changed

Because the two paths compare architectures, **the data did not change**: the same snapshot `20261231_v3.4`, the same 53,034 attack values and 1,852,251 benign values, and the same selection half, confirmation half, and 18 held-out sources. For cleaning and anti-leakage rules, see [Doc 04, Section 2](04-student-path.md#2-how-the-data-was-prepared-and-why).

What changed was **how inputs are combined and fed to the model**:

| Input idea | Trials | Why it was worth trying on CNN | Result |
|---|---|---|---|
| Sample benign values by request frequency | `n1` | Proven on Student; without adopting it, we cannot tell data gains from model gains | **Adopted**, largest single jump |
| Shape folding of long digits & random strings (second view) | `j2` | CNN has a narrow receptive field; one long random string fills its entire view | **Adopted** |
| Randomly shifted patch grid | `j2` | CNN reads fixed 8-byte patches; where an attack lands inside a patch shouldn't matter | **Adopted** |
| Read raw bytes directly | `c1`–`c5`, `h2`, `k2` | Unseen substrings can resemble seen ones at the byte level | Undertrained and slower |
| Single 4,096-byte window | `g3`, `h6` | Most long fields wouldn't need slicing | No gain |
| Splice attacks into long benign text | `h3`, `i1`, `j1`, etc. | Only 388 training attacks exceed 512 bytes | Big drop in miss rate, FPR over cap |
| Randomly mask contiguous spans | `i3`, `j3`, `l5`, `r1` | Force the model not to rely on one clue | No gain |
| Add decoded views | `j4`, `l3`, `p1`, etc. | Encoded attacks are easier to recognize once decoded | Helped, but failed one gate |
| Syntax labels | `o1`, `o2`, `p1`, etc. | CNN sees order and can learn syntactic structure | Same as above |
| Whole-request aggregation | `w1` | Fields relate to one another | Entire gain came from source recognition |

---

## 2. Model and how we played to CNN's properties

Student adds all n-grams in a window together and **cannot see order**. CNN sees order and can also pinpoint *which* small region looks suspicious. Architecture of `j2`:

```mermaid
flowchart TD
    A["Single field, lowercased<br/>Sliced into 512-byte windows, 256-byte overlap"] --> B["8-byte patches<br/>Randomly shifted start offset in training"]
    A --> B2["Shape folding: replace long digits &<br/>random strings with uniform tokens, score again"]
    B2 --> B
    B --> C["Extract 2–5 byte n-grams per patch<br/>Look up 65,536-row table, 32 floats per row"]
    C --> D["3 conv layers, width 96<br/>Each patch sees ~64 bytes around it"]
    C --> E["Head 1: whole-window n-gram bag<br/>Similar to Student"]
    D --> F["Head 2: whole-window mean and max pooling"]
    D --> G["Head 3: per-patch local scores, take max patch"]
    E --> H["Sum of all 3 heads = window score<br/>Field = max window, request = max field"]
    F --> H
    G --> H
```

Total parameter count is ~2.34M—2.10M in the n-gram table and only 240K in the network—compared with Student's ~4.22M. CNN has fewer parameters yet runs slower because convolution executes over every patch.

Starting from CNN's properties, we set out to address four things:

| CNN property | Concern or hypothesis | Corresponding design |
|---|---|---|
| Every position produces its own score | Global averaging dilutes a short attack inside long text; taking the max patch should avoid dilution | Per-patch local head (`g1`, `g2`) |
| Reads fixed patch boundaries | Shifting an attack by 3 bytes changes which n-grams fall into each patch | **Randomly shifted patch grid** |
| Knows its patch index | Could memorize "attacks always start near byte 0" | Remove positional embeddings |
| Limited receptive field (~64 bytes around each patch) | A single long random token can saturate the receptive field | **Shape folding** |

**The two bolded items are what actually worked**; evidence is in [Section 5](#5-step-2-play-to-cnns-own-strengths).

---

## 3. How we evaluated

We kept the entire Student evaluation protocol; full rationale is in [Doc 00](00-terms-and-scoring.md#3-how-scores-are-computed). Key points:

- **Overall score**: average of 4 numbers—13-class macro recall on the selection half and on held-out sources, each at 0.1% and 0.5% FPR budgets.
- **Capped score (cap 10)**: any single distinct benign value counts for at most 10 false positives. Promotion uses this metric.
- **Promotion bar**: full 3 seeds, capped score at least +0.3 higher with a 95% confidence interval excluding 0.
- **Long-field miss rate**: may increase by at most 2 percentage points over the champion at both 0.1% and 0.5% FPR budgets.
- **CPU**: neither P50 nor P95 may exceed 1.5× the CNN baseline.

**One rule changed along the way.** Originally, long-field benign FPR could not exceed 1.25× the champion. Because `n1` averaged only 0.67 false alarms across 17,909 benign requests containing long fields, a single extra false alarm would veto any candidate. We revised the gate to "at most 1.25× **or** at most 0.03% (~5 requests)." At the time of the change, `c1`–`c3` had finished and `g1`–`g3` had not; `c1`–`c3` already failed on overall score, so the change altered no decisions.

---

## 4. Step 1: adopt Student's benign feeding

Baseline `n0` was our previous best CNN. Its overall score was 63.61, with huge variance across seeds (58.0 to 68.0).

`n1` left the network untouched and adopted `a3`'s benign feeding—all benign fields, square-root request-count sampling, 20% hard benign mining per epoch—while raising batch size from 512 to 1,024.

| | Baseline `n0` | `n1` | Student `a3` |
|---|---:|---:|---:|
| Overall score | 63.61 | **90.13** | 89.68 |
| Capped score (cap 10) | 78.64 | **92.95** | 91.71 |
| Per-seed overall scores | 68.0, 64.8, 58.0 | 90.7, 90.5, 89.2 | 88.3, 90.6, 90.2 |

**Once again, the biggest jump came from data rather than model changes**, and seed instability disappeared along with it. Even so, CNN led Student by only +1.24 capped score with CI [−0.1, 2.2]—not yet proven better.

---

## 5. Step 2: play to CNN's own strengths

![Step-by-step CNN progression from baseline to j2](assets/cnn-path/01-ladder.svg)

### 5.1 Shape folding and shifted grids are both essential

`j2` added four changes on top of `n1`: per-patch local head, shape folding, randomly shifted patch grid, and removing positional embeddings. To isolate which pieces mattered, we ran full 3-seed ablations across combinations:

![Ablation grid across shape folding, shifted patch grid, and positional embeddings](assets/cnn-path/02-grid.svg)

| 3-seed mean | Local head | Shape folding | Shifted grid | No pos. embed | Capped score | `j2` advantage (95% CI) |
|---|:-:|:-:|:-:|:-:|---:|---|
| `n1` | | | | | 92.95 | **+0.83** [0.32, 2.21] |
| `g2` | ✓ | | | | 92.53 | **+1.25** [0.60, 2.07] |
| `i4` | ✓ | | | ✓ | 92.66 | **+1.12** [0.57, 1.94] |
| `i5` | ✓ | | ✓ | | 92.94 | **+0.85** [0.29, 1.68] |
| `h5` | ✓ | ✓ | | | 93.06 | **+0.72** [0.21, 1.47] |
| `h1`: `j2` without folding | ✓ | | ✓ | ✓ | 92.95 | **+0.83** [0.26, 1.54] |
| `q3`: `j2` without shift | ✓ | ✓ | | ✓ | 92.98 | **+0.80** [0.37, 1.55] |
| `q2`: `j2` with pos. embed restored | ✓ | ✓ | ✓ | | 93.69 | +0.09 [−0.34, 0.47] |
| `q1`: `j2` without local head | | ✓ | ✓ | ✓ | 93.75 | +0.03 [−0.34, 0.57] |
| **`j2`** | ✓ | ✓ | ✓ | ✓ | **93.78** | |

- **Drop either shape folding or the shifted patch grid and capped score falls by ~0.8 points**, with CIs excluding 0.
- **Removing positional embeddings and adding the local head showed no measurable effect.** Keeping them neither helps nor hurts `j2`.
- `q1` and `q2` are simpler and tied on score, but by rule a tie does not replace the champion. Later paths do not need to carry those two over.

Both winning changes work for the exact same reason: **they make the same attack look identical even after shifting its byte offset or swapping out numeric/random tokens.**

### 5.2 Per-patch local head: cannot be used alone

`g1` stripped all global pooling and kept only the max per-patch local score. Selection-half long-field miss rate dropped from 5.7% to 2.3%, but capped score fell by **2.3 points** (CI [1.4, 3.1]): evidence for many attacks is spread across multiple regions that no single patch sees at once.

Restoring global pooling (`g2`) recovered capped score, while erasing most of the long-field benefit: held-out long-field miss rate was 48.2% vs. `n1`'s 49.6%.

**Correction to earlier notes.** Experiment logs 1 and 2 stated that "per-patch local scoring catches long fields" and "all three changes must ship together," based on seed 1 alone. When writing this retrospective we retrained the champion and found that rerunning the *same* seed can swing by 1.1 points, prompting us to fill out the full 3-seed grid above. The first claim does not hold; the second holds only for shape folding plus shifted patch grids.

### 5.3 Results for `j2`

- Versus Student `a3`: capped score **+2.07**, 95% CI [1.24, 3.30].
- CPU P50 / P95: 1.25× / 1.26× baseline, safely inside the 1.5× cap.

---

## 6. What did not work

Only conclusions are summarized here; round-by-round tables and reasoning live in the [Round-by-Round Log](rounds/cnn.md). Below are all trials: overall score on the left, promotion capped score on the right, with light blue shading showing `j2`'s 3-seed range.

![Overall and capped scores across all CNN trials](assets/cnn-path/06-all-trials.svg)

**Direct raw-byte input (`c1`–`c5`, `h2`, `k2`).** In theory this plays most directly to CNN's strengths, yet it performed worst: variants without the n-gram table reached only 86.7–91.3 capped score.

- The main issue was underfitting: epoch-3 training loss was 0.010 vs. 0.0024 for `n1`.
- Pretraining on benign traffic (`c4`) and training for 8 epochs (`c5`) helped, but never caught up—and `c4`'s CPU hit 2.1–2.25× baseline.
- Adding a raw-byte branch alongside the n-gram table (`h2`, `k2`) did not help either.

**At this dataset scale, a hashed n-gram lookup table is far more effective than learning everything from raw bytes.**

**Data ratios.** Upsampling small sources (`h4`) and upsampling rare classes (`l6`) brought no improvement.

**Model capacity.** Narrowing width (`l1`) and using 4 narrower layers (`m3`) stayed within noise. Just as with Student, **model size is probably not the bottleneck**.

**Training recipe.** Longer training (`i6`, `n3`), EMA weight averaging (`n1_ema`), doubling the learning rate (`n2`), increasing class-loss weight (`n4`), and benign pretraining on the n-gram model (`k1`) yielded no reliable gain; higher n-gram dropout (`i7`) clearly hurt.

---

## 7. Long fields: miss rate can be pushed down, but false positives rise with it

![Miss rate by attack length for Student a3 vs CNN j2](assets/cnn-path/04-length.svg)

| Held-out sources miss rate, 0.5% FPR budget | ≤32 bytes | 33–64 | 65–128 | 129–256 | 257–512 | >512 |
|---|---:|---:|---:|---:|---:|---:|
| Student `a3` | 12.0% | 8.6% | 8.9% | 20.4% | 32.6% | 50.2% |
| CNN `j2` | 12.0% | 6.9% | 6.9% | **14.6%** | **24.5%** | **45.3%** |

CNN's advantage shows up mostly above 128 bytes. Still, nearly half of long attacks from unseen sources are missed.

Doc 04 left an untested lead: there are too few long attack examples in training. Here we tested it directly by splicing raw attacks inside 200–3,000 bytes of benign content during training, applying the exact same splicing to benign samples so "spliced boundaries" could not become a shortcut for attacks.

![Trade-off between long-field miss rate and long-field benign FPR](assets/cnn-path/03-long-tradeoff.svg)

- **Miss rate fell sharply.** Selection-half miss rate dropped to 0–1.7%, and held-out miss rate dropped to 29–35%. The lead holds: adding long-attack examples works.
- **But long-field benign FPR jumped to 0.08%–0.17%**, breaking the 0.03% gate.
- Inspecting those false alarms one by one revealed mostly **source code and security advisories** quoting literal attack examples inline. Looking at the field alone, you cannot tell whether text is *discussing* an attack or *launching* one.
- Lowering the splice rate (`l4`, `r3`), combining with random span masking (`j3`), or supervising regions far from the attack as benign (`m1`) all failed to bring FPR back down.

The next lever on long fields is therefore not further model tweaking, but **adding hard benign examples of this kind**—or letting policy know what application context a field belongs to.

---

## 8. Closest challenger: decoded views and syntax labels

Two ideas combined:

- **Decoded views**: URL-decode, Base64-decode, etc., and score the decoded text as well.
- **Syntax labels**: during training, ask an auxiliary head "does this field contain valid SQL/Shell fragments or a complete dangerous construct?" Ground-truth labels are precomputed offline by WaFi's semantic engine across 13 languages. **This head is dropped at inference, adding zero CPU.**

| 3-seed mean | Overall score | Capped score | vs. `j2` (95% CI) | Long-field miss, 0.1% / 0.5% | Why not promoted |
|---|---:|---:|---|---:|---|
| `j2` | 91.79 | 93.78 | | 4.6 / 4.0% | Champion |
| `j4`: decoded views only | 92.54 | 94.36 | +0.58 [**−0.01**, 1.04] | 4.0 / 3.4% | Inconclusive gain; CPU P95 1.52× (slightly over) |
| `p1`: decoded views + syntax labels | 93.23 | 94.61 | +0.83 [0.16, 1.36] | **7.5** / 2.9% | 0.1% long-field miss +2.9 pp (limit +2 pp) |
| `p3`: `p1`, 2× syntax-label weight | 93.18 | 94.70 | +0.92 [0.08, 1.57] | **9.2** / 4.0% | Same, +4.6 pp |
| `r4`: `p1` trained 5 epochs | 93.57 | 94.63 | +0.85 [**−0.17**, 1.62] | 3.4 / 0.6% | Inconclusive gain |

- `p1` was pre-registered as a candidate before seeing its 3-seed results. Since the selection half has only 58 long attacks, +2.9 pp represents fewer than 2 extra misses on average. The gate is sensitive to tiny counts, yet **rules set in advance must not be bent simply because they block a result we wanted**.
- `r4` was expanded to 3 seeds only after noticing its strong seed-1 long-field score—post-hoc selection, which would deserve extra skepticism even if it had passed, and it didn't.
- When we later opened the confirmation half, `p1`'s long-field miss rate was 41.1% (0.1%) and 12.7% (0.5%), versus `j2`'s 34.4% and 5.8%. Blocking it was the right call.

The measured conclusion: **decoded views plus syntax labels are likely worth ~+0.8 points, but their safety on long fields is unproven.**

**Whole-request aggregation (`w1`, seed 1 only).** Adding a whole-request head on `j2` scored 94.97 overall and 96.22 capped (+1.85 over `j2`)—seemingly the best result to date. Applying Doc 04's transplanted-background control dropped it to 93.11 / 94.26, just −0.003 from identically transplanted `j2`: **the entire gain came from recognizing request sources.** Long-field FPR also climbed to 0.56%. Rejected.

---

## 9. Final evaluation

Sections 9.1–9.3 and 9.5–9.8 were run as wrap-up checks after locking `j2`; Section 9.4 was added while writing this report. None of them influenced selection.

### 9.1 Confirmation half

Touched once, 3-seed mean:

| | Student, 0.1% FPR | `j2`, 0.1% FPR | Student, 0.5% FPR | `j2`, 0.5% FPR |
|---|---:|---:|---:|---:|
| 13-class macro recall | 87.1% | **89.5%** | 96.0% | **98.1%** |
| Held-out sources, 13-class macro recall | 68.8% | **72.9%** | 85.4% | **89.7%** |
| Overall recall | 95.4% | **96.5%** | 98.7% | **99.5%** |
| Unseen sources, overall recall | 69.2% | **77.2%** | 86.2% | **95.1%** |
| Long-field miss rate (155 requests) | **32.9%** | 34.4% | 25.4% | **5.8%** |

"Held-out sources" uses the same attacks as during selection, merely re-thresholded on confirmation benigns, so that row is not independent new evidence.

![Capped score gain of CNN j2 over Student a3 across four evaluation protocols](assets/cnn-path/11-gain.svg)

| Capped score delta, `j2` minus Student (95% CI) | Combined | 0.1% tier | 0.5% tier |
|---|---|---|---|
| Selection half | **+2.1** [1.2, 3.3] | **+2.5** [1.3, 4.4] | **+1.6** [0.9, 2.5] |
| Confirmation half | +2.8 [−7.5, 5.7] | +2.9 [−16.6, 8.3] | **+2.7** [1.3, 4.1] |
| Selection half, strict data rule | **+3.2** [2.1, 5.0] | **+4.3** [2.6, 7.3] | **+2.1** [1.2, 3.4] |
| Confirmation half, strict data rule | +1.7 [−5.8, 4.3] | −0.2 [−14.6, 6.0] | **+3.6** [0.8, 4.7] |

Bold indicates a 95% CI excluding 0. **On the confirmation half, the combined gain is not statistically established.** Per-tier breakdowns were computed after opening the confirmation half—helpful for diagnosis, but weaker evidence than pre-planned tests.

**Why is the interval so wide?** Almost entirely because of one site. The confirmation half's 0.1% budget allows only ~65 false positives, and a single 1,232-request site eats most of it: its benign parameters are long numbered lists packed with parentheses and commas, triggering both models. Across site-level bootstrap resamples, when that site is drawn 0, 1, or 2 times, CNN's lead is +3.7, +2.8, and −4.7 respectively. Holding that site fixed at 1 occurrence narrows the CI to [0.3, 5.4].

**At the 0.1% tier, which model wins depends heavily on whether the target site carries traffic like that—so thresholds must be calibrated on target-site traffic.**

### 9.2 Do thresholds transfer?

Applying selection-half thresholds directly to the confirmation half:

| | 0.1% budget, actual FPR | 0.5% budget, actual FPR | 0.5% overall recall | 0.5% long-field miss |
|---|---:|---:|---:|---:|
| Student `a3` | 0.30% | 0.39% | 98.6% | 25.8% |
| CNN `j2` | 0.30% | **0.61%** | 99.5% | 4.7% |

Just like Student, the 0.1% tier overflows to 3× budget. CNN's 0.5% tier also slightly overshoots.

### 9.3 Stricter data rule

Retraining all three models while excluding *every* benign value appearing in an eval set regardless of frequency:

![Overall scores across four evaluation protocols](assets/cnn-path/09-exams.svg)

| Overall / Capped score | Baseline | Student `a3` | CNN `j2` |
|---|---:|---:|---:|
| Selection half, standard rule | 63.61 / 78.64 | 89.68 / 91.71 | **91.79 / 93.78** |
| Confirmation half, standard rule | 67.92 / 75.63 | 84.32 / 85.51 | **87.55 / 88.31** |
| Selection half, strict rule | 59.58 / 78.38 | 73.77 / 89.40 | **84.53 / 92.58** |
| Confirmation half, strict rule | 68.68 / 75.72 | 77.39 / 84.79 | **80.85 / 86.46** |

When deprived of those common benign words on the selection half, Student's overall score plunged 16 points, while CNN dropped only 7. **CNN relies far less on having seen a specific word before**—one of its most valuable properties. (Student was retrained here, so its numbers differ slightly from 72.19 and 76.19 in Doc 04.)

### 9.4 Did detections actually come from the attack

While drafting this report, we noticed CNN trailed Student by 8 percentage points on held-out source `crs_regression`—opposite the trend on every other source—and investigated.

All 508 requests in that source carry `Host: localhost`. On some seeds, `localhost` scored barely above the alarm threshold, **granting credit for the entire source regardless of the attack payload**. That happened on 2 of 3 seeds for Student and 1 of 3 for CNN, explaining the entire gap.

We implemented a stricter credit rule: inside an attack request, any field whose value also occurs in benign requests cannot earn detection credit. We re-scored every per-field model across both paths whose checkpoints were still on disk (Student `a3`'s held-out fold checkpoints were not archived, so they were retrained with the identical recipe):

| | Standard rule | Stricter credit rule |
|---|---:|---:|
| `crs_regression` recall, Student → CNN | 93.1% → 84.9% | 78.6% → **79.9%** |
| Selection overall / capped, retrained Student | 89.64 / 91.74 | 89.51 / 91.56 |
| Selection overall / capped, CNN | 91.79 / 93.78 | 91.75 / 93.70 |
| CNN lead (capped score) | +2.04 [1.24, 3.19] | **+2.14 [1.34, 3.22]** |

**No conclusions change.** Every selection-half trial moved by at most ~0.3 points; the champion stays unchanged; `j4`, `p1`, `p3`, and `r4` are still blocked by the exact same gates. Subsequent paths should adopt this stricter credit rule from day one. Appendix C uses the standard rule, so keep this caveat in mind when reading the `crs_regression` row.

### 9.5 External suites

![External benchmark results for Student a3 and CNN j2](assets/cnn-path/10-external.svg)

At the 0.1% FPR budget, formatted as "recall / FPR":

| | WAF only | Student only | CNN only | WAF + Student | WAF + CNN |
|---|---:|---:|---:|---:|---:|
| BlazeHTTP | 91.0% / 5.02% | 78.1% / 0.68% | 81.2% / 0.57% | 94.9% / 5.56% | 94.7% / 5.44% |
| HttpParams | 97.2% / 0% | 86.5% / 0.04% | **95.9%** / 0% | 98.8% / 0.04% | 99.1% / 0% |
| CSIC | No WAF result | 16.0% / 0.03% | 16.6% / 0% | | |

- Standalone, CNN is clearly stronger, especially on HttpParams. **Paired with the WAF, the two roughly tie.**
- **CNN's 0.5% threshold triggers 1.92% FPR on BlazeHTTP** (vs. 0.82% for Student)—that threshold does not transfer.
- WAF numbers here come from the `20261230_v2.1` replay, not the latest build.

### 9.6 Paired with the current WAF

We sent the eval suites through the current gateway (CRS + semantic engine), recorded what it blocked, and measured how many misses each model rescued. This is for downstream deployment planning only and played no part in selection.

![Missed attacks when pairing Student or CNN with the existing WAF](assets/cnn-path/12-with-waf.svg)

| 3-seed mean | WAF only | + Student, 0.1% / 0.5% | + CNN, 0.1% / 0.5% |
|---|---:|---:|---:|
| Selection half (9,808 attacks), still missed | 278 | 32.7 / 25.0 | **30.3 / 21.0** |
| Confirmation half (11,258 attacks), still missed | 355 | 91.3 / 33.3 | **84.7 / 20.3** |
| Confirmation half, 13-class macro recall | 85.8% | 94.3 / 97.8% | **95.5 / 98.5%** |
| Confirmation half, added FPR | | 0.018 / 0.325% | 0.074 / 0.369% |

- **Adding either model eliminates more than 70% of WAF misses.**
- CNN rescues only modestly more than Student, at a slightly higher incremental FPR on the confirmation half.
- The WAF itself misses only 2/58 (selection) and 9/155 (confirmation) long-field attacks, so the models' long-field weakness matters less behind the WAF than in standalone benchmarks.

### 9.7 CPU

![Single-threaded CPU latency across CNN trials](assets/cnn-path/05-cpu.svg)

Single-threaded on 1,000 benign requests, including windowing, table lookup, shape folding, and model inference, excluding request parsing and decoding:

| Trial | P50 | P95 | vs. `n0` baseline | vs. Student `a3` |
|---|---:|---:|---:|---:|
| Student `a3` | 0.86 ms | 3.48 ms | 0.39× / 0.36× | 1× / 1× |
| Baseline `n0` | 2.22 ms | 9.64 ms | 1× / 1× | 2.6× / 2.8× |
| **`j2`** | 2.78 ms | 12.13 ms | 1.25× / 1.26× | **3.2× / 3.5×** |
| `r2`: narrower `p1` | 2.66 ms | 12.04 ms | 1.20× / 1.25× | 3.1× / 3.5× |
| `p1`: decoded views + syntax labels | 2.89 ms | 13.70 ms | 1.30× / 1.42× | 3.4× / 3.9× |
| `c4`: raw-byte input | 4.68 ms | 21.68 ms | 2.10× / 2.25× | 5.4× / 6.2× |

PyTorch's dilated convolution is slow on CPU, so inference replaces it with an equivalent single matrix multiply matching GPU scores within 0.001. Every CNN uses this optimization, keeping relative ratios fair.

Dropping the uninformative local head (`q1`) cuts latency by only ~5% (1.20× / 1.21× baseline), not enough to warrant changing champions.

### 9.8 Per-class recall and FPR curves

![Per-class recall for Student a3 vs CNN j2](assets/cnn-path/07-classes.svg)

The largest gains were on held-out Deserialization (69.1% → 77.5%) and selection-half SSRF (90.8% → 98.6%). **On held-out sources, NoSQL, XPath, and LDAP did not improve.** Full numbers are in [Appendix B](#appendix-b-per-class-attack-recall).

![Detection recall across false-positive-rate budgets](assets/cnn-path/08-detection-curve.svg)

---

## 10. How much headroom remains

On held-out sources at the 0.5% FPR budget (13-class macro average): Student misses 13.3%, CNN misses 12.0%, and **8.6% are missed by both**—meaning ~70% of CNN's misses are shared with Student.

When two very different architectures fail on the exact same examples, the remaining gap is mostly **data**: patterns missing from training, or inputs genuinely ambiguous from a single field alone. Further tuning of CNN on this same dataset will face sharply diminishing returns.

---

## 11. Diagnostic methodology: how each question was investigated

| Question | Method | Finding |
|---|---|---|
| Did gains come from the model or data? | Keep network fixed, swap in Student's benign feeding | 63.6 → 90.1; the bulk was data |
| Can per-patch local scoring work alone? | Remove global pooling, then restore it | No—attack evidence is often spread across regions |
| Which components of `j2` actually help? | Ablate each piece out of the champion across 3 full seeds | Shape folding and shifted patch grid; the other two had no effect |
| Are long fields missing training data? | Splice attacks into long benign text during training | Yes, though benign FPR rose alongside |
| What causes long-field false alarms? | Inspect flagged fields one by one | Source code and security advisories quoting attack payloads |
| Is the whole-request model spotting attacks or sources? | Transplant attacks into real benign requests | The entire gain vanished |
| Why is the confirmation CI so wide? | Inspect bootstrap count per site vs. score delta | One site dominated the 0.1% tier |
| Why did CNN trail on `crs_regression`? | Isolate the firing field and rescore all trials under the stricter credit rule | `localhost` barely crossed threshold—unrelated to the attack |
| How much incremental value behind the WAF? | Replay eval sets through the live gateway and combine scores | Modest gain over Student |
| How much headroom is left? | Measure overlap of attacks missed by both models | ~70% overlap |

---

## 12. Lessons learned

1. **Align data before comparing models.** Without matching benign feeding, CNN looked 26 points worse than Student; once aligned, it edged ahead.
2. **Invariance to position shifts and arbitrary numbers beats architecture tweaks.** Both winning changes on CNN belonged to this class.
3. **Always run full-seed leave-one-out ablations after promoting a champion.** Relying on seed 1 misread two of the four components in `j2`.
4. **Adding attack data lowers misses but introduces new false positives.** Pair it with benign examples that look attack-like.
5. **Whenever one source spikes or crashes, check which field fired.** A single `localhost` header swung an entire source between 72% and 100%.
6. **Lock rules and candidate declarations upfront.** We were tempted to relax the gate when `p1` missed by <2 requests; the confirmation half later vindicated holding firm.
7. **Standalone performance and WAF-paired value are different things.** CNN clearly beat Student standalone, yet rescued only a handful more attacks behind the WAF.

---

## 13. Final recipe and how to reproduce

| Item | Baseline `n0` | `j2_shape_slide` |
|---|---|---|
| Benign pool | 1 sampled field per request | **All fields; 600,000/epoch, √(request count) sampling, 20% hard benigns** |
| Batch size | 512 | **1,024** |
| Shape folding | None | **Enabled** |
| Patch grid offset | Fixed | **Randomly shifted in training** |
| Positional embeddings | Enabled | **Removed** |
| Scoring heads | N-gram bag + whole-window | **Plus per-patch local head (max)** |
| Network | 8-byte patches, 3 layers, width 96; 65,536 × 32 n-gram table | Same |
| Epochs & optimizer | 3 epochs, AdamW, peak LR 0.0015, weight decay 0.01 | Same |
| Loss | Focal (gamma 1) + 0.3 × class loss | Same |
| Dropout | 25% n-gram, 10% network | Same |

The full recipe lives in `experiments/cnn/champion.json`. Training one seed (4 models) takes ~2.5 minutes solo on an H100, or 7–13 minutes when sharing the GPU.

**Training is not bitwise reproducible.** Retraining seed 1 from scratch with `champion.json` after finishing this write-up produced 91.79 overall score (inside the archived 3-seed range of 90.46–92.86) and 93.25 capped score vs. 94.37 archived—a 1.1-point swing on the same seed. Never draw conclusions from 1-seed gaps around 1 point.

First build the training and eval sets following [Doc 04, Section 13](04-student-path.md#13-final-recipe-and-how-to-reproduce), then:

```bash
uv run --no-sync python experiments/cnn/train_cnn.py champion                   # champion, seeds 1 2 3; reads archive if present (move matching dir out of runs/ to retrain)
uv run --no-sync python experiments/cnn/train_cnn.py try NAME key=value         # try a new recipe (seed 1); add --seeds 1 2 3 for all 3 seeds
uv run --no-sync python experiments/cnn/train_cnn.py promote NAME               # promote only if all gates pass; measure CPU separately
CUDA_VISIBLE_DEVICES="" uv run --no-sync python experiments/cnn/bench_cnn_cpu.py j2_shape_slide
uv run --no-sync python experiments/cnn/eval_cnn_strict_credit.py train \
  && uv run --no-sync python experiments/cnn/eval_cnn_strict_credit.py score \
  && uv run --no-sync python experiments/cnn/eval_cnn_strict_credit.py judge    # stricter credit rule from Section 9.4
```

To regenerate the figures in this document, run from the repository root:

```bash
uv run --no-sync --with matplotlib python experiments/cnn/plot_cnn_figures.py
```

Scripts depend on local `/data/wafi-work`; raw traffic and weights are not committed to the repo. `eval_cnn_close.py confirm` opens the confirmation half. **The confirmation half has already been opened once each for Student and CNN and must not be reused to select trials on either path.**

---

## 14. Open problems and advice for the next two paths

**Open problems**

- Long-field attacks from unseen sources still suffer a 45.3% miss rate. Splicing cuts it to 29–35% at the cost of breaking the FPR cap.
- Thresholds at 0.1% FPR do not transfer across traffic distributions, and CNN's 0.5% threshold also slightly overshoots.
- Both models false-alarm on long numbered lists containing parentheses and commas.
- Held-out NoSQL recall (79%) did not budge.
- `r2` (narrowed `p1`) achieved the highest seed-1 capped score of any trial (94.96) at `j2`-level CPU, but was never run for 3 seeds so its true gain is unknown.

**For Transformer**

- **Numbers to beat**: overall score 91.79, capped score 93.78; strict data rule 84.53 / 92.58; held-out long-field miss rate 45.3%.
- Adopt the same benign feeding and the stricter credit rule from Section 9.4 right away.
- CNN patches see only ~64 bytes around them; Transformer's clearest structural advantage is longer range. **If it does not win on attacks longer than 128 bytes, it isn't worth paying more CPU.**
- Carry over shape folding directly; adapt the shifted patch grid to a Transformer-appropriate form following the same principle.
- Test decoded views and syntax labels early—they came closest to winning on CNN.

**For Distillation**

- Beyond the planned DeBERTa teacher, **also test CNN teaching Student**: keep Student's CPU while trying to capture CNN's advantage on unseen sources and long fields.
- Include plenty of hard benigns in distillation transfer data so CNN's false positives aren't distilled along with its strengths.

**For Data**

- Collect more "attack-looking benigns": numbered lists, source code, security advisories, and technical articles.
- Keep choosing models on standalone recall. Once all four paths finish, split attacks into WAF-caught vs. WAF-missed to decide whether to train specifically for the latter.

The next path is Transformer (now complete); see [Doc 06](06-transformer-path.md). Notably, the expectation that "Transformer's longer range will win on long attacks" did not pan out—long-field improvements came from padding training, not attention.

---

## 15. Follow-up: switching to Transformer's data, new champion `u1_k2data`

The Transformer path uncovered that models across all three paths could be bypassed with padding (test setup in [Doc 04, Section 15](04-student-path.md#15-follow-up-retraining-with-padding-data-new-champion-t2_pad3)). We first retrained CNN on Student's padding data, then trained it directly on Transformer champion `k2`'s data:

| 3-seed mean, 0.5% FPR budget | `j2` | `s1_pad1` | `s4_pad3hardplain` | **`u1_k2data`** |
|---|---:|---:|---:|---:|
| Long-content attack augmentation | None | Padded copies, ~3% | Padded copies, ~9% (off in last epoch) | Real long text splicing only, ~3% |
| Hard benign share per epoch | 20% | 20% | 40% | 40% |
| Overall score | 91.79 | 92.79 | 92.16 | 92.33 |
| Capped overall score (cap 10) | 93.78 | 93.72 | 93.52 | **93.81** |
| Held-out sources, 13-class macro recall | 88.0% | **90.8%** | 89.2% | 88.8% |
| Hidden in the 4 trained padding styles | 39.5% | **95.8%** | 95.1% | 93.4% |
| Hidden in 2 unseen padding styles | 76.2% | 96.1% | 95.5% | **96.2%** |
| Worst recall across all 6 padding styles | 6.3% | **95.0%** | 94.3% | 91.4% |
| Pure repeated characters (no attack) false-alarm rate | 20.6% | 1.3% | **0.8%** | 15.8% |
| Long-field benign request FPR | **0.013%** | 0.128% | 0.043% | 0.082% |
| Held-out sources, long-field attack miss rate | 45.3% | **32.8%** | 39.6% | 36.0% |

"The 4 trained padding styles" refers to real long text, random words, form fields, and repeated characters used by padded copies; `u1` saw only real long text during training.

- **Promotion came from padding resilience, not higher baseline recall.** Capped score rose by only +0.03 (CI [−0.52, 0.54]). The promotion exception allows switching when padding recall rises by >10 pp at both FPR budgets, provided mean capped score does not drop and the CI lower bound stays above −1.
- **Two weaknesses remain.** Pure repeated characters still false-alarm 15.8% of the time, and long-field benign FPR rose from 0.013% to 0.082%, close to the 0.1% cap.
- **The gap to Transformer narrowed dramatically.** On identical data, `k2`'s capped score leads by +0.42 with CI [−0.03, 0.96]—not statistically distinguishable on the selection half.
- **The same data did not help Student** (`u1_k2data`, 1 seed): capped score 91.31 vs. `t2`'s 92.00; 73.5% vs. 86.3% on the 4 trained padding styles; and 42.6% FPR on repeated characters. Student therefore stayed on `t2_pad3`.
- **Padding evasion is solvable**, and CNN solves it more completely than Student: up to 95% worst-case recall vs. Student's 76.5%.
- **`s1` and `s4` failed the promotion gates.** `s1_pad1`'s long-field FPR hit 0.128% (above the 0.1% cap) and capped score dipped −0.06; `s4_pad3hardplain`'s capped score dipped −0.27. The rule forbids any drop in mean capped score.
- `s5_pad3plain` and `s6_pad1plain` ran 1 seed each, scoring 94.16 and 94.02 capped within FPR limits. **Single-seed noise alone is that big and cannot justify conclusions**; to avoid endless tuning on one path, we did not expand them to 3 seeds.

**After all four paths finished, `u1_k2data` was evaluated once on the confirmation half**, scoring 86.79 capped—5.1 points below `k2` (95% CI [0.4, 11.1], excluding 0) and statistically tied with Student (−0.5, [−4.1, 3.1]). The shortfall concentrated at the 0.1% FPR tier; at 0.5% FPR, 13-class macro recall was 98.0% vs. `k2`'s 98.5%. We selected `k2`; see [Doc 01, Section 1](01-training-playbook.md#1-final-conclusions).

The recipe adds `copies=hosted augment=0.1 even_copies=true hard_share=0.4` on top of `j2`.

---

## Appendix A: All trials

56 trials total. Long-field miss rate is at the 0.5% FPR budget; "vs. `j2`" shows capped score delta and 95% CI on matching seeds. For 1-seed trials, the CI reflects only site-bootstrap sampling variance, not seed-to-seed variance.

| Trial | What changed | Seeds | Overall | Capped | Long miss, sel / held-out | Long FPR | vs. `j2` | Decision |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Baselines and champions** | | | | | | | | |
| `n0_start` | Baseline: prior CNN, 1 sampled field per benign request | 3 | 63.61 | 78.64 | 47.7 / 78.1% | 0.008% | −15.1 [−19.2, −11.3] | Replaced by `n1` |
| `n1_feed` | `n0` + Student `a3` benign feeding, batch size 1,024 | 3 | 90.13 | 92.95 | 5.7 / 49.6% | 0.004% | −0.8 [−2.2, −0.3] | Replaced by `j2` |
| `j2_shape_slide` | `g2` + shape folding + shifted patch grid + no pos. embed | 3 | 91.79 | 93.78 | 4.0 / 45.3% | 0.013% | | **Champion** |
| **Direct byte input, no n-gram table** | | | | | | | | |
| `c1_native` | Byte-level conv, 3 scales, up to 4,096 bytes | 1 | 75.26 | 86.74 | 8.6 / 70.8% | 0.039% | −7.6 [−18.6, −4.2] | Rejected, CPU over cap |
| `c2_native_fold` | `c1` + shape folding | 1 | 85.00 | 88.33 | 12.1 / 74.9% | 0.017% | −6.0 [−9.6, −4.3] | Rejected |
| `c3_native_dense` | `c2` + supervise every position inside attack as attack | 1 | 82.77 | 86.66 | 13.8 / 81.2% | 0.117% | −7.7 [−12.1, −4.7] | Rejected |
| `c4_pretrained` | `c2`, pretrained on benign traffic | 1 | 89.45 | 91.28 | 5.2 / 67.2% | 0.022% | −3.1 [−4.6, −1.1] | Rejected, CPU over cap |
| `c5_byte_long` | Smaller `c2`, trained 8 epochs | 1 | 87.19 | 90.01 | 5.2 / 65.7% | 0.045% | −4.4 [−6.8, −2.8] | Rejected |
| `h2_bytes` | `h1` + 4-byte-patch raw byte input | 1 | 89.54 | 92.44 | 10.3 / 52.4% | 0.006% | −1.9 [−3.5, −0.6] | Rejected |
| `k2_bytes` | `j2` + 4-byte-patch raw byte input | 1 | 91.34 | 92.74 | 5.2 / 46.1% | 0.034% | −1.6 [−2.8, −0.3] | Rejected |
| **Per-position local scoring** | | | | | | | | |
| `g1_local` | `n1`, max per-patch local head only, no global pooling | 3 | 87.85 | 90.63 | 2.3 / 45.5% | 0.030% | −3.2 [−4.4, −2.5] | Rejected |
| `g3_local_whole` | `g1` + 4,096-byte window | 1 | 88.89 | 91.47 | 1.7 / 46.1% | 0.006% | −2.9 [−4.2, −1.7] | Rejected |
| `g2_local_bag` | `n1` + per-patch local head, keep global pooling | 3 | 90.09 | 92.53 | 5.2 / 48.2% | 0.011% | −1.2 [−2.1, −0.6] | Merged into `j2` |
| `h6_whole` | `g2` + 4,096-byte window | 1 | 89.68 | 92.80 | 5.2 / 43.2% | 0.000% | −1.6 [−2.9, −0.7] | Rejected |
| **Patch grid, position, shape folding** | | | | | | | | |
| `i4_noplace` | `g2` + remove positional embeddings | 3 | 90.41 | 92.66 | 5.7 / 48.1% | 0.004% | −1.1 [−1.9, −0.6] | Merged into `j2` |
| `i5_slideplace` | `g2` + shifted patch grid | 3 | 90.86 | 92.94 | 3.4 / 49.8% | 0.013% | −0.8 [−1.7, −0.3] | Merged into `j2` |
| `h1_slide` | `g2` + shifted patch grid + remove pos. embed | 3 | 90.72 | 92.95 | 6.3 / 52.2% | 0.009% | −0.8 [−1.5, −0.3] | Merged into `j2` |
| `h5_shape` | `g2` + shape folding | 3 | 90.55 | 93.06 | 4.0 / 47.2% | 0.011% | −0.7 [−1.5, −0.2] | Merged into `j2` |
| `q2_shape_slideplace` | `j2` with positional embeddings restored | 3 | 91.64 | 93.69 | 4.6 / 44.0% | 0.009% | −0.1 [−0.5, 0.3] | Tied with `j2`, kept `j2` |
| `q3_shape_noplace` | `j2` without shifted patch grid | 3 | 90.75 | 92.98 | 3.4 / 48.2% | 0.015% | −0.8 [−1.6, −0.4] | Worse, rejected |
| `q1_nolocal` | `j2` without per-patch local head | 3 | 92.18 | 93.75 | 2.3 / 44.6% | 0.021% | −0.0 [−0.6, 0.3] | Tied with `j2`, kept `j2` |
| **Training data** | | | | | | | | |
| `h4_source` | `g2` + upsample small sources | 1 | 90.00 | 92.64 | 5.2 / 50.6% | 0.006% | −1.7 [−2.9, −0.7] | Rejected |
| `i3_holes` | `g2` + random contiguous span masking (15%) | 1 | 91.14 | 92.97 | 5.2 / 45.4% | 0.006% | −1.4 [−2.2, −0.6] | Rejected |
| `h3_splice` | `g2` + splice attacks into long benigns (30%) | 1 | 90.38 | 91.98 | 0.0 / 35.4% | 0.151% | −2.4 [−3.4, −1.3] | Long-field FPR over cap |
| `i1_splice_even` | `g2` + splicing (40%), benigns spliced identically | 1 | 91.67 | 92.71 | 0.0 / 33.6% | 0.095% | −1.7 [−2.9, −0.6] | Long-field FPR over cap |
| `i2_slide_splice` | `h1` + splicing (40%) | 1 | 91.71 | 92.90 | 1.7 / 33.6% | 0.089% | −1.5 [−2.2, −0.5] | Long-field FPR over cap |
| `j1_all` | `j2` + splicing (40%) + upsample long values | 1 | 92.41 | 93.81 | 1.7 / 32.1% | 0.101% | −0.6 [−1.6, 0.0] | Long-field FPR over cap |
| `j3_all_holes` | `j1`, splice down to 20% + span masking | 1 | 93.00 | 93.72 | 0.0 / 29.5% | 0.123% | −0.6 [−1.3, 0.2] | Long-field FPR over cap |
| **Decoded views and capacity** | | | | | | | | |
| `j4_views` | `j2` + decoded views (max 2,048) + 2,048-byte window | 3 | 92.54 | 94.36 | 3.4 / 47.4% | 0.019% | +0.6 [−0.0, 1.0] | Uncertain gain, CPU slightly over |
| `l3_limit1024` | `j4`, decoded views capped at 1,024 | 1 | 91.42 | 94.31 | 3.4 / 43.2% | 0.011% | −0.1 [−0.9, 0.9] | CPU within cap, base for `p1` |
| `l1_w80` | `j4`, width 96 → 80 | 1 | 93.73 | 94.37 | 1.7 / 39.1% | 0.095% | −0.0 [−0.6, 0.7] | Long-field FPR over cap |
| `l2_w80_diff` | `l1`, skip unchanged regions after shape folding | 1 | 92.61 | 93.74 | 0.0 / 39.1% | 0.028% | −0.6 [−1.4, 0.2] | Rejected |
| `m3_w64l4` | `j4`, width 64, 4 layers | 1 | 91.53 | 94.21 | 3.4 / 39.1% | 0.000% | −0.2 [−0.8, 0.7] | Rejected |
| `m4_case` | `l1` + preserve case | 1 | 93.08 | 94.08 | 1.7 / 38.7% | 0.050% | −0.3 [−0.9, 0.4] | Rejected |
| `l4_w80_splice` | `l1` + splicing (15%) | 1 | 92.64 | 93.54 | 0.0 / 31.4% | 0.101% | −0.8 [−1.5, 0.3] | Long-field FPR over cap |
| `l5_w80_holes` | `l1` + span masking | 1 | 92.86 | 93.77 | 3.4 / 39.9% | 0.006% | −0.6 [−1.4, 0.4] | Rejected |
| `l6_w80_class` | `l1` + upsample rare classes | 1 | 91.24 | 93.27 | 3.4 / 48.0% | 0.045% | −1.1 [−2.0, 0.1] | Rejected |
| `m2_spot` | `l1` + supervise positions far from attack as benign | 1 | 92.40 | 93.75 | 0.0 / 37.6% | 0.056% | −0.6 [−1.1, 0.4] | Rejected |
| `m1_spot_splice` | `m2` + splicing (40%) | 1 | 92.27 | 93.47 | 1.7 / 32.1% | 0.084% | −0.9 [−1.8, −0.2] | Long-field FPR over cap |
| **Training methods** | | | | | | | | |
| `i6_epochs` | `g2`, train 5 epochs | 1 | 90.33 | 92.64 | 5.2 / 47.2% | 0.006% | −1.7 [−3.6, −0.8] | Rejected |
| `i7_drop` | `g2`, n-gram dropout 25% → 40% | 1 | 88.17 | 91.27 | 6.9 / 58.3% | 0.000% | −3.1 [−4.0, −1.9] | Rejected |
| `k1_pretrained` | `j2`, pretrain on benign traffic | 1 | 90.33 | 93.33 | 1.7 / 48.7% | 0.006% | −1.0 [−2.3, 0.2] | Rejected |
| `n1_ema` | `j4` + EMA weight averaging | 1 | 91.56 | 94.17 | 3.4 / 43.2% | 0.006% | −0.2 [−0.6, 0.6] | Rejected |
| `n2_lr` | `j4`, 2× learning rate | 1 | 93.28 | 94.58 | 1.7 / 42.8% | 0.034% | +0.2 [−0.6, 1.3] | Rejected |
| `n3_epochs` | `j4`, train 5 epochs | 1 | 92.46 | 94.38 | 3.4 / 39.1% | 0.006% | +0.0 [−0.9, 0.9] | Rejected |
| `n4_aux` | `j4`, class-loss weight 0.3 → 1 | 1 | 92.53 | 94.44 | 0.0 / 45.4% | 0.022% | +0.1 [−1.1, 1.0] | Rejected |
| **Syntax labels** | | | | | | | | |
| `o1_syntax` | `j4` + syntax labels, weight 0.3 | 1 | 93.26 | 94.48 | 1.7 / 44.3% | 0.017% | +0.1 [−0.5, 0.8] | CPU slightly over |
| `o2_syntax1` | `j4` + syntax labels, weight 1 | 1 | 93.91 | 94.79 | 1.7 / 42.8% | 0.039% | +0.4 [−0.1, 1.1] | CPU slightly over, moved to `p1` |
| `p1_syntax` | `l3` + syntax labels, weight 1 | 3 | 93.23 | 94.61 | 2.9 / 41.1% | 0.019% | +0.8 [0.2, 1.4] | 0.1% long-field miss +2.9 pp, blocked |
| `p2_syntax_lr` | `p1`, 2× learning rate | 1 | 93.34 | 94.60 | 1.7 / 42.1% | 0.067% | +0.2 [−0.9, 1.0] | Long-field FPR over cap |
| `p3_syntax2` | `p1`, syntax-label weight 2 | 3 | 93.18 | 94.70 | 4.0 / 43.4% | 0.015% | +0.9 [0.1, 1.6] | 0.1% long-field miss +4.6 pp, blocked |
| `p4_j2_syntax` | `j2` + syntax labels, no decoded views | 1 | 93.46 | 94.31 | 1.7 / 48.0% | 0.028% | −0.1 [−1.1, 0.5] | Rejected |
| `r1_holes` | `p1` + span masking | 1 | 93.97 | 94.66 | 5.2 / 43.2% | 0.011% | +0.3 [−0.3, 1.0] | Rejected |
| `r2_w80` | `p1`, width 96 → 80 | 1 | 93.34 | 94.96 | 5.2 / 46.5% | 0.006% | +0.6 [−0.2, 1.2] | Not expanded to 3 seeds |
| `r3_splice` | `p1` + splicing (15%) | 1 | 93.42 | 94.47 | 0.0 / 34.3% | 0.173% | +0.1 [−0.6, 0.9] | Long-field FPR over cap |
| `r4_epochs` | `p1`, train 5 epochs | 3 | 93.57 | 94.63 | 0.6 / 40.2% | 0.022% | +0.8 [−0.2, 1.6] | Uncertain gain, blocked |

Padding trials `s1`–`s7` and `u1` are covered in [Section 15](#15-follow-up-switching-to-transformers-data-new-champion-u1_k2data) and the [full data tables](data/cnn.md).

Separately, `w1_request` (`j2` + whole-request aggregation, seed 1) scored 94.97 overall and 96.22 capped raw, dropping to 93.11 and 94.26 after transplanting attacks into benign requests, with 0.56% long-field FPR. Because the entire gain came from recognizing request sources, it was rejected; see [Section 8](#8-closest-challenger-decoded-views-and-syntax-labels).

---

## Appendix B: Per-class attack recall

0.5% FPR budget, 3-seed mean, in %. On held-out sources, many samples inherit class labels at the source level, so request counts are not directly comparable to the selection half.

| Class | Selection count | Student → `j2` | Held-out count | Student → `j2` | Confirmation count | Student → `j2` |
|---|---:|---:|---:|---:|---:|---:|
| SQL | 4,747 | 99.0 → 99.8 | 2,378 | 93.4 → 93.8 | 5,394 | 99.5 → 99.7 |
| XSS | 2,163 | 99.6 → 99.7 | 1,893 | 92.4 → 93.4 | 2,265 | 99.8 → 99.9 |
| Path | 1,543 | 99.0 → 99.4 | 2,218 | 88.8 → 89.7 | 1,974 | 99.0 → 99.5 |
| Expression / Log4j | 248 | 94.0 → 96.1 | 2,211 | 89.2 → 90.3 | 292 | 92.6 → 96.1 |
| Shell | 821 | 93.2 → 96.6 | 2,585 | 84.6 → 86.5 | 882 | 92.0 → 96.7 |
| Template | 261 | 93.4 → 96.4 | 2,532 | 87.4 → 89.1 | 264 | 91.0 → 95.8 |
| Code | 158 | 94.3 → 96.6 | 1,572 | 86.4 → 87.6 | 186 | 91.4 → 95.7 |
| SSRF | 171 | 90.8 → 98.6 | 1,100 | 87.8 → 89.2 | 141 | 96.7 → 99.3 |
| XML | 137 | 99.8 → 99.8 | 790 | 92.1 → 92.3 | 123 | 99.2 → 98.9 |
| NoSQL | 70 | 98.6 → 98.6 | 1,000 | 79.5 → 79.0 | 114 | 95.9 → 98.8 |
| LDAP | 61 | 97.8 → 96.7 | 950 | 87.9 → 87.7 | 56 | 95.8 → 98.2 |
| XPath | 34 | 99.0 → 99.0 | 713 | 89.0 → 88.2 | 52 | 98.1 → 98.1 |
| Deserialization | 58 | 86.2 → 90.2 | 1,860 | 69.1 → 77.5 | 53 | 97.5 → 98.1 |

---

## Appendix C: Recall across the 18 held-out sources

0.5% FPR budget, 3-seed mean, in %, scored under the standard rule. **Individual source scores can swing dramatically on one or two repeated fields**—for instance, the `crs_regression` gap comes from `localhost`, and CNN actually edges ahead under the stricter credit rule; see [Section 9.4](#94-did-detections-actually-come-from-the-attack).

| Source | Requests | Student | `j2` | Delta |
|---|---:|---:|---:|---:|
| `wafi_evasion_synth` | 113 | 66.1 | 69.0 | +2.9 |
| `phpggc_objects` | 849 | 59.5 | 74.2 | +14.7 |
| `crs_regression` | 508 | 93.2 | 84.9 | −8.3 |
| `github_security_tests` | 3,207 | 83.9 | 85.3 | +1.4 |
| `wordpress_scans` | 216 | 84.3 | 86.7 | +2.4 |
| `modsec30d` | 1,044 | 87.5 | 88.4 | +0.9 |
| `wstg_examples` | 199 | 93.3 | 89.8 | −3.5 |
| `nemesida` | 486 | 90.0 | 90.3 | +0.3 |
| `hf_aiwaf` | 1,044 | 87.1 | 90.7 | +3.6 |
| `metasploit_requests` | 1,063 | 88.9 | 91.1 | +2.2 |
| `payloads_curated` | 917 | 90.8 | 92.1 | +1.3 |
| `sandbox_escape_snippets` | 118 | 80.5 | 92.4 | +11.9 |
| `wafi_rare_families` | 1,698 | 92.3 | 92.8 | +0.5 |
| `waftester` | 1,071 | 94.4 | 94.3 | −0.1 |
| `nuclei_vulns` | 224 | 94.6 | 95.7 | +1.1 |
| `nuclei_cves` | 928 | 93.9 | 96.3 | +2.4 |
| `community_payloads` | 612 | 96.5 | 97.3 | +0.8 |
| `vps_honeypot` | 352 | 98.0 | 98.4 | +0.4 |

---

## Appendix D: Scripts and result files

CNN training and evaluation scripts live under `experiments/cnn/` (shared data-prep scripts under `experiments/data/`):

| File | Purpose |
|---|---|
| `experiments/cnn/cnn_model.py` | N-gram CNN model and training recipe |
| `experiments/cnn/cnn_raw_bytes_model.py` | Direct raw-byte variant |
| `experiments/cnn/pretrain_cnn_benign.py` | Benign-traffic pretraining |
| `experiments/cnn/train_cnn_request_stage.py` | Whole-request aggregation |
| `experiments/cnn/train_cnn.py`, `champion.json` | Train, compare, promote champion; current champion's full recipe |
| `experiments/cnn/eval_cnn_close.py` | Confirmation half and external benchmark suites |
| `experiments/cnn/eval_cnn_strict_credit.py` | Stricter detection credit rule (Section 9.4) |
| `experiments/cnn/eval_cnn_waf_replay.py`, `eval_cnn_extra.py` | Replay eval sets through gateway; WAF-paired metrics and held-out long attacks |
| `experiments/cnn/bench_cnn_cpu.py` | Single-threaded CPU latency benchmark |
| `experiments/cnn/report_cnn.py`, `plot_cnn_figures.py` | Aggregate formal results and generate figures |
| `experiments/data/build_padded_spliced.py` | Splice attacks into long benign content / generate padded copies |
| `experiments/data/build_strict_no_overlap.py` | Stricter no-overlap benign data rule |
| `experiments/data/syntax_labels/` | Offline syntax labeling via the semantic engine (Rust) |

Formal results:

- `reports/waf_attack_cnn_path_v1.json`: all trials, confirmation half, stricter data rule, stricter credit rule, external suites, WAF pairing, and CPU.
- `reports/waf_attack_cnn_figures_v1.json`: plotting data, including per-seed scores.

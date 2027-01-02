# 06. Transformer Path Retrospective: Best Standalone Recall, Driven Mostly by Data

**English** · [中文](zh/06-transformer-path.md)

> [Docs Home](README.md) · [Training Playbook](01-training-playbook.md) · [Model Training Journey](02-how-we-got-here.md) · [Data Journey](03-data-journey.md) · [Terms & Scoring](00-terms-and-scoring.md)
>
> For this path: [**Round-by-Round Log**](rounds/transformer.md) (what we thought each round and why we made each change) · [**Full Data Tables**](data/transformer.md) (per-seed numbers, both FPR budgets, 13-class recall, padding, CPU, training loss)

**The best Transformer recipe is `k2_splicehard`, with a capped score of 94.23, and it is the final winner across all four paths.** On the confirmation half (never used for selection), it beats CNN by 5.1 points [0.4, 11.1] and Student by 4.5 points [2.1, 7.2]; see [Doc 01, Section 1](01-training-playbook.md#1-final-conclusions). We got there in four steps:

1. **Adopt the benign feeding recipe, plus shape folding and a shifted patch grid** (`t3`): 68.36 → 92.19, the largest jump.
2. **Train for 6 epochs instead of 3** (`d1`): 93.36.
3. **Use convolution first for local context, then attention for long-range context** (`g1`): 94.07.
4. **Add padded samples and raise hard benign mining to 40%** (`k2`): 94.23. Worst-case recall when hiding attacks inside long content jumped from 9.6% to 95.0%.

The trade-offs are CPU latency (~3.3–3.4× Student) and higher long-field FPR. We stopped after 55 trials (3 were too slow or stopped early without scores); the final 4 added attention layers and heads without dethroning `k2` — see [Section 8.1](#81-more-attention-layers-and-heads-the-largest-variant-wins-slightly-too-slowly).

**What is established:**

- **Better than Student.** Holds on both the selection half and the one-shot confirmation half, with 95% confidence intervals excluding 0.
- **Large gain in padding resilience.** When short attacks are hidden in long content, worst-case recall across six padding types stays at 95%; the CNN champion was at 6.3% and the Student champion at 76.5%.
- **More hard benign mining helps.** Removing it reliably drops the score.

**What remains uncertain:**

- **Whether it beats CNN at the 0.5% FPR budget.** Its lead is concentrated at the stricter 0.1% budget; at 0.5% they are virtually tied. On the combined capped score across both budgets, the CI against `j2` includes 0; against the later `u1`, it still includes 0 on the selection half, though not on the confirmation half.
- **Whether attention itself mattered.** The long-field and padding gains came from training data; CNN achieves the same with similar data — see [Section 6](#6-padding-short-attacks-hidden-in-long-content-bypassed-almost-everything).

| 3-seed average, 0.5% FPR budget | Transformer baseline | Student `t2` | CNN `j2` | **Transformer `k2`** |
|---|---:|---:|---:|---:|
| Selection half, 13-class macro recall | 61.8% | 97.0% | 97.5% | **97.7%** |
| Held-out sources, 13-class macro recall | 55.6% | 88.0% | 88.0% | **91.5%** |
| Confirmation half, 13-class macro recall | Not tested | 96.3% | 98.1% | **98.5%** |
| Confirmation half, long-field miss rate | Not tested | 20.2% | 5.8% | **3.4%** |
| Held-out sources, long-field miss rate | 83.1% | 49.9% | 45.3% | **30.8%** |
| Short attacks hidden in long content, worst of 6 types | Not tested | 76.5% | 6.3% | **95.0%** |
| Selection half, long-field benign FPR | 0.002% | 0.041% | **0.013%** | 0.082% |
| Single-thread CPU, P50 / P95 | 2.47 / 10.13 ms | **0.85 / 3.48 ms** | 2.76 / 12.14 ms | 2.83 / 11.86 ms |

Student's CPU numbers come from `a3_freq`; `t2_pad3` has the exact same architecture and only changed the training data.

**How to read this doc: the CNN champion referenced in the main text is `j2` from that point in time.** Later, we fed `k2`'s training data unchanged to the other two paths: CNN's padding resilience surged and its champion became `u1_k2data`, while Student did not improve — see [Doc 05, Section 15](05-cnn-path.md#15-follow-up-switching-to-transformers-data-new-champion-u1_k2data).

See [wafi-models#1](https://github.com/huangyingting/wafi-models/issues/1) for the overview and [wafi-models#4](https://github.com/huangyingting/wafi-models/issues/4) for the original experiment log.

---

## 1. Data: same dataset, different feeding

Attack values, benign values, the selection half, the confirmation half, and the 18 held-out sources are identical to the previous two paths (snapshot `20261231_v3.4`); see [Doc 04, Section 2](04-student-path.md#2-how-the-data-was-prepared-and-why) for data preparation. What changed was the feeding recipe:

| Technique | Why we tried it | Outcome |
|---|---|---|
| Sample benign values by request count | Largest gain on both prior paths | **Adopted**; still the largest single jump |
| Shape folding for long numbers/random strings + random patch shift | Worked on CNN | **Adopted** |
| Splice attacks into long real benign text, same for benign values | Short attacks hidden in long content were missed | **Adopted**; the key to padding resilience |
| Raise hard benign mining from 20% to 40% | Curb false positives introduced by splicing | **Adopted**; proven helpful by ablation |
| Pretrain on benign traffic first | Transformers lack a built-in locality bias and need more data | Adopted, but gain unproven |
| Four synthetic padding types: real text, random words, form pairs, repeated chars | Broader padding diversity | Slightly better padding recall, but long-field FPR exceeded limit or overall score did not improve |
| Add decoded views | Closest runner-up on CNN | Higher average, unproven |
| Syntax labels | Same as above | Did not help |
| Read raw bytes without an n-gram table | Let the model learn local byte combinations itself | Much worse; byte-by-byte variants were also very slow to train |

**How pretraining worked:** Using only benign values from the training set, randomly mask 20% of bytes (spans of 2–12 bytes) and train the model to predict the masked spans for 12,000 steps (~11 minutes).

---

## 2. Model

```mermaid
flowchart TD
    A["Single field, lowercased<br/>split into 512-byte windows, overlap 256"] --> B["8-byte patches<br/>random start shift during training"]
    A --> A2["Shape-fold long numbers and random strings, score again"] --> B
    B --> C["Extract 2–5 byte n-grams per patch<br/>lookup in 65,536-row table, 32 floats/row"]
    C --> D["Layer 1: Convolution<br/>attends to neighboring patches"]
    D --> E["Layer 2: Attention, 4 heads<br/>any two patches can attend to each other"]
    C --> F["Head 1: Window-wide n-gram bag summary"]
    E --> G["Head 2: Window-wide mean and max pooling"]
    F --> H["Sum of both = window score<br/>max window = field score, max field = request score"]
    G --> H
```

Total parameters are ~2.27M, of which 2.10M sit in the n-gram hash table and only 170K in the neural layers. For comparison, CNN has 2.34M and Student ~4.22M.

Design choices tailored to the Transformer's traits:

| Transformer trait | Problem | Solution |
|---|---|---|
| No built-in notion that adjacent patches are more related | Learns slowly and needs more data | **Replace layer 1 with convolution**, use attention in layer 2 |
| Needs explicit positional encoding | Absolute positions make it memorize "attacks start at index 0" | **Provide relative patch distance only** |
| Slower convergence | 3 epochs underfit | **Train for 6 epochs** |
| Pairwise all-to-all patch computation | Cost grows quickly with window length | 512-byte windows, single attention layer |

---

## 3. How we evaluated

We followed the same rules as the previous two paths; see [Doc 00](00-terms-and-scoring.md#3-how-scores-are-computed) and [Doc 05, Section 3](05-cnn-path.md#3-how-we-evaluated). In brief:

- **Overall score**: average of 4 numbers — 13-class macro recall on the selection half and on held-out sources, each at 0.1% and 0.5% FPR budgets.
- **Capped score (cap 10)**: any single value counts toward at most 10 false positives. Used to decide champion promotions.
- **Promotion bar**: all 3 seeds run, capped score up by at least +0.3, 95% CI excluding 0, and long-field miss rate, long-field FPR, and CPU within limits.

**Rules changed mid-path at these timestamps:**

| Change | When it was made |
|---|---|
| Added the padding test. If recall rises by ≥10 points at both FPR budgets, the capped score only needs to not drop on average, with CI lower bound > −1 | After seeing seed 1 of `i3`, `k1`, `k2`, before running the remaining seeds |
| Raised long-field FPR limit from 0.03% to 0.1% | Same as above |
| Shifted primary target to standalone recall; WAF-combined evaluation deferred | Mid-Round 9. Selection criteria were already based on standalone recall, so promotion math did not change |

**`k2` became champion under the first two new rules.** Under the old rules, `g1_mix` would have stayed champion. Read the results separately: padding resilience is a clear, real win; on overall score, we can only say it did not regress.

---

## 4. Step 1: align benign feeding and positions

![Step-by-step progression of the Transformer path](assets/transformer-path/01-ladder.svg)

Baseline `t0` was the best prior Transformer, with an overall score of 55.80.

| 3-seed average | Change | Overall score | Capped score |
|---|---|---:|---:|
| `t0` | Baseline | 55.80 | 68.36 |
| `t1` | Switch to Student's benign feeding recipe | 87.98 | 91.14 |
| `t2` | Replace absolute positions with relative positions | 87.64 | 91.19 |
| `t3` | Add shape folding and shifted patch grid | **90.24** | **92.19** |

**Without touching the network, changing benign feeding alone raised the capped score by ~23 points.** All three paths showed the same pattern. Relative positions alone gave no gain.

---

## 5. Step 2: train longer, convolution before attention

Only champion promotions are listed below. For why each intermediate round was tried, see [Round-by-Round Log, Sections 2–6](rounds/transformer.md#2-rounds-23-what-data-fits-the-transformer).

| Promotion | Capped score gain (95% CI) |
|---|---|
| `t3` → `d1`: train 6 epochs instead of 3 | **+1.17** [0.66, 1.80] |
| `d1` → `g1`: replace layer-1 attention with convolution | **+0.71** [0.15, 1.48] |
| `g1` → `k2`: pretraining + splicing + hard benign mining | +0.16 [−0.50, 0.92], promoted for padding resilience |

- **Transformers genuinely need longer training.** Neither Student nor CNN showed reliable gains from extra epochs. Extending further to 10 epochs gave no additional benefit (`e2`, `k4`, 1 seed each).
- **Letting convolution inspect adjacent patches before attention beats pure attention**, while keeping CPU within budget.
- At this stage, `g1`'s capped score was 94.07 vs. CNN `j2`'s 93.78 — **still within noise**.

---

## 6. Padding: short attacks hidden in long content bypassed almost everything

### 6.1 How we discovered it

Long-field miss rate stayed stubbornly high, and we initially blamed field length. Inspecting misses one by one revealed that 63 of the 271 long attacks came from a single project's JavaScript sandbox-escape snippets and were almost all missed; beyond 512 bytes, longer fields did not miss more often. **The original metric conflated two issues: unseen attack syntax, and attacks drowned out by long benign content.**

So we tested the second issue directly: take 2,000 unseen short attacks and embed them verbatim inside 1 KB and 8 KB of ordinary content, then measure recall. Standalone, every model caught ~97% of them.

![Detection recall when short attacks are hidden inside different padding types](assets/transformer-path/02-padding.svg)

Both the original Transformer `g1` and CNN `j2` caught under 10% when surrounded by random words. **An attacker did not need to alter the payload at all — wrapping it in filler bypassed the model.**

### 6.2 How we fixed it

Each epoch, ~3% of both attack and benign samples were converted to spliced variants: insert the original value verbatim into 200–3,000 bytes of real benign text at a random word boundary (without splitting words). Benign values got the exact same treatment so "splice seams" would not become an attack shortcut.

During training, `k2` **only ever saw real text padding**, yet it achieved 95%–97% recall across all five unseen padding types. That indicates it learned that an attack can appear anywhere inside surrounding content.

### 6.3 Which of the three changes actually mattered

We ablated each change from the champion one at a time, running all 3 seeds each:

| | Capped score | `k2` minus ablation (95% CI) | Worst of 6 padding types | Held-out long-field miss | Long-field FPR |
|---|---:|---|---:|---:|---:|
| **`k2`** | 94.23 | | **95.0%** | **30.8%** | 0.082% |
| `x1`: remove pretraining | 93.81 | +0.42 [−0.02, 0.89] | 93.9% | 32.7% | **0.134%**, over limit |
| `x2`: remove splicing | 94.50 | −0.27 [−0.72, 0.20] | **45.6%** | **44.3%** | 0.024% |
| `x3`: hard benigns back to 20% | 93.80 | **+0.44** [0.12, 0.80] | 94.6% | 34.4% | 0.093% |

- **Splicing drives padding resilience and long-field recall**, with no measurable effect on overall score, at the cost of higher long-field FPR.
- **Raising hard benign mining to 40% works** — the only one of the three proven to raise the capped score.
- **Pretraining likely helps slightly**, falling just shy of statistical significance (and keeping long-field FPR under budget).

### 6.4 This came from the data, not from attention

| 0.5% FPR budget | CNN `j2` | CNN `s1_pad1` | Transformer `g1` | Transformer `k2` |
|---|---:|---:|---:|---:|
| Trained with padding | No | Yes | No | Yes |
| Worst recall across 6 padding types | 6.3% | **95.0%** | 9.6% | **95.0%** |
| Held-out sources, long-field miss rate | 45.3% | **32.8%** | 45.8% | **30.8%** |

Without padding training, both architectures failed equally; with it, both succeeded equally. `s1_pad1` missed CNN champion promotion only because its long-field FPR was 0.128% (over the 0.1% cap) and its capped score dipped by 0.06. Student also improved with padded data, but topped out at 76.5%, likely because it lacks token/n-gram order sensitivity.

---

## 7. Long fields

![Miss rate by attack length on held-out sources](assets/transformer-path/03-length.svg)

| Held-out miss rate, 0.5% FPR budget | ≤32 bytes | 33–64 | 65–128 | 129–256 | 257–512 | >512 |
|---|---:|---:|---:|---:|---:|---:|
| Student `t2` | 14.1% | 7.9% | 7.8% | 16.1% | 28.9% | 49.9% |
| CNN `j2` | 12.0% | 6.9% | 6.9% | 14.6% | 24.5% | 45.3% |
| Transformer `g1` (no padding training) | 11.6% | 6.4% | 6.1% | 13.9% | 24.4% | 45.8% |
| **Transformer `k2`** | **9.1%** | **5.2%** | **5.3%** | **10.0%** | **18.4%** | **30.8%** |

- **Best at every length bucket**, with the gap widening as payloads grow longer.
- **Long-range attention did not produce a long-field edge by itself**: `g1` matched CNN closely. Doc 05 had hoped attention would win above 128 bytes; that expectation did not pan out — padding training closed the gap instead.
- The bulk of remaining misses are unseen attack families. Out of 271 long attacks, `k2` misses 83 on average, 49 of which are the sandbox-escape snippets noted above.

**Long-field FPR is `k2`'s main trade-off.** It sits at 0.082% on the selection half (near the 0.1% cap) and 0.107% on the confirmation half (slightly above it). In addition, long runs of a single repeated character trigger a 14% FPR, versus 0.1% on Student `t2`.

---

## 8. What did not help, or stayed inconclusive

For round-by-round comparisons see the [Round-by-Round Log](rounds/transformer.md); for every metric see the [Full Data Tables](data/transformer.md).

![All trials on the Transformer path](assets/transformer-path/05-all-trials.svg)

**Reading raw bytes directly (`t4`, `t5`, `t6`).** Per-byte position variants trained too slowly and were stopped after one run. The 8-byte-patch byte variant scored only 63.9 overall. Same lesson as CNN: **at this dataset size, a prebuilt n-gram hash table is far more effective.** Adding byte inputs alongside n-grams (`t7`, `e1`, `e4`) also failed to yield reliable gains.

**Longer windows (`d4`), doubled benigns (`d2`), repeated attack samples (`f2`), syntax labels (`d6`), and learning-rate/dropout tweaks (`g5`, `g6`, `i1`, `i4`).** None produced reliable gains.

**Decoded views (`g2`, `i2`).** Among trials that kept the same layer and head counts, these achieved the highest 3-seed capped scores: 94.63 and 94.61 — ~0.4 points above `k2`. However, their CIs included 0, and neither had padding training. Same verdict as CNN: **likely helpful, unproven.**

**Four synthetic padding types (`l1`–`l4`, `m1`–`m3`).** Their strength is slashing repeated-character FPR from 14% down to 0–5%. Used throughout training, however, they pushed long-field FPR to 0.18%–0.26%; turning padding off for the final two epochs brought FPR back down, but capped scores stayed below `k2`. Among them, `l4` completed all 3 seeds: capped score 0.33 below `k2`, long-field FPR 0.048%, repeated-char FPR 2.5%. **If production deployments prioritize lower FPR, `l4_pad3plain` is the best fallback.**

### 8.1 More attention layers and heads: the largest variant wins slightly, too slowly

We ran one extra round after the main path closed. Aside from layer and head counts, the recipe matched `k2` identically, with each variant freshly pretrained. All four variants and the promotion rules were pre-registered before seeing results, and we stopped right after they finished.

| 3-seed average | `k2` | `n1_l3` | `n2_l4` | `n3_h8` | `n4_l4h8` |
|---|---:|---:|---:|---:|---:|
| Conv layers + attention layers | 1 + 1 | 1 + **2** | 1 + **3** | 1 + 1 | 1 + **3** |
| Attention heads | 4 | 4 | 4 | **8** | **8** |
| Capped score | 94.23 | 94.10 | 94.47 | 93.98 | **94.86** |
| vs. `k2`, 95% CI | | −0.13 [−0.60, 0.22] | +0.24 [−0.28, 0.71] | −0.25 [−0.71, 0.11] | **+0.63 [0.15, 1.11]** |
| Held-out long-field miss, 0.5% | 30.8% | 31.6% | 28.5% | 31.6% | **28.4%** |
| Long-field FPR, 0.5% (cap 0.1%) | **0.082%** | **0.080%** | 0.166% | 0.104% | 0.168% |
| Padding recall, worst type, 0.5% | 95.0% | 95.2% | 95.4% | 94.5% | **95.7%** |
| CPU P50 / P95 (ms) | **2.83 / 11.86** | 3.54 / 15.53 | 4.22 / 19.15 | 2.95 / 12.61 | 4.60 / 21.49 |
| CPU relative to baseline (cap 1.5×) | **1.15 / 1.17** | 1.44 / 1.53 | 1.71 / 1.89 | 1.20 / 1.25 | 1.86 / 2.12 |

![Four deeper/wider attention trials: capped score gain over k2 vs. CPU multiple of baseline](assets/transformer-path/06-more-attention.svg)

**How to read the chart:** Further right is slower, higher up is better, and the pink zone exceeds the CPU limit. The only clearly higher-scoring variant, `n4_l4h8` (3 attention layers, 8 heads), sits deep in the pink zone — and simply averaging two seeds of `k2` without changing the architecture reaches the same height.

**`k2` stays champion.** `n4_l4h8` is the only variant with a clear score increase, but it breaches both guardrails:

- **CPU rises 63% (P50) to 81% (P95) over `k2`.** We knew this beforehand and ran it purely to map the scaling trend.
- **Long-field FPR doubles**, rising from an average of 15 to 30 false positives out of 17,909 long benign requests. Counts are small and noisy across seeds (12, 30, 48).

**The gain itself barely holds up statistically.** Testing 4 variants at once raises the chance of a lucky winner; after multiple-comparison adjustment, the CI narrows to [0.01, 1.27]. Factoring in seed variance widens it to [−0.04, 1.34], which is no longer conclusive.

**The same extra CPU buys the same gain without changing the architecture.** Averaging two different seeds of `k2` raises the capped score by +0.80 [0.46, 1.05] at ~2.3× baseline CPU (slightly more than `n4`), and is statistically indistinguishable from `n4` at −0.17 [−0.52, 0.22] (`n4` minus 2-seed `k2`). Its long-field FPR is 0.114%, also slightly over cap. Thus `n4`'s gain looks more like "spend more compute, get a small bump" than deeper attention discovering qualitatively new structure.

**Adding only one dimension did not prove useful:**

- **More heads alone** did not help. At 2 layers, 8 heads scored 0.25 lower than 4 heads; at 4 layers, 0.39 higher — opposite signs, showing no consistent head-count benefit.
- **One extra attention layer alone** gave no gain while already hitting the P95 CPU cap.
- During pretraining, deeper stacks did predict masked bytes more accurately (16.5% → 17.0% → 17.4%), but that did not translate proportionally into attack detection.

**If future CPU budgets allow ~1.8× current latency**, `n4` could be reconsidered — provided its long-field FPR is brought under control and confirmed on a fresh holdout set.

---

## 9. Final evaluation

All checks below ran after the champion was locked in and played no part in selection.

### 9.1 Confirmation half

Evaluated once, 3-seed average:

| | Student `t2` | CNN `j2` | **`k2`** |
|---|---:|---:|---:|
| **0.1% FPR budget** | | | |
| 13-class macro recall | 90.3% | 89.5% | **95.9%** |
| Held-out sources, 13-class macro recall | 71.9% | 72.9% | **80.8%** |
| Unseen sources, overall recall | 71.4% | 77.2% | **89.1%** |
| Long-field miss rate (155 attacks) | 40.9% | 34.4% | **10.5%** |
| **0.5% FPR budget** | | | |
| 13-class macro recall | 96.3% | 98.1% | **98.5%** |
| Held-out sources, 13-class macro recall | 82.2% | 89.7% | **91.1%** |
| Unseen sources, overall recall | 87.6% | 95.1% | 95.1% |
| Long-field miss rate (155 attacks) | 20.2% | 5.8% | **3.4%** |

"Held-out sources" uses the same attack set as during selection, with thresholds recalibrated on the confirmation half, so it is not completely fresh evidence.

![How much k2 leads rivals across evaluation splits](assets/transformer-path/04-gain.svg)

| Capped score, `k2` minus rival (95% CI) | Combined | 0.1% budget | 0.5% budget |
|---|---|---|---|
| Selection half vs. Student `t2` | **+2.2** [1.5, 3.1] | **+2.7** [1.7, 4.1] | **+1.8** [0.9, 2.7] |
| Confirmation half vs. Student `t2` | **+4.5** [2.1, 7.2] | **+7.1** [3.0, 9.9] | **+2.0** [0.9, 5.0] |
| Selection half vs. CNN `j2` | +0.5 [−0.2, 1.1] | +0.8 [−0.3, 1.6] | +0.1 [−0.3, 0.7] |
| Confirmation half vs. CNN `j2` | +3.5 [−0.2, 16.8] | +6.9 [−0.2, 32.2] | +0.2 [−0.5, 4.0] |

- **The lead over Student holds on new sites — and widens.**
- **Against CNN, there is no difference at 0.5%.** At 0.1%, `k2` averages +6.9 points higher, but the CI is very wide: at that budget only ~65 false positives are allowed, so a handful of hits on one site swings the outcome — see [Doc 05, Section 9.1](05-cnn-path.md#91-confirmation-half).

### 9.2 Do thresholds transfer across sites

Applying thresholds calibrated on the selection half directly to the confirmation half yields actual FPRs of:

| | Student `t2` | CNN `j2` | **`k2`** |
|---|---:|---:|---:|
| 0.1% budget | 0.46% | 0.30% | **0.21%** |
| 0.5% budget | 0.63% | 0.61% | **0.45%** |

`k2` is the most stable, yet at the 0.1% budget its actual FPR is still double the target. **Thresholds must be recalibrated when deploying to new sites.**

### 9.3 Stricter data hygiene

Every benign value appearing anywhere in the evaluation sets was excluded from training, and pretraining was re-run from scratch under the same exclusion. This also verified that our scores did not depend on 17,719 benign values that overlapped between pretraining and the validation set.

| Overall score / Capped score | Student `a3` | CNN `j2` | **`k2`** |
|---|---:|---:|---:|
| Selection half | 73.77 / 89.40 | 84.53 / 92.58 | **89.69 / 93.26** |
| Confirmation half | 77.39 / 84.79 | 80.85 / 86.46 | **89.66 / 91.98** |

**The verdict holds:** clearly ahead of Student; against CNN, the combined score is still inconclusive, while the 0.1% budget lead holds on both splits (+1.7 [0.5, 3.3] and +10.9 [0.5, 29.6]). Student uses the prior champion `a3` here because `t2_pad3` was not retrained under this strict split.

### 9.4 Did the model actually recognize the attack

If an attack request only triggered on a value that also appears in benign requests (such as `Host: localhost`), we withheld detection credit. Under this stricter scoring, capped scores are `k2` 94.04, CNN 93.70, and Student 91.92 — **rankings and conclusions are unchanged.**

Individual sources can shift: on `crs_regression`, `k2` appeared to score 100%, which turned out to be `localhost` barely crossing the threshold; under strict credit it is 86%.

### 9.5 External suites

Evaluation only; never used for selection. Each cell shows `recall / FPR`:

| | WAF only | Student `t2` | CNN `j2` | **`k2`** |
|---|---:|---:|---:|---:|
| BlazeHTTP, 0.1% budget | 91.0% / 5.02% | 79.6% / **0.46%** | **81.2%** / 0.57% | 80.8% / 1.54% |
| BlazeHTTP, 0.5% budget | | 83.3% / **1.20%** | **83.4%** / 1.92% | 82.5% / 2.43% |
| HttpParams, 0.1% budget | 97.2% / 0% | 89.4% / 0.01% | 95.9% / 0% | **98.3%** / 0.01% |
| HttpParams, 0.5% budget | | 95.1% / **33.36%** | 98.3% / 0.01% | **98.8%** / 0.05% |
| CSIC, 0.1% budget | No result | 15.7% / 0% | 16.6% / 0% | **17.1%** / 0.01% |

- **`k2` wins on HttpParams**, exceeding the standalone WAF even on its own.
- **On BlazeHTTP, `k2` does not win and has the highest FPR.** Manual inspection showed mostly search URLs containing `passwd`, `union`, or `select`, plus 51 viewport parameters like `1920*1080*1`.
- Student `t2`'s 33.36% FPR came from a single seed; see [Doc 04, Section 15](04-student-path.md#15-follow-up-retraining-with-padding-data-new-champion-t2_pad3).

### 9.6 CPU

Single-threaded, measured with the same code on the same request batch:

| | P50 | P95 | Relative to baseline |
|---|---:|---:|---:|
| Baseline `t0` | 2.47 ms | 10.13 ms | 1 / 1 |
| Student (`a3`, same architecture as `t2`) | **0.85 ms** | **3.48 ms** | 0.34 / 0.34 |
| CNN `j2` | 2.76 ms | 12.14 ms | 1.12 / 1.20 |
| `k2` | 2.83 ms | 11.86 ms | 1.15 / 1.17 |

Well within the 1.5× limit, on par with CNN, and ~3.3–3.4× Student. For deeper/wider variants, see [Section 8.1](#81-more-attention-layers-and-heads-the-largest-variant-wins-slightly-too-slowly).

---

## 10. How much headroom is left

On held-out sources at the 0.5% budget, 13-class macro miss rates are 12.0% for Student, 12.0% for CNN, and 8.5% for `k2`. **Of the attacks `k2` misses, 83% are also missed by CNN, and 69% are missed by all three models.**

Three very different architectures failing on the exact same examples means the bottleneck is now the data: the training set simply lacks those payload styles. Further small-model swaps on the same dataset will yield diminishing returns.

---

## 11. Lessons learned

1. **Align benign feeding before comparing architectures.** Across all three paths, feeding contributed the lion's share; switching architectures was worth a fraction of a point to ~1 point.
2. **Make sure the metric measures what you actually fear.** "Long-field miss rate" ran across two entire paths before we realized it wasn't primarily measuring length. A dedicated padding test exposed the real vulnerability immediately.
3. **Adding the missing sample type beats changing the architecture.** Padding resilience was solved with 3% spliced training examples.
4. **Match every attack augmentation with the same benign augmentation, and increase hard benign mining.** Otherwise false positives climb right along with recall.
5. **Ablate the champion one piece at a time after selection.** Out of three changes in `k2`, only hard benign mining proved to lift the overall score; splicing strictly addressed padding and long attacks.
6. **Transformers need longer training and a bit of local inductive bias.** Doubling epochs and placing a convolution layer first were the only two architecture/schedule changes proven to help.

---

## 12. Final recipe and how to reproduce

| Setting | Baseline `t0` | `k2_splicehard` |
|---|---|---|
| Benign samples | 1 field per request | **All fields; 600,000/epoch, √(request count) sampling, 40% hard benigns** |
| Spliced samples | None | **~3%, applied equally to attacks and benigns, real long text only** |
| Batch size | 512 | **1,024** |
| Shape folding & shifted patch grid | No | **Yes** |
| Positional encoding | Absolute | **Relative** |
| Network | 2 attention layers, width 96, 4 heads | **1 conv layer + 1 attention layer**, width 96, 4 heads |
| Pretraining | None | **Benign traffic, 20% byte masking, 12,000 steps** |
| Epochs | 3 | **6** |
| Optimizer | AdamW, peak LR 0.0015, weight decay 0.01 | Same |
| Loss | Focal (gamma 1) + 0.3 × class auxiliary loss | Same |

The full recipe lives in `experiments/transformer/champion.json`. Each seed trains 4 models, taking ~15–25 minutes when several runs execute concurrently. Training is not bit-exact; rerunning the same seed can vary by ~1 point in capped score.

First generate the training and evaluation sets following [Doc 04, Section 13](04-student-path.md#13-final-recipe-and-how-to-reproduce), then run:

```bash
uv run --no-sync python experiments/transformer/train_transformer.py champion               # Champion, seeds 1 2 3; reads cache if already run
uv run --no-sync python experiments/transformer/train_transformer.py try NAME key=value     # Try a new recipe, seed 1; add --seeds 1 2 3 for all seeds
uv run --no-sync python experiments/transformer/train_transformer.py promote NAME           # Promotes only if all bars pass; measure CPU separately
uv run --no-sync python experiments/transformer/pretrain_transformer_benign.py NAME key=value init=  # Re-pretrain if changing layers/heads/width, then pass init=NAME to try
uv run --no-sync python experiments/eval/eval_padding_evasion.py transformer:k2_splicehard  # Padding resilience test
uv run --no-sync python experiments/transformer/eval_transformer_close.py credit k2_splicehard cnn:j2_shape_slide student:t2_pad3  # Strict credit check from Section 9.4
CUDA_VISIBLE_DEVICES="" uv run --no-sync python experiments/transformer/bench_transformer_cpu.py k2_splicehard
uv run --no-sync python experiments/transformer/report_transformer.py                       # Compile official report
```

To regenerate the figures in this doc from the repository root (for the Section 8.1 figure, see [Appendix D](#appendix-d-scripts-and-result-files)):

```bash
uv run --no-sync --with matplotlib python experiments/transformer/plot_transformer_figures.py
```

The scripts depend on local `/data/wafi-work`; raw traffic and model weights are not committed to the repository. `eval_transformer_close.py confirm` opens the confirmation half — **all three paths have already looked at this confirmation half, so it must not be used for future model selection.**

---

## 13. Unresolved issues and advice for distillation

**Unresolved issues**

- Long-field FPR is close to the cap, and repeated-character FPR is 14%.
- BlazeHTTP FPR is the highest of the three models.
- Unseen long attacks still miss 31%, with JavaScript sandbox-escape snippets missing nearly 80%.
- Thresholds calibrated for the 0.1% budget do not transfer cleanly to new sites.

**Advice for distillation**

- **Student is the best student to teach.** Its CPU is only ~30% of `k2`'s, and the score gap to `k2` is well established, so there is real headroom to transfer. CNN has similar CPU and an indistinguishable score vs. `k2`, making distillation into CNN low value.
- **Besides DeBERTa, `k2` itself can act as a teacher.** Benchmark candidate teachers on the exact same test set first — the teacher must be clearly stronger.
- **Scoring inputs must include padded attacks and hard benign values.** Otherwise the student cannot learn the teacher's behavior on them.
- **The teacher's false positives will also transfer.** Keep ground-truth labels authoritative on labeled samples.
- **Use a strict control: the exact same Student on the exact same data without teacher scores.** Otherwise you cannot separate teacher value from data value.

The next path is distillation, which stopped after 5 trials failed to beat the champion; retraining the DeBERTa teacher with the new feeding recipe delivered major gains instead — see [Doc 07](07-distillation-and-teacher.md). Trial-by-trial notes live in [wafi-models#5](https://github.com/huangyingting/wafi-models/issues/5).

---

## Appendix A: All trials

52 scored trials in total. Long-field miss rates are at the 0.5% FPR budget; "vs. `k2`" is the capped-score delta and 95% CI across shared seeds only. For 1-seed trials, the CI does not include seed-to-seed variance. "Long-field FPR over limit" means >0.1%.

| Trial | Change | Seeds | Overall | Capped | Long-field miss, sel / held-out | Long-field FPR | vs. `k2` | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Baseline & champions** | | | | | | | | |
| `t0_start` | Baseline: prior Transformer, 1 field per benign request | 3 | 55.80 | 68.36 | 66.1 / 83.1% | 0.002% | −25.9 [−30.3, −21.4] | Replaced by `t3` |
| `t3_fold` | `t1` + relative pos + shape folding + shifted grid, 3 epochs | 3 | 90.24 | 92.19 | 5.2 / 57.2% | 0.011% | −2.0 [−2.9, −1.5] | Replaced by `d1` |
| `d1_long6` | `t3`, 6 epochs | 3 | 90.59 | 93.36 | 4.0 / 48.8% | 0.013% | −0.9 [−1.7, −0.4] | Replaced by `g1` |
| `g1_mix` | `d1`, replace layer-1 attention with conv | 3 | 91.86 | 94.07 | 4.6 / 45.8% | 0.015% | −0.2 [−0.9, 0.5] | Replaced by `k2` |
| `k2_splicehard` | `g1` + pretraining + 3% splicing + 40% hard benigns | 3 | 93.30 | 94.23 | 1.7 / 30.8% | 0.082% | | **Champion** |
| **Feeding, positions, byte inputs** | | | | | | | | |
| `t1_feed` | `t0` + Student benign feeding, batch size 1,024 | 3 | 87.98 | 91.14 | 4.6 / 57.2% | 0.008% | −3.1 [−4.2, −2.2] | Folded into `t3` |
| `t2_rope` | `t1`, absolute → relative position | 3 | 87.64 | 91.19 | 7.5 / 62.9% | 0.002% | −3.0 [−4.5, −2.3] | Folded into `t3` |
| `t8_bias` | `t3`, alternative relative position (distance bias) | 3 | 88.69 | 91.98 | 4.6 / 53.8% | 0.006% | −2.2 [−3.4, −1.4] | Rejected |
| `t6_cell` | `t3`, raw bytes instead of n-gram table | 1 | 63.88 | 69.02 | 32.8 / 88.9% | 0.006% | −25.4 [−32.9, −19.4] | Far behind, stopped |
| `t7_both` | `t3`, n-gram table + raw bytes combined | 3 | 90.64 | 92.79 | 6.3 / 53.5% | 0.023% | −1.4 [−2.4, −0.5] | Gain inconclusive, blocked |
| **Single-change trials at 3 epochs** | | | | | | | | |
| `d2_more` | `t3`, double benigns per epoch | 1 | 89.81 | 92.31 | 3.4 / 56.1% | 0.000% | −2.1 [−3.4, −1.1] | Rejected |
| `d3_views` | `t3` + decoded views | 1 | 90.51 | 92.48 | 8.6 / 54.2% | 0.000% | −1.9 [−2.9, −0.9] | Rejected, later folded into `g2` |
| `d4_wide` | `t3`, 2,048-byte window | 1 | 87.61 | 91.27 | 5.2 / 58.3% | 0.000% | −3.1 [−4.5, −1.6] | Rejected |
| `d6_syntax` | `t3` + syntax labels | 1 | 89.17 | 92.03 | 5.2 / 54.6% | 0.006% | −2.3 [−3.7, −1.4] | Rejected |
| `d7_hosted` | `t3` + ~15% splicing | 1 | 89.44 | 91.76 | 1.7 / 43.5% | 0.095% | −2.6 [−5.6, −1.5] | Rejected |
| `f2_attack2` | `t3`, repeat attack samples 2× | 1 | 87.87 | 91.52 | 5.2 / 63.5% | 0.011% | −2.9 [−4.6, −2.1] | Rejected |
| **Longer training** | | | | | | | | |
| `e1_both6` | `t7`, 6 epochs | 3 | 90.92 | 93.15 | 5.2 / 51.8% | 0.032% | −1.1 [−2.0, −0.2] | Rejected |
| `e2_both10` | `t7`, 10 epochs | 1 | 90.66 | 93.50 | 1.7 / 49.8% | 0.045% | −0.9 [−2.7, 0.3] | Rejected |
| `e3_views6` | `d1` + n-grams & bytes + decoded views | 3 | 90.14 | 93.74 | 6.9 / 50.3% | 0.030% | −0.5 [−1.2, 0.2] | Rejected |
| `e4_mix6` | `g1` + raw byte inputs | 3 | 91.33 | 93.41 | 4.0 / 50.7% | 0.037% | −0.8 [−1.4, −0.2] | Rejected |
| `f1_pre6` | `e1` + pretraining | 3 | 92.55 | 94.33 | 2.3 / 48.5% | 0.006% | +0.1 [−0.6, 0.7] | Gain inconclusive, blocked |
| `f3_splice6` | `e1` + ~6% splicing | 1 | 90.04 | 92.54 | 0.0 / 32.8% | 0.106% | −1.8 [−2.9, −1.1] | Rejected |
| **Convolution before attention** | | | | | | | | |
| `g2_mixviews` | `g1` + decoded views | 3 | 92.24 | 94.63 | 5.2 / 41.2% | 0.013% | +0.4 [−0.3, 0.9] | Gain inconclusive, blocked |
| `g3_hard` | `g1`, 40% hard benigns | 1 | 89.84 | 93.62 | 3.4 / 47.6% | 0.011% | −0.8 [−3.0, 0.0] | Rejected |
| `g4_lr2` | `g1`, 2× learning rate | 1 | 92.22 | 94.87 | 3.4 / 42.8% | 0.017% | +0.5 [−0.8, 0.9] | Folded into `i1` |
| `g5_drop` | `g1`, higher n-gram dropout | 1 | 90.93 | 93.97 | 6.9 / 43.5% | 0.000% | −0.4 [−2.3, 0.4] | Rejected |
| `g6_lrhalf` | `g1`, 0.5× learning rate | 1 | 92.29 | 94.17 | 5.2 / 35.1% | 0.006% | −0.2 [−1.2, 0.5] | Rejected |
| `h1_premix` | `g1` + pretraining | 3 | 92.90 | 94.33 | 2.3 / 43.5% | 0.010% | +0.1 [−0.4, 0.5] | Gain inconclusive, blocked |
| `i1_lr2` | `g2`, 2× learning rate | 3 | 92.11 | 94.43 | 5.2 / 45.0% | 0.008% | +0.2 [−0.5, 0.8] | Rejected |
| `i2_pre` | `g2` + pretraining | 3 | 93.21 | 94.61 | 5.2 / 42.6% | 0.028% | +0.4 [−0.2, 0.8] | Gain inconclusive, blocked |
| `i4_prelr2` | `i2`, 2× learning rate | 1 | 92.77 | 94.77 | 3.4 / 42.8% | 0.011% | +0.4 [−0.6, 0.9] | Rejected |
| `i5_both` | `g2` + raw byte inputs | 1 | 91.76 | 93.95 | 6.9 / 46.9% | 0.034% | −0.4 [−1.6, 0.4] | Rejected |
| `j1_pre128` | `i2`, decoded views capped at 128 bytes | 3 | 92.81 | 94.15 | 4.0 / 42.4% | 0.008% | −0.1 [−0.7, 0.3] | Rejected |
| `k4_pre10` | `h1`, 10 epochs | 1 | 93.40 | 94.39 | 3.4 / 41.3% | 0.017% | +0.0 [−0.8, 0.7] | Rejected |
| `k5_prelong` | `h1`, oversample long content in pretraining | 1 | 92.82 | 94.17 | 5.2 / 46.9% | 0.006% | −0.2 [−1.1, 0.4] | Rejected |
| **Padding training** | | | | | | | | |
| `i3_splice` | `g2` + ~3% splicing | 1 | 92.68 | 93.79 | 0.0 / 25.8% | 0.095% | −0.6 [−1.6, 0.1] | Pivoted to `k1`, `k2` |
| `k1_splicelong` | `h1` + ~3% splicing + oversample long values | 1 | 93.59 | 94.72 | 3.4 / 32.5% | 0.073% | +0.3 [−0.5, 0.7] | Only 1 seed run |
| `k3_splicelonghard` | `k2` + oversample long values | 1 | 94.02 | 94.67 | 1.7 / 36.9% | 0.140% | +0.3 [−0.4, 0.8] | Long-field FPR over limit |
| `l1_pad1` | `k2`, 4 padding types, ~3% | 1 | 93.09 | 94.22 | 1.7 / 33.9% | 0.212% | −0.2 [−0.9, 0.2] | Long-field FPR over limit |
| `l2_pad3` | `k2`, 4 padding types, ~9% | 1 | 93.10 | 93.69 | 1.7 / 27.7% | 0.179% | −0.7 [−2.0, −0.1] | Long-field FPR over limit |
| `l3_pad6` | `k2`, 4 padding types, ~18% | 1 | 93.69 | 94.03 | 0.0 / 28.8% | 0.262% | −0.3 [−1.2, 0.5] | Long-field FPR over limit |
| `l4_pad3plain` | `l2`, no padding in last 2 epochs | 3 | 92.42 | 93.90 | 2.9 / 39.2% | 0.048% | −0.3 [−0.9, −0.0] | Not better, not promoted |
| `m1_pad1plain2` | `l1`, no padding in last 2 epochs | 1 | 92.88 | 94.12 | 1.7 / 39.5% | 0.011% | −0.3 [−1.7, 0.2] | Not better, not promoted |
| `m2_pad1plain1` | `l1`, no padding in last 1 epoch | 1 | 93.76 | 94.21 | 3.4 / 30.3% | 0.128% | −0.2 [−1.1, 0.3] | Long-field FPR over limit |
| `m3_pad1longplain2` | `m1` + oversample long values | 1 | 91.93 | 93.49 | 3.4 / 39.1% | 0.011% | −0.9 [−2.3, −0.2] | Rejected |
| **Champion ablations** | | | | | | | | |
| `x1_noinit` | `k2`, no pretraining | 3 | 92.86 | 93.81 | 0.6 / 32.7% | 0.134% | −0.4 [−0.9, 0.0] | Not better |
| `x2_nosplice` | `k2`, no splicing | 3 | 93.48 | 94.50 | 1.7 / 44.3% | 0.024% | +0.3 [−0.2, 0.7] | Overall tied, padding much worse |
| `x3_nohard` | `k2`, hard benigns back to 20% | 3 | 92.33 | 93.80 | 1.7 / 34.4% | 0.093% | −0.4 [−0.8, −0.1] | **Worse**; hard benigns help |
| **More layers & heads on champion** | | | | | | | | |
| `n1_l3` | `k2`, 1 → 2 attention layers | 3 | 93.35 | 94.10 | 1.1 / 31.6% | 0.080% | −0.1 [−0.6, 0.2] | Not better, hits CPU cap |
| `n2_l4` | `k2`, 1 → 3 attention layers | 3 | 93.64 | 94.47 | 1.1 / 28.5% | 0.166% | +0.2 [−0.3, 0.7] | Not better, CPU & long-field FPR over limit |
| `n3_h8` | `k2`, 4 → 8 heads | 3 | 92.98 | 93.98 | 2.3 / 31.6% | 0.104% | −0.2 [−0.7, 0.1] | Not better, long-field FPR slightly over |
| `n4_l4h8` | `k2`, 3 attention layers, 8 heads | 3 | 94.10 | 94.86 | 0.0 / 28.4% | 0.168% | **+0.6 [0.1, 1.1]** | Better, but CPU & long-field FPR over limit; not promoted |

Three additional trials had no scores: `t4_byte` and `t5_lag` (one position per byte, too slow to train) and `h2_premixboth` (stopped early).

---

## Appendix B: Per-class recall

0.5% FPR budget, 3-seed average, in %. Each cell is Student `t2` / CNN `j2` / `k2`. In held-out sources, many samples carry source-level class labels.

| Class | Selection count | Selection half | Held-out count | Held-out sources | Confirmation half |
|---|---:|---:|---:|---:|---:|
| SQL | 4,747 | 99.5 / 99.8 / 99.8 | 2,378 | 93.9 / 93.8 / 97.1 | 98.8 / 99.7 / 99.8 |
| XSS | 2,163 | 99.8 / 99.7 / 99.7 | 1,893 | 94.6 / 93.4 / 96.5 | 99.8 / 99.9 / 99.9 |
| Path | 1,543 | 99.5 / 99.4 / 99.3 | 2,218 | 87.4 / 89.7 / 90.4 | 99.3 / 99.5 / 99.2 |
| Shell | 821 | 95.0 / 96.6 / 97.4 | 2,585 | 85.7 / 86.5 / 90.7 | 92.0 / 96.7 / 97.5 |
| Template | 261 | 93.6 / 96.4 / 96.2 | 2,532 | 87.3 / 89.1 / 92.4 | 91.4 / 95.8 / 96.7 |
| Expression / Log4j | 248 | 95.8 / 96.1 / 95.8 | 2,211 | 90.6 / 90.3 / 93.0 | 94.4 / 96.1 / 97.6 |
| SSRF | 171 | 97.5 / 98.6 / 98.8 | 1,100 | 88.6 / 89.2 / 94.5 | 93.9 / 99.3 / 99.5 |
| Code | 158 | 95.6 / 96.6 / 96.0 | 1,572 | 87.8 / 87.6 / 91.3 | 92.3 / 95.7 / 96.6 |
| XML | 137 | 99.5 / 99.8 / 99.8 | 790 | 94.0 / 92.3 / 94.6 | 99.2 / 98.9 / 99.5 |
| NoSQL | 70 | 99.0 / 98.6 / 99.5 | 1,000 | 80.6 / 79.0 / 84.2 | 95.9 / 98.8 / 98.2 |
| LDAP | 61 | 96.7 / 96.7 / 98.9 | 950 | 89.9 / 87.7 / 91.5 | 98.2 / 98.2 / 98.8 |
| Deserialization | 58 | 89.7 / 90.2 / 90.2 | 1,860 | 71.0 / 77.5 / 81.4 | 98.1 / 98.1 / 98.7 |
| XPath | 34 | 100.0 / 99.0 / 99.0 | 713 | 92.3 / 88.2 / 92.3 | 98.7 / 98.1 / 98.7 |

---

## Appendix C: Recall across the 18 held-out sources

0.5% FPR budget, 3-seed average, in %. **Individual sources can be swayed by one or two fields** — see [Section 9.4](#94-did-the-model-actually-recognize-the-attack) when reading `crs_regression`.

| Source | Requests | Student `t2` | CNN `j2` | `k2` |
|---|---:|---:|---:|---:|
| `github_security_tests` | 3,207 | 82.6 | 85.3 | 88.3 |
| `wafi_rare_families` | 1,698 | 93.6 | 92.8 | 95.6 |
| `waftester` | 1,071 | 93.8 | 94.3 | 95.3 |
| `metasploit_requests` | 1,063 | 91.3 | 91.1 | 93.0 |
| `hf_aiwaf` | 1,044 | 92.6 | 90.7 | 95.9 |
| `modsec30d` | 1,044 | 80.7 | 88.4 | 87.9 |
| `nuclei_cves` | 928 | 95.1 | 96.3 | 96.9 |
| `payloads_curated` | 917 | 89.9 | 92.1 | 93.9 |
| `phpggc_objects` | 849 | 65.4 | 74.2 | 78.6 |
| `community_payloads` | 612 | 97.0 | 97.3 | 97.6 |
| `crs_regression` | 508 | 87.7 | 84.9 | 100.0 |
| `nemesida` | 486 | 89.8 | 90.3 | 92.9 |
| `vps_honeypot` | 352 | 99.7 | 98.4 | 99.4 |
| `nuclei_vulns` | 224 | 96.0 | 95.7 | 97.8 |
| `wordpress_scans` | 216 | 84.9 | 86.7 | 88.4 |
| `wstg_examples` | 199 | 94.8 | 89.8 | 95.8 |
| `sandbox_escape_snippets` | 118 | 87.0 | 92.4 | 93.8 |
| `wafi_evasion_synth` | 113 | 65.2 | 69.0 | 62.8 |

`wafi_evasion_synth` is the only source where `k2` clearly dropped; it has just 113 requests consisting of synthetic evasion mutations.

---

## Appendix D: Scripts and result files

Transformer scripts live under `experiments/transformer/` (shared evaluation and chart scripts under `experiments/eval/`):

| File | Purpose |
|---|---|
| `experiments/transformer/transformer_model.py` | Model architecture and training recipe |
| `experiments/transformer/pretrain_transformer_benign.py` | Pretraining on benign traffic |
| `experiments/transformer/train_transformer.py`, `champion.json` | Training, comparison, promotion; full recipe of the current champion |
| `experiments/transformer/eval_transformer_close.py` | Confirmation half, external suites, strict credit scoring |
| `experiments/transformer/bench_transformer_cpu.py` | Single-thread CPU latency benchmark |
| `experiments/transformer/report_transformer.py`, `plot_transformer_figures.py` | Compile official results and generate the figures in this doc |
| `experiments/eval/eval_padding_evasion.py` | Padding resilience test, shared across all three paths |
| `experiments/eval/eval_all_champions.py` | Head-to-head final evaluation across Student, CNN, and Transformer champions |
| `experiments/eval/collect_every_run.py`, `build_bilingual_tables.py` | Aggregate all metrics from every run to build the tables under [`data/`](data/README.md) |
| `experiments/eval/plot_overview_figures.py` | Generate cross-model figures for Docs [07](07-distillation-and-teacher.md), [01](01-training-playbook.md), [02](02-how-we-got-here.md), [03](03-data-journey.md), and Section 8.1 here. **Reads only committed reports, so anyone can redraw them** |

Spliced and padded samples are generated by `experiments/data/build_padded_spliced.py`.

To redraw the cross-model figures from the repository root:

```bash
uv run --no-sync --with matplotlib python experiments/eval/plot_overview_figures.py
```

Official result files:

- `reports/waf_attack_transformer_path_v1.json`: all trials, confirmation half, ablations, deeper/wider variants, padding tests, strict data hygiene, strict credit scoring, external suites, CPU.
- `reports/waf_attack_transformer_figures_v1.json`: plotting data, including per-seed scores.

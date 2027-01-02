# 01. Training Playbook: Read This First Before Starting the Next Run

**English** · [中文](zh/01-training-playbook.md)

> [Docs Home](README.md) · [Playbook](01-training-playbook.md) · [Model Journey](02-how-we-got-here.md) · [Data Journey](03-data-journey.md) · [Terms & Scoring](00-terms-and-scoring.md)

Across four paths (Student, CNN, Transformer, and distillation) plus the DeBERTa Teacher, we formally compared 160 recipes across 268 training runs (excluding DeBERTa runs). This page keeps only **actionable conclusions**, noting how strong the evidence is for each one and linking to the source.

To follow **why** we took each step, read [Document 02 (Models)](02-how-we-got-here.md) and [Document 03 (Data)](03-data-journey.md). Path-by-path deep dives live in [04](04-student-path.md), [05](05-cnn-path.md), [06](06-transformer-path.md), and [07](07-distillation-and-teacher.md); every raw measurement is in [`data/`](data/README.md).

**In one sentence: get the benign feeding recipe right first, fill missing data gaps second, and change the model architecture last.**

Terms and scoring rules are defined in [Document 00](00-terms-and-scoring.md). Pitfalls from earlier versions (`v1`–`v6`) are collected in [Document 13](13-troubleshooting-casebook.md).

**Just want the charts?**

| Question | Where to look |
|---|---|
| Where each of the three models shines, and why Transformer won | [Section 1](#1-final-conclusions) |
| How many points each kind of change is worth | [Section 2](#2-what-actually-helped-ranked-by-impact) |
| How scores climbed step by step | [Top of Document 02](02-how-we-got-here.md) |
| How the training data was improved release by release | [Document 03, Section 3](03-data-journey.md#3-making-the-data-look-like-the-real-world-v30v32) |
| Why two recall numbers at different FPRs cannot be compared | [Document 02, Section 1](02-how-we-got-here.md#1-starting-point-comparing-four-models-without-a-clear-answer) |
| What actually drives attack detection | [Document 02, Section 2](02-how-we-got-here.md#2-zooming-in-on-shell-testing-an-idea-in-minutes) |
| Whether padding resistance came from the model or the data | [Document 02, Section 7](02-how-we-got-here.md#7-bringing-padding-data-back-to-the-other-two-paths) |
| Whether the conclusions still hold on an untouched exam | [Document 02, Section 10](02-how-we-got-here.md#10-final-comparison-on-the-untouched-confirmation-exam) |
| Which attack classes remain hardest | [Document 02, Section 12](02-how-we-got-here.md#12-all-four-model-families-side-by-side) |
| Whether adding attention layers or heads is worth the cost | [Document 06, Section 8.1](06-transformer-path.md#81-more-attention-layers-and-heads-the-largest-variant-wins-slightly-too-slowly) |
| Why distillation failed, and why `xsmall` was chosen as Teacher | [Document 07, Section 3](07-distillation-and-teacher.md#3-results-of-the-five-training-runs), [Section 5](07-distillation-and-teacher.md#5-teacher-deberta-same-size-major-gain-from-better-feeding) |

---

## 1. Final conclusions

**The best standalone model at detecting attacks is Transformer `k2_splicehard`.** Training stops here. It is not ready for direct blocking yet; the next step is porting it into the gateway in detect-only (logging) mode while expanding data.

| 3-seed average | Student `t2_pad3` | CNN `u1_k2data` | **Transformer `k2_splicehard`** |
|---|---:|---:|---:|
| **Capped score (cap 10), selection half** | 92.00 | 93.81 | **94.23** |
| **Capped score (cap 10), confirmation half** | 87.31 | 86.79 | **91.84** |
| Confirmation half, 13-class macro recall, FPR budget 0.1% / 0.5% | 90.3% / 96.3% | 88.9% / 98.0% | **95.9% / 98.5%** |
| Unseen sources, 13-class macro recall, 0.1% / 0.5% | 82.7% / 88.0% | 86.1% / 88.8% | **87.5% / 91.5%** |
| Unseen sources, long-attack miss rate, 0.5% | 49.9% | 36.0% | **30.8%** |
| Short attacks hidden in long content, worst-case recall, 0.5% | 76.5% | 91.4% | **95.0%** |
| Long-field benign request FPR, selection / confirmation half, 0.5% | **0.041% / 0.067%** | 0.082% / 0.101% | 0.082% / 0.107% |
| Selection threshold applied to confirmation half, actual FPR (0.1% / 0.5% budget) | 0.46% / 0.63% | 0.23% / 0.70% | **0.21% / 0.45%** |
| Single-threaded CPU, P50 / P95 / P99 (ms) | **0.86 / 3.45 / 6.63** | 2.77 / 12.12 / 23.43 | 2.87 / 11.89 / 25.82 |

The fourth path, distillation, did not produce a student better than `t2_pad3`. Full numbers are recorded in `reports/waf_attack_final_v1.json`.

![Comparison of the three final models across generalization, long-attack miss rate, padding resistance, FPR transfer, long-field FPR, and CPU latency](assets/overview/07-final-comparison.svg)

**How to read this:** The top row shows attack-detection capability—Transformer leads all three metrics, with the largest gaps over Student on padding resistance and long attacks. The bottom row shows cost: when thresholds move to unseen benign traffic, only Transformer stays inside the 0.5% budget (all three exceed the 0.1% budget); Student has the lowest long-field FPR and the lowest CPU latency.

**Why we chose `k2`**

- Before opening the confirmation half for CNN `u1`, we locked the decision rule: default to `k2` unless CNN beat it on the confirmation half with a 95% CI excluding 0 (`k2` and Student had already been inspected at wrap-up).
- The opposite happened: on the confirmation half, `k2` beat CNN by 5.1 points (95% CI [0.4, 11.1]) and beat Student by 4.5 points ([2.1, 7.2]).
- **The lead is mainly at the stricter 0.1% tier.** At 0.5% FPR, `k2` leads CNN by only 0.6 points (confirmation half) and 2.8 points (unseen sources). On the selection half, the 0.4-point lead over CNN is inconclusive ([−0.03, 0.96]).
- CPU latency matches CNN. **If CPU is a hard constraint, choose Student**: roughly one-third the latency, at the cost of 3.5 to 4.8 fewer points on unseen sources and nearly 20 points lower recall on padded attacks.
- **Adding attention layers and heads was tested and rejected.** The largest variant (3 attention layers, 8 heads) gained 0.63 in capped score, but increased CPU latency by 60%–80% and doubled long-field FPR. See [Document 06, Section 8.1](06-transformer-path.md#81-more-attention-layers-and-heads-the-largest-variant-wins-slightly-too-slowly).

**Why it cannot block directly yet**

- **The gateway has no runtime for it yet.** Current latencies were measured in PyTorch and must be re-benchmarked after porting to Rust.
- **FPR drifts above budget on new sites.** A 0.1% budget becomes 0.21% in practice on the confirmation half, and on the external BlazeHTTP suite FPR reaches 1.5%–2.4% because its benign traffic looks more attack-like.
- **30.8% of unseen long attacks are still missed.**

**Recommended next steps, in order**

1. Port `k2` into the gateway and run it in `detect` (log-only) mode.
2. Recalibrate thresholds on real site traffic and collect false-positive benign requests. Consider blocking only after FPR stabilizes within budget.
3. Add attack samples from new sources (see [Section 7](#7-open-gaps-and-recommended-next-order)). **Retrain only after adding new data—do not keep tweaking model architectures on this same dataset.**
4. Finally, measure how much incremental recall it adds on top of the existing deterministic WAF.

### DeBERTa Teacher

**The Teacher is locked to `deberta-v3-xsmall`**, strictly for offline use and not for online serving. At the exact same model size, switching to the improved benign feeding recipe lifted selection-half recall by roughly 14 and 9 percentage points. Its mean score reached 93.53 versus 92.37 for a single `k2`, but with only 1 seed that lead is not yet proven.

**Scaling up to `base` showed no proven improvement**: with 2.6× as many parameters, its mean score was only +0.73 higher (95% CI [−0.82, 2.13]). **Ensembling with `k2` was reliably stronger**, beating standalone `xsmall` by 2.10 points ([1.01, 3.27]). See [Document 07, Section 6](07-distillation-and-teacher.md#6-scaling-up-to-base-no-proven-improvement).

---

## 2. What actually helped, ranked by impact

"Reliable" means all 3 seeds completed and the 95% confidence interval excludes 0.

| Technique | Impact | Evidence strength | Reference |
|---|---|---|---|
| **Use all benign fields, sample by √(request count), and add hard benign mining** | Capped score: Student +15.6, CNN +14.3, Transformer +22.8; DeBERTa selection recall also surged | Reliable across all four model families | [04 §6](04-student-path.md#6-the-three-steps-that-worked-benign-data-only), [05 §4](05-cnn-path.md#4-step-1-adopt-students-benign-feeding), [06 §4](06-transformer-path.md#4-step-1-align-benign-feeding-and-positions), [07 §5](07-distillation-and-teacher.md#5-teacher-deberta-same-size-major-gain-from-better-feeding) |
| **Embed both attacks and benign values inside long ordinary text during training** (~3%–9% of samples changed) | Worst-case padded recall: Student 1.6% → 76.5%, CNN 6.3% → 91%–95%, Transformer 45.6% → 95.0% | Huge gap across all three model families; no CI computed | [04 §15](04-student-path.md#15-follow-up-retraining-with-padding-data-new-champion-t2_pad3), [05 §15](05-cnn-path.md#15-follow-up-switching-to-transformers-data-new-champion-u1_k2data), [06 §6](06-transformer-path.md#6-padding-short-attacks-hidden-in-long-content-bypassed-almost-everything) |
| Train Transformer for 6 epochs instead of 3 | +1.17 | Reliable, Transformer only | [06 §5](06-transformer-path.md#5-step-2-train-longer-convolution-before-attention) |
| Shape folding for long digits/random strings + shifted patch grid during training | ~+0.8 each | Reliable, verified individually on CNN | [05 §5](05-cnn-path.md#51-shape-folding-and-shifted-grids-are-both-essential) |
| Replace Transformer's first layer with convolution | +0.71 | Reliable | [06 §5](06-transformer-path.md#5-step-2-train-longer-convolution-before-attention) |
| Raise hard benign share from 20% to 40%, **paired with padding** | +0.44 | Reliable on Transformer only; raising it alone on Student did not help | [06 §6.3](06-transformer-path.md#63-which-of-the-three-changes-actually-mattered) |
| Ensemble two **architecturally different** models | `k2` + `j2` (3 seeds each, 6-model average) capped score 95.59 vs 94.23 for standalone `k2` | No CI computed; part comes from multi-seed averaging; CPU costs add up | [07 §5.2](07-distillation-and-teacher.md#52-compared-against-the-small-models) |
| Add decoded views | +0.4 to +0.8 | **Likely helpful, not proven**; increases CPU cost | [05 §8](05-cnn-path.md#8-closest-challenger-decoded-views-and-syntax-labels), [06 §8](06-transformer-path.md#8-what-did-not-help-or-stayed-inconclusive) |

**Architecture tweaks combined are worth a fraction of a point to two points; fixing the benign feeding recipe is worth well over ten points.**

![Capped-score impact with 95% confidence intervals across four change categories: benign feeding, training setup, input representation, and architecture](assets/overview/02-what-each-step-is-worth.svg)

**How to read this:** Each row is compared solely against its paired control; dots show mean deltas and horizontal bars show 95% CIs (any bar touching the vertical 0 line is inconclusive). Red benign-feeding changes sit far to the right, while every other category hugs 0. Two strongly negative bars are informative too: dropping the n-gram hash table on CNN loses over 6 points, and failing to pool across the whole window loses over 2 points. This chart shows 14 representative changes; all measurements live in [`data/`](data/README.md). Padding resistance is not plotted here because it leaves capped score unchanged—see [Document 02, Section 7](02-how-we-got-here.md#7-bringing-padding-data-back-to-the-other-two-paths).

---

## 3. What Did Not Help — Stop Retrying These

Unless dataset scale or source diversity changes dramatically, none of the following is worth redoing:

| Technique | Where tested | Outcome |
|---|---|---|
| Making models wider, deeper, or enlarging the n-gram table | Student, CNN | Within noise; model capacity is not the bottleneck |
| Adding only attention layers, or only attention heads | Transformer | Within noise. Raising both to 3 layers / 8 heads gained +0.63 but blew the CPU budget; averaging two runs of the same model gave a similar lift |
| Dropping the n-gram table and reading raw bytes directly | CNN, Transformer | Much worse and slower; dataset size is too small to learn from scratch |
| Oversampling rare classes or small sources | Student, CNN | No improvement |
| Tuning learning rate, weight averaging, swapping loss functions, random span masking | All three paths | No reliable improvement |
| Training more epochs | Student, CNN | No reliable improvement |
| Reading longer windows at once | CNN, Transformer | No improvement |
| Whole-request aggregation | Student, CNN | Score rose, but half to all of the gain came from **recognizing request sources** |
| Sampling benign values proportional to raw request frequency | Student | Worse than square-root sampling |
| Teacher distillation on already-labeled training data | Student | Teacher merely repeats existing labels without adding new information |
| Distillation on spliced synthetic strings | Student | The spliced content itself hurts; the Teacher only cancels out the damage |

---

## 4. Where Our Earlier Judgment Was Wrong

This is the highest-value section to read. Every item below looked backed by data at the time and was later overturned:

| Earlier belief | Actual reality | How we caught it |
|---|---|---|
| Overall model recall was 95.8% | Dropped to 92.5% on the full benign pool, and 13-class macro recall was only 71.6% | The earlier exam sampled only a subset of benign requests |
| The model false-positived on many benign requests | 269 of 282 false positives were the **exact same word** `base64` | Grouped false positives by distinct value |
| Long-field misses happened simply because fields were long | Two separate issues were tangled: unseen attack syntax vs. attacks drowned out by long benign context | Built a dedicated padding exam |
| Transformer sees farther, so it will handle long attacks better | Without padding training it was just as bad as CNN; with padding training both became equally strong | Compared both architectures on the same data |
| Whole-request aggregation added 5.6 points | Roughly half came from source recognition on Student, and all of it on CNN | Transplanted attacks onto unrelated benign requests and re-tested |
| Per-patch scoring reduced long-field misses | No real effect | Looked only at seed 1; vanished once seeds 2 and 3 finished |
| `c1` beat the champion by 1.3 points | Only +0.3, effectively zero | Same reason (seed 1 only) |
| We had 3.43M unlabeled fields ready for distillation | Only 6,341 unique values remained after deduplication | Counted again before starting |
| DeBERTa was ready to act as Teacher | Under the old feeding recipe it performed worse than Student; only after fixing feeding did it clearly pull ahead | Re-scored it on the current exam |
| Padded variants made up 10% and 30% of training | Actually ~3% and ~9%, because a secondary filter ran after the nominal probability | Counted actual sampled examples |

Four recurring lessons emerge:

1. **Single-seed gaps under 1 point mean nothing.** Rerunning the same recipe with another seed moves scores by ~1 point.
2. **Whenever scores jump suddenly, hunt for shortcuts** before celebrating.
3. **Recompute old numbers before citing them.** If the exam, data, or model changed, old conclusions may no longer hold.
4. **When a metric worsens, inspect the individual failing examples first** before proposing a fix. Usually the answer is not in the model.

---

## 5. Before starting a new experiment

The [Document 13 checklist](13-troubleshooting-casebook.md#12-checklist-for-the-next-training-run) covers data and evaluation fundamentals. Add these checks from the four paths:

**Before starting**

- [ ] Can state in one sentence what question this run answers and **what result will make you stop**
- [ ] Any cited baseline numbers have been recomputed on the current exam
- [ ] Champion-promotion and stopping rules are written down before seeing results
- [ ] Only one change per run—or if bundled, leave-one-out controls are planned up front
- [ ] Any newly added training data has a paired control using the same data without the new method
- [ ] Any transform applied to attacks is also applied symmetrically to benign samples
- [ ] Considered whether fewer training runs could answer the question first

**After seeing results**

- [ ] Ran all 3 seeds and computed confidence intervals
- [ ] Conclusions agree across cap 3, cap 10, cap 30, and uncapped scoring
- [ ] Padding resistance was tested and long-field FPR stayed within budget
- [ ] Any recipe using field names or whole-request context passed a transplanted-background control
- [ ] Inspected the top false-positive values to verify one word is not driving the result
- [ ] After a new champion wins, ran leave-one-out ablations on each individual change

**Before going live**

- [ ] Calibrated thresholds on the target site's own benign traffic; reusing thresholds across sites turns a 0.1% budget into 0.2%–0.5% in practice
- [ ] Scored the site's own domain name—if it happens to cross the threshold, every request on that site will false-positive (see [04 §15](04-student-path.md#15-follow-up-retraining-with-padding-data-new-champion-t2_pad3))
- [ ] Checked FPR specifically on long lists, source code, security advisories, and long runs of repeated characters

---

## 6. Ways to Save Time

- **Explore with small models first, then transfer to large ones.** Student takes minutes per seed whereas DeBERTa takes hours. Benign feeding and padding were both discovered on small models and worked immediately when ported up.
- **Share one data, sampling, and scoring pipeline across all models**, swapping only the model file. That guarantees apples-to-apples comparisons and let us onboard DeBERTa in a single day.
- **Screen with seed 1, and only run seeds 2–3 on promising candidates.** Seed 1 can eliminate losers, never crown winners.
- **Persist every model individually with recipe and data hashes embedded in its metadata.** Interrupted sweeps resume cleanly without mixing stale results.
- **Quote runtimes from a complete measured epoch**, especially epochs with hard-benign mining. See [07 §7](07-distillation-and-teacher.md#7-engineering-lessons-from-training-larger-models) for large-model engineering tips.
- **Optimize the scoring pass used for hard-benign mining.** For large models, scoring can take longer than training; bucketing similar-length inputs together to cut padding sped up DeBERTa by ~25% with identical accuracy.
- **Training is not bit-reproducible**, so do not carelessly delete archived weights or score files.

---

## 7. Open gaps and recommended next order

| Gap | Current state | Recommendation |
|---|---|---|
| Unseen long attacks | Even the best `k2` misses 31%, including nearly 80% of JavaScript sandbox escapes | **Add attack samples from new sources.** All three small models fail on the same examples—swapping architectures will not fix it |
| Attack-like benign content | Source code, security advisories, and search URLs containing `select` or `passwd` still false-positive | Collect targeted benign corpora covering these patterns |
| Long runs of repeated characters | CNN and Transformer have ~15% FPR | Adding a small amount of synthetic filler drops this to 0%–5%, but raises long-field FPR—monitor both together |
| Base64, compressed blobs, multi-layer encoding | High FPR on DeBERTa | Add benign long-form examples with these encodings |
| 0.1% threshold stability | Drifts when applied to new sites | Calibrate thresholds across a broader set of sites |
| Small sample counts in several exam classes | Selection half has only 34 XPath, 58 deserialization, and 61 LDAP attacks | Expand exam coverage so improvements in these classes become measurable |

**Data sources rank first, not the model.**

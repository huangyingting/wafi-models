# 02. The Model Training Journey: From an Inconclusive Four-Way Comparison to Choosing Transformer

**English** · [中文](zh/02-how-we-got-here.md)

> [Docs home](README.md) · [Playbook & conclusions](01-training-playbook.md) · [Model journey](02-how-we-got-here.md) · [Data journey](03-data-journey.md) · [Terms & scoring](00-terms-and-scoring.md)

This document tells the chronological story of **how our conclusions were reached**: what we saw at each step, how we reasoned about it, what we changed, and why that dictated the next move. If you want only the final takeaways, read [Doc 01](01-training-playbook.md).

On the night of 2026-12-31 we ran an initial four-family comparison and fast Shell-only pilots; after locking formal rules on 2027-01-01, by the morning of 2027-01-02 we had formally compared **160 recipes across 268 training runs**, plus two sizes of DeBERTa.

- The data thread lives in [Doc 03](03-data-journey.md): how the dataset evolved version by version and why.
- Round-by-round reasoning and comparison tables live in the round logs: [Student](rounds/student.md), [CNN](rounds/cnn.md), [Transformer](rounds/transformer.md), and [Distillation & teachers](rounds/distillation.md).
- Complete test numbers (every seed, both FPR tiers, 13-class recall, padding, CPU, training loss) live under [`data/`](data/README.md).
- Earlier `v1`–`v6` history lives in [Doc 11](11-iterations-and-lessons.md) and [Doc 13](13-troubleshooting-casebook.md).
- Every chart below is rendered by `experiments/transformer/overview_figures.py` strictly from committed JSON reports; see [Doc 06 Appendix D](06-transformer-path.md#appendix-d-scripts-and-result-files) for commands.

```mermaid
flowchart TD
    A["4 models compared together, 512B window<br/>inputs, architectures, and FPRs confounded"] --> B["Shrink to Shell only for rapid iteration<br/>learned what was worth testing"]
    B --> C["Lock formal rules: 13-class macro recall,<br/>shared exam, pre-committed criteria"]
    C --> D["Student: 76.07 -> 91.71<br/>changed benign feeding only"]
    D --> E["CNN: 78.64 -> 93.78<br/>copied feeding + shape folding & shifted grid"]
    E --> F["Transformer: 68.36 -> 94.07<br/>longer training + conv before attention"]
    F --> G["Long-attack miss rate refused to budge<br/>discovered the exam tested the wrong thing"]
    G --> H["New padding exam: worst case only 9.6%<br/>padded samples + hard mining -> 95.0%, k2 wins"]
    H --> I["Bring padding data back to the others<br/>Student 92.00, CNN 93.81"]
    I --> J["Distillation: teacher helped, inputs hurt -> stopped"]
    J --> K["Improve teacher: better feeding surged; scaling unproven"]
    I --> L["All four paths done; untouched confirmation exam: k2 wins"]
    L --> M["More layers & heads: higher score, exceeded CPU & FPR caps"]
```

Numbers in the diagram are 3-seed mean capped scores.

**All 154 recipes across the three small-model paths plotted together:**

![Every recipe and reigning champion trajectory across the Student, CNN, and Transformer paths](assets/overview/01-climb.svg)

**How to read it:** Each dot is one recipe; the step line tracks the reigning champion, jumping whenever a challenger unseats it. The final step looks nearly flat because that promotion was driven by padding resistance rather than overall capped score.

- **The biggest leap sits right at the start on every path** — fixing benign feeding.
- Outside the 3 starting baselines, only 6 recipes fall below 90 while almost everything else clusters between 90 and 95 (scoring whole-request models after background swapping), suggesting **we are close to the ceiling on this dataset**.
- **Many gray dots sit above the champion line yet did not win.** Reasons vary: single-seed only (hollow), confidence interval crossing zero, FPR or CPU over budget, or weak padding resistance.
- **Red crosses mark recipes allowed to inspect the full request.** They scored very high, then dropped sharply when request backgrounds were swapped — the vertical line shows how many points came solely from memorizing request context.

## 1. Starting point: comparing four models without a clear answer

**What we ran.** All attack classes, 512-byte window: four input variants for Student, and one each for CNN, Transformer, and DeBERTa.

**What we saw.** At each model's own calibrated cutoff, CNN looked far ahead of Student: 84.0% recall on unseen sources versus Student's 72.1%. Yet CNN's false-positive rate was also twice as high (0.815% vs. 0.405%). **Once we aligned every model to the exact same 0.5% FPR, CNN's lead vanished:**

| Aligned to 0.5% FPR, seed mean | Overall recall | Unseen sources |
| --- | ---: | ---: |
| Student, raw value only | 95.8% | 71.9% |
| CNN | 91.8% | 66.5% |
| Transformer | 88.8% | 49.5% |
| DeBERTa | 98.7% | 92.8% |

![At separate thresholds CNN leads Student; after aligning all models to 0.5% FPR the lead disappears](assets/overview/03-same-false-alarms.svg)

**How to read it:** Moving right on the left panel means more false alarms — CNN bought higher recall with twice the FPR. Aligning FPR on the right panel drops CNN below Student.

Comparing CNN against Student with identical inputs (`student_local`) showed the exact same pattern: at separate cutoffs CNN led by +7.25 pp [5.43, 9.28]; after aligning FPR it trailed by −1.8 pp.

**Why we paused.** The comparison itself was confounded:

- CNN and Transformer were fed shuffled, merged fragments rather than raw byte order, negating their structural strengths.
- Only Student had controlled input ablations; the other architectures did not.
- Every model trained for just 3 epochs, which did not guarantee equal convergence across architectures.
- One CNN seed collapsed (86.8% overall recall vs. ~94% on the other two). Excluding it put CNN neck-and-neck with Student — showing **means alone can mislead**.

**Rule we kept: never compare recall numbers measured at different false-positive rates.**

## 2. Zooming in on Shell: testing an idea in minutes

**Why Shell only.** Full 13-class training was too slow to explore many ideas. Shell injection has enough independent samples and crisp syntax to tell whether a model learned real grammar or merely memorized keywords. Each trial used 1 seed, scored on 1,415 attacks and 13,251 benign requests.

Five pilot rounds ran sequentially, each informing the next. All recall numbers below are overall recall aligned to 0.5% FPR:

| What we tested | What we saw | What we concluded |
| --- | --- | --- |
| 1. Max-field score vs. whole-request aggregation | CNN 68.83% → 84.66%; Transformer 40.94% → 68.62%; field names & structure alone reached 15.88% | Request-level aggregation helps, but invites structural shortcuts |
| 2. Can attention span across fields? | Single-window requests: per-field 75.56%, cross-field 63.60%, masking `Host` dropped it to 55.48% | Cross-field attention memorized background context. **Encode per field from now on** |
| 3. 10 training tricks | Only random field-name dropout held up: overall +0.14 to +1.66 pp, unseen sources +0.47 to +3.58 pp; changing loss, weighting, longer training, or fine-tuning did not help | Blocking context shortcuts beats tweaking loss functions |
| 4. Why did richer models lose to Student? (23 encoding variants) | Shrinking Student's n-gram table to 256 buckets dropped 35.69 pp; exposing the preceding 1–3 bytes to Transformer with zero extra parameters gained +13.36 [2.61, 23.03] | **Attack detection relies on adjacent-byte combinations**, which vanilla Transformer learns poorly |
| 5. Student triage + Transformer re-check | External Shell attacks: 0.5% tier 74.16% → 77.53%, but 0.1% tier fell 69.66% → 59.55%; all 25 cascade misses were never escalated by Student | **Do not put a weaker model as the sole gatekeeper** |

![Shell pilot experiments: shrinking the n-gram table, adding local byte context, and cross-field vs. per-field attention](assets/overview/04-shell-lessons.svg)

**How to read it:** On the left, stripping adjacent-byte info costs Student 36 points, while giving it to Transformer gains 11–13 points; simply widening or training longer crosses zero and stays inconclusive. On the right, letting attention look across fields hurts performance, and masking `Host` drops it further — proving it leaned on request background. Those two findings shaped our later Transformer: n-gram table embeddings, a leading convolution layer, and per-field encoding.

**What held up later — and what did not:**

- **Held up**: adjacent-byte combinations. Feeding hashed n-grams and starting Transformer with a convolutional layer came straight from this.
- **Did not hold up**: whole-request aggregation. On the formal 13-class exam, half to all of its gains came from recognizing request provenance (see [Section 4](#4-student-the-bottleneck-was-not-the-model) and [Section 5](#5-cnn-copy-the-feeding-recipe-first-then-find-its-own-strengths)).
- **Did not hold up**: auxiliary syntax labels. Unproven on both CNN and Transformer.

Thus **small-scale pilots are great for finding directions and pruning dead ends, not for drawing final conclusions** — with 1 seed, intervals were often over 10 percentage points wide. Full numbers live in [Data: Early Pilots](data/shell.md).

## 3. Locking the rules before walking each path

**Why we stopped to lock rules.** Doing well on Shell does not guarantee doing well across 13 classes, and testing dozens of variants invites cherry-picking noise. We also clarified the primary goal: **standalone attack detection**, not merely catching leftovers missed by an existing WAF.

**What we locked** (2027-01-01, before formal training began):

- **13-class macro recall**, so large classes cannot drown out rare ones — evaluated at two FPR tiers and on unseen sources.
- **Champion system**: every challenger faces only the current champion. Promotion requires 3 seeds, ≥0.3 gain, a 95% CI excluding 0, and staying within caps on long-attack miss rate, FPR, and CPU latency.
- **Split the validation pool in half**: the **selection half** guides search; the **confirmation half** is opened only once at the end of each path and never used to pick recipes.
- **Stopping rule**: stop once all planned ideas are tested and 5 consecutive recipes fail to unseat the champion.

**We amended the rules six times.** Because rule changes can alter who wins, we recorded what we had already seen before every change:

| What we had seen before amending | What changed | Why |
| --- | --- | --- |
| Starting baseline scores | Added capped score (cap 10 false alarms per unique value); allowed common benign values into training | 269 of 282 false positives were the single word `base64` |
| `a3`'s results | Count long-field FPR only when the long field itself fired | Most earlier alarms were triggered by short sibling fields |
| Whole-request trials `r1`–`r4` | Any recipe using request context must pass background-swapped evaluation; compare challengers against the champion's 3-seed mean | Half of the apparent gain came from memorizing request background; rerunning the same recipe varied by ~1 point |
| CNN wrap-up | Floor the long-field FPR cap at ≥0.03%; run leave-one-out ablation after promoting a champion | 1.25× of 0.67 false alarms is meaningless; single-seed decisions were unreliable |
| Seed 1 of `k2` and 2 siblings | Added dedicated padding exam; raised long-field FPR cap to 0.1%; allow non-regressing overall score when padding jumps dramatically | Existing long-attack test did not measure hiding short payloads in long text |
| Early round-9 runs | Dropped combined-with-WAF recall as a mandatory gate | Goal is standalone detection |

**Amendments #2 and #5 directly determined who won**: neither `a3` nor `k2` would have cleared the earlier rules. That is why every path ends with a verification pass on the untouched confirmation half rather than trusting selection scores alone.

## 4. Student: the bottleneck was not the model

**Why start here.** Simplest architecture and lowest CPU cost. When a simple model fails, it is far easier to see whether the data is at fault.

**What we saw.** Previously reported overall recall was 95.8%. Evaluated on full benign traffic with 13-class macro recall, it collapsed to 71.6%. Inspecting individual false positives showed almost every single one was the plain word `base64`: sampling just one field per benign request meant training had never seen common everyday tokens.

**What we changed.** Left the architecture untouched and changed only benign feeding: use every field, add hard benign mining, and sample proportional to the square root of request count. **Capped score jumped from 76.07 → 91.71**, +15.64 [11.83, 19.07].

**Next question: was the model too small?** Widening the network, enlarging the n-gram table, training longer, and weighted sampling yielded no reliable gain. Whole-request aggregation gained +3.55 points, shrinking to +1.73 once backgrounds were swapped. **Conclusion: this architecture is near its ceiling; benign feeding was the real bottleneck.** Details in [Student round log](rounds/student.md).

## 5. CNN: copy the feeding recipe first, then find its own strengths

**How we approached it.** First keep the CNN architecture untouched and drop in Student's benign feeding recipe to test whether the recipe transfers. **78.64 → 92.95** — surpassing Student in a single step.

**Then target CNN-specific weaknesses.** Because CNN slices inputs onto a fixed patch grid, the exact same payload shifted by a few bytes looks different; long numbers and random tokens also vary every time. Adding shape folding for long numbers plus a randomly shifted patch grid during training lifted it to **93.78**. Neither worked alone — they only clicked together.

**Two lessons:**

- Whole-request aggregation hit 96.22 — the highest score seen up to that point. Swapping request backgrounds dropped it to 94.26, just −0.003 from the background-swapped champion: **the entire gain came from recognizing request context**.
- Running leave-one-out ablation after promotion overturned two earlier choices made on seed 1 alone.

Details in [CNN round log](rounds/cnn.md).

## 6. Transformer: the biggest win came from stopping to inspect the exam

**How we approached it.** Copying benign feeding and shape folding lifted Transformer from **68.36 → 92.19**, still trailing CNN. Lacking CNN's built-in bias that adjacent bytes belong together, Transformer might simply need more training. Training for 6 epochs reached 93.36; handing local structure to a leading convolution and long-range patterns to attention reached 94.07.

**Where we got stuck.** Long-attack miss rate refused to come down. Attention is supposed to see across distance — why was it not helping? We stopped training and read the missed attacks one by one:

1. The bulk were unseen payload families — JavaScript sandbox escapes from a single project accounted for 58% of all misses. Beyond 512 bytes, miss rate barely correlated with length at all.
2. **Our "long-attack" metric was therefore not measuring what attackers actually do**: hiding a short payload inside a large block of benign content.
3. We built a dedicated padding exam specifically for that threat. The reigning champion caught only 9.6% on the worst padding type; CNN caught just 6.3%.

**What we changed.** Embedded both attacks and benign values inside long benign text during training, and raised hard benign mining to 40%. **Worst-case padding recall soared from 9.6% → 95.0%, capped score reached 94.23, and `k2` took the crown.** Training used only one padding style, yet models generalized to unseen padding styles too — proving they learned "find an attack inside long text" rather than memorizing one filler template.

Details in [Transformer round log](rounds/transformer.md).

## 7. Bringing padding data back to the other two paths

**The question.** Was padding resistance due to attention, or purely due to the data? **Giving the exact same data to CNN and Student settles it cleanly.**

| Worst-case padding recall (0.5% FPR) | Before | With padding data | Capped score |
| --- | ---: | ---: | ---: |
| Student | 1.6% | 76.5% | 91.71 → 92.00 |
| CNN | 6.3% | 91.4% | 93.78 → 93.81 |
| Transformer | 9.6% | 95.0% | 94.07 → 94.23 |

**It was the data.** Overall capped scores barely moved, yet padding detection went from nearly blind to highly effective — so all three champions were updated to their padding-trained versions. CNN adopted `k2`'s data straight out of the box; Student performed worse on `k2`'s data than on its own tuned padding mix (68.0% vs. 76.5% worst padding, though the former ran 1 seed). Because Student ignores token order, its padding ratio needs separate tuning.

![Worst-case padding recall and capped score before vs. after adding padded training samples across all three models](assets/overview/05-padding-is-data.svg)

**How to read it:** On the left, every gray bar sits below 10% across all three architectures — proving the flaw was never architectural; changing the data raises all three. On the right, before and after bars are nearly identical, showing **overall score alone would never have revealed this vulnerability**.

## 8. Distillation: trying to make Student smarter

**The motivation.** Student runs 3× faster, yet lags by ~2 points. Perhaps a stronger teacher could close the gap.

**What we saw.** On labeled data, the teacher simply echoed ground-truth labels; on newly spliced inputs, teacher supervision beat hard rules by +3.95 points, **but the spliced inputs themselves cost −3.39 points**, leaving a net tie. Without the no-teacher control on identical inputs, we would have falsely blamed the teacher. Stopped under the pre-committed rule. See [Distillation round log](rounds/distillation.md).

## 9. The teacher: fix feeding first, scale size second

**The motivation.** Re-scored on the current exam, old DeBERTa trailed Student. Since better benign feeding drove massive jumps on small models, we tried it on the large model first: **selection-half recall jumped from 82.8% / 89.9% → 97.0% / 99.2%** (0.1% / 0.5% FPR).

Then we changed only model size: `base` (2.6× parameters) gained just +0.73 [−0.82, 2.13] on average — **not proven better**, so we stayed with `xsmall`. Pairing `xsmall` with `k2`, by contrast, delivered a decisive +2.10 gain because the two models fail on different examples.

## 10. Final comparison on the untouched confirmation exam

**Why test one last time.** After evaluating 160 recipes on the selection half — and amending rules mid-flight — the winners inevitably carry some selection optimism.

**Procedure.** Student and `k2` had already opened the confirmation half at the end of their respective paths, leaving only padding-trained CNN `u1` unopened. **We locked the decision rule before looking**: select `k2` by default unless `u1` beats it on the confirmation half with a 95% CI excluding 0.

**Results.** `k2` 91.84, CNN 86.79, Student 87.31. `k2` beat CNN by +5.1 points [0.4, 11.1]. On the selection half CNN had led Student by nearly 2 points, yet on confirmation they were statistically indistinguishable (−0.5 [−4.1, 3.1]) — **proving small selection-half margins cannot be trusted blindly**. `k2` ranked first on both halves, though its lower confidence bound over CNN is just 0.4, with the edge coming mainly at the strict 0.1% FPR tier.

![Pairwise capped-score differences between the three finalists on the selection half vs. the untouched confirmation half](assets/overview/06-selection-and-confirmation.svg)

**How to read it:** Gray intervals show differences during selection; blue intervals show the untouched confirmation exam. Both blue intervals for Transformer stay strictly right of zero, confirming its lead; CNN minus Student sat clearly right of zero in gray yet crosses zero in blue. Blue intervals are wider because generalization differences carry higher variance.

## 11. Closing test: adding attention layers and heads

**Why run one more test.** Our Transformer had stayed fixed at 2 layers and 4 heads — we had not proved that deeper or wider variants fail to help. We wrote down 4 candidates and stopping rules beforehand, ran them, and stopped.

**Results.** 3 attention layers with 8 heads scored highest (+0.63), yet CPU latency hit 1.86× baseline (P50) and 2.12× (P95) — breaching the 1.5× ceiling — and long-field FPR breached its cap too. Simply averaging two ordinary `k2` checkpoints already adds +0.80. **That points to "more compute buys a tiny bump" rather than depth unlocking new representations.** Champion unchanged; training concluded. See [Doc 06 §8.1](06-transformer-path.md#81-more-attention-layers-and-heads-the-largest-variant-wins-slightly-too-slowly).

## 12. All four model families side by side

| Dimension | Student | CNN | Transformer | DeBERTa xsmall |
| --- | --- | --- | --- | --- |
| How it reads input | Counts 2–5 byte n-grams, order-agnostic | Ordered n-gram sequence, local patches | 1 conv layer for local context, 1 attention layer across window | Subword tokens, 12 attention layers |
| Parameters | ~4.22M | ~2.34M | ~2.27M | ~70.84M |
| Initialization | From scratch | From scratch | From scratch, pretrained first on benign traffic | Microsoft-pretrained, fine-tuned by us |
| Search effort | 38 recipes, 56 runs | 64 recipes, 102 runs | 52 recipes, 104 runs | 2 sizes × 1 seed each; plus 6 distillation runs |
| Capped score: baseline → final | 76.07 → 92.00 | 78.64 → 93.81 | 68.36 → 94.23 | Different eval protocol; not directly comparable |
| Biggest single jump | Benign feeding (+15.6) | Same (+14.3) | Same (+22.8) | Benign feeding (+14 & +9 pp on selection) |
| Model-specific wins | Separate padding-ratio tuning | Shape folding + shifted patch grid | 6 epochs, leading conv, 40% hard mining | Ensembling with `k2` |
| Tried and unhelpful | Widening, weighted sampling, longer training | Raw bytes, longer training, syntax labels | Raw bytes, larger window, adding only layers or only heads | Scaling up to `base` |
| CPU P50 / P95 (ms) | **0.86 / 3.45** | 2.77 / 12.12 | 2.87 / 11.89 | ~235 / 1,302 (older run, separate harness) |
| Role | When CPU budget is tight | Backup | **Primary choice** | Offline teacher only |

**Which attack classes remain hardest:**

![Per-class recall of the three final models across all 13 attack classes on unseen sources](assets/overview/08-classes.svg)

**How to read it:** Ordered left to right from hardest to easiest; lighter shading means more misses. **Deserialization and NoSQL rank bottom two across all three models**, likely for different reasons. On the same unseen-source group, even the DeBERTa teacher catches only 73.3% of deserialization (`k2` 71.3%), pointing toward a data limitation; on NoSQL the teacher reaches 91.1% (`k2` 78.4%), meaning small models still have headroom (see [Doc 07 §5.3](07-distillation-and-teacher.md#53-where-it-stays-weak)). Transformer leads on 12 of 13 classes and ties Student on XPath.

## 13. Looking back: which steps mattered most

1. **Reading false positives one by one** ([Section 4](#4-student-the-bottleneck-was-not-the-model)): spotted a single repeated word and unlocked the largest jump of the entire project.
2. **Background-swapped evaluation** ([Section 4](#4-student-the-bottleneck-was-not-the-model), [Section 5](#5-cnn-copy-the-feeding-recipe-first-then-find-its-own-strengths)): blocked what looked like our highest-scoring model once it proved to be memorizing request context.
3. **Pausing training to audit the exam** ([Section 6](#6-transformer-the-biggest-win-came-from-stopping-to-inspect-the-exam)): revealed that our test missed a realistic evasion vector, leading directly to padding defense.
4. **Single-variable controls** ([Section 7](#7-bringing-padding-data-back-to-the-other-two-paths), [Section 8](#8-distillation-trying-to-make-student-smarter)): separated data credit from model credit, and separated harmful inputs from teacher value.
5. **Holding back an untouched confirmation exam** ([Section 10](#10-final-comparison-on-the-untouched-confirmation-exam)): kept our final decision grounded in independent evidence even after 160 recipes and six rule updates.

**Not one of those five steps was changing a neural architecture.** What they share is discipline: whenever numbers look suspicious, stop, understand what the metric is actually measuring, and decide what to train next only after you know.

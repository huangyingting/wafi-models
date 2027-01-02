# Round-by-Round Log: Student — How Every Round Was Decided

**English** · [中文](../zh/rounds/student.md)

> [Docs Home](../README.md) · [Training Playbook](../01-training-playbook.md) · [Model Training Journey](../02-how-we-got-here.md) · [Data Journey](../03-data-journey.md) · [Terms & Scoring](../00-terms-and-scoring.md)

[Doc 04](../04-student-path.md) is organized by theme; this log runs chronologically: **what we saw each round, what we hypothesized, what we tried, what the numbers showed, and why we took the next step.**

- "vs. champion then" in the tables is the capped-score delta across shared seeds only; brackets show 95% confidence intervals — **if the interval includes 0, we cannot call it better.** Bold rows are recipes that served as champion.
- **1-seed runs are for screening only**; their apparent gains tend to be inflated.
- Long-attack miss rate and long-field FPR are measured at the 0.5% FPR budget. The selection half has only 58 long attacks (1 attack = 1.7 percentage points), so always read it alongside "unseen sources" (271 attacks).
- Complete metrics for every run — per seed, 13-class recall, 0.1% budget, and training time — are in the [Student Data Tables](../data/student.md).

```mermaid
flowchart TD
    S["Baseline s0: 76.07<br/>almost all FPs from a single word"] --> A["Round A: change benign feeding<br/>a3 promoted: 91.71"]
    A --> N["Re-run a3 unchanged<br/>same seed varies by ~0.4–0.7 pts"]
    N --> B["Round B: four single changes<br/>Rounds C, D, E: combine winners, trim CPU"]
    B --> F["Round F: scale up model<br/>no gain; capacity is not the bottleneck"]
    F --> R["Rounds R, G: whole-request scoring<br/>half the gain came from recognizing request origin"]
    R --> H["Round H: window, LR, loss<br/>no gain; stop"]
    H --> T["Transformer path exposes padding bypass<br/>Round T: add padded samples, t2 promoted: 92.00"]
    T --> U["Round U: switch to Transformer's data<br/>no gain; t2 stays champion"]
```

## 1. Baseline: figuring out why the score was low

**What we saw.** Previously reported overall recall was 95.8%. Re-scored against all 60,992 benign requests in the selection half, it dropped to 92.5%, 13-class macro recall fell to 71.6%, and the overall score was 57.59.

**How we diagnosed it.** Three steps:

1. Listed every false-positive request, found the triggering field, and aggregated counts by value. Out of 282 false positives, 269 came from a single word: `base64`; the rest included strings like `127.0.0.1:8888` and `10.0.0`.
2. Recomputed scores while varying "max false positives counted per unique value" to measure how heavily a handful of values skewed the metric:

   | Max FPs counted per unique value | 1 | 3 | 10 | 30 | 100 | Uncapped |
   |---|---:|---:|---:|---:|---:|---:|
   | Overall score | 83.79 | 80.67 | 76.07 | 70.03 | 65.47 | **57.59** |
   | Actual FPR at 0.5% budget | 5.79% | 3.59% | 2.19% | 1.23% | 0.74% | 0.47% |

3. Checked the training set to see why those words were never learned. Two reasons: the old rule excluded every benign value that appeared in the validation set, and training sampled only one field per benign request.

**What we thought.** The model could already recognize attacks; it was losing on a few common words. So we **changed benign sampling first without touching the model**, and adopted the cap-10 capped score to compare recipes without a single word deciding the outcome.

**Data rule fixed first.** Benign values sent by at least 3 training sites were allowed back into training, restoring 20,521 values. Retraining the identical recipe raised the overall score from 52.97 to 57.59. That +4.6-point jump came from the data rule, not model progress.

## 2. Round A: how to feed benign samples

**Idea.** Since common words had never been seen, expose all fields from benign requests, then oversample the benign values the current model most often flags.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `a1_all_benign` | All fields from benign requests, 600K/epoch | 1 | 74.96 | 86.54 | +9.94 [8.41, 13.98] | 22.4 / 60.9% | 0.000% | Not tested |
| `a2_hard` | `a1` + 20%/epoch hard benigns (highest-scoring benign values) | 2 | 79.41 | 90.68 | +14.68 [10.98, 18.03] | 12.1 / 61.6% | 0.016% | Not tested |
| `a5_hard40` | `a2`, raise hard benigns to 40% | 1 | 79.65 | 90.70 | +14.09 [11.03, 18.06] | 19.0 / 57.9% | 0.011% | Not tested |
| `a4_augment` | `a2` + rewritten/augmented samples | 1 | 81.15 | 91.37 | +14.77 [11.14, 19.10] | 8.6 / 62.0% | 0.034% | Not tested |
| **`a3_freq`** | `a2` + sample benign values proportional to √(request count) | 3 | 89.68 | 91.71 | +15.64 [11.83, 19.07] | 9.2 / 50.2% | 0.026% | 1.6% |
| `a6_freq_augment` | `a3` + rewritten/augmented samples | 1 | 89.52 | 91.06 | +0.10 [−1.73, 2.02] | 8.6 / 53.1% | 0.134% | 80.2% |
| `a7_freq1` | `a3`, sample proportional to raw request count | 1 | 88.31 | 90.84 | −0.12 [−1.63, 0.99] | 8.6 / 53.9% | 0.034% | Not tested |
| `a8_freq_case` | `a3` + preserve letter case | 1 | 88.13 | 90.34 | −0.62 [−1.90, 0.49] | 10.3 / 57.6% | 0.050% | Not tested |

**Step-by-step decisions:**

- `a1` jumped ~10 points immediately — **right direction**. Yet long-attack miss rate barely budged (baseline 24.7%, `a1` 22.4%).
- `a2` added hard benign mining: seed 1 capped score climbed another ~4 points and long-attack miss rate dropped to 12.1%. Hard benigns helped, so we tested double the ratio (`a5`): capped score stayed flat while long-attack miss rate bounced back to 19.0% — **20% was enough.**
- At this point the overall score was stuck around ~80 while the capped score was already above 90. **A gap that wide meant a few high-frequency benign values were still triggering FPs.** The FPR budget counts requests, yet training weighted every unique value equally. So `a3` weighted sampling probability by √(requests carrying that value): the overall score leaped to 89.68 and the capped score reached 91.71, closing the gap.
- Why square root instead of linear counts? `a7` tested raw request counts and performed no better — likely because a few values crowded out the tail of benign traffic (not verified separately).
- Neither `a6` (augmented samples) nor `a8` (preserving case) improved scores, and `a6` pushed long-field FPR from 0.026% to 0.134%.

**Conclusion: `a3` promoted**, beating the baseline by +15.64 [11.83, 19.07]. At promotion, long benign requests showed more false positives than the baseline. Inspecting them line by line showed nearly all were triggered by short fields sitting alongside a long field — e.g., a single 23-byte config path accounted for 136 requests. We therefore refined the metric to count only false positives triggered by the long field itself before finalizing promotion; see [Doc 04, Section 4](../04-student-path.md#4-how-we-evaluated).

> In hindsight: one of `a6`'s augmentations hid attacks inside long benign text. Its padding resilience was actually strong (80.2% worst case vs. 1.6% for `a3`). **Because we had no padding test at the time, we never saw that benefit** until Round T. Without a test for a property, you cannot see what you are throwing away.

## 3. Re-running once: how big a gap actually counts

We re-ran `a3` verbatim with the exact same recipe and seed:

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `a3_again` | Exact rerun of `a3` to measure noise | 1 | 87.58 | 90.61 | −0.35 [−1.19, 0.44] | 8.6 / 53.9% | 0.017% |

Overall score moved from 88.29 to 87.58 and capped score from 90.96 to 90.61 — GPU training is not bit-exact. Variance across seeds was even wider: 90.96 / 92.38 / 91.78.

**Rule established from this:** gaps under 1 point on a single seed do not count — especially because the champion's seed 1 happened to be on the weak side, inflating single-seed "gains." From here on, all 3 seeds were required to promote a new champion.

## 4. Round B: four single-change trials

| Recipe | Why we wanted to try it |
|---|---|
| `b1` Train 6 epochs | Training loss was still falling at the end of epoch 3 |
| `b2` Oversample rare classes | The overall score is a 13-class macro average, and rare classes dragged it down |
| `b3` Fold long numbers and random strings | IDs and random tokens differ across unseen sources; stop the model from memorizing them |
| `b4` Also score decoded views | Some attacks are encoded and invisible in the raw string |

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `b1_epochs6` | `a3`, train 6 epochs | 1 | 88.83 | 91.86 | +0.89 [−1.35, 2.09] | 8.6 / 53.9% | 0.022% |
| `b2_weak_classes` | `a3` + oversample rare classes up to 8× | 1 | 89.33 | 91.58 | +0.62 [−0.64, 1.47] | 6.9 / 49.8% | 0.006% |
| `b3_shape` | `a3` + fold long numbers and random strings | 1 | 89.54 | 91.32 | +0.36 [−0.98, 1.84] | 6.9 / 52.0% | 0.050% |
| `b4_views` | `a3` + also score decoded views | 1 | 89.94 | 92.12 | +1.15 [−0.10, 2.25] | 5.2 / 50.9% | 0.011% |

**Decision:** Each nudged the score up slightly, but every CI crossed 0, so none stood on its own. `b2` and `b4` gave the lowest long-attack miss rates and do not conflict, so we combined them first.

## 5. Rounds C, D, and E: combining candidates and cutting CPU

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `c1_views_weak` | `b2` + `b4` | 3 | 89.80 | 92.03 | +0.32 [−0.47, 0.96] | 4.0 / 47.5% | 0.017% |
| `c2_views_weak_long` | `c1` + train 6 epochs | 1 | 90.35 | 92.00 | +1.03 [−0.52, 2.81] | 3.4 / 48.7% | 0.022% |
| `c3_all` | `c2` + shape folding | 1 | 92.23 | 93.59 | +2.62 [1.05, 4.01] | 3.4 / 47.6% | 0.045% |
| `d1_shape_diff` | Lower-CPU `c3`: score only folded n-grams that changed, window overlap 64 | 3 | 90.22 | 92.93 | +1.22 [0.16, 2.35] | 4.6 / 43.9% | 0.028% |
| `d2_shape_diff_3ep` | `d1`, 3 epochs only | 3 | 90.64 | 92.42 | +0.71 [−0.14, 1.66] | 4.6 / 47.0% | 0.017% |
| `e1_base` | `c1`, window overlap 64 | 3 | 89.44 | 91.62 | −0.09 [−0.99, 0.71] | 5.2 / 49.4% | 0.030% |
| `e2_ema` | `e1` + weight averaging (EMA) | 1 | 89.25 | 91.75 | +0.79 [−0.92, 1.86] | 3.4 / 53.5% | 0.017% |
| `e3_drop2` | `e1`, n-gram dropout 40% → 20% | 1 | 88.50 | 91.18 | +0.22 [−1.99, 1.55] | 3.4 / 50.6% | 0.039% |

- **`c1` was a cautionary lesson.** On seed 1 it led by +1.31 with a CI excluding 0 and looked like a clear win; across all three seeds the deltas were +1.31 / −0.98 / +0.63, averaging just +0.32.
- **`c3` achieved Student's highest per-field score prior to Round T**, but its CPU P95 was 3.7× the baseline against a 1.5× cap. Could we trim compute? Most n-grams do not change under shape folding, so we only scored the changed ones and reduced window overlap: that became `d1`.
- **`d1` still beat the champion across all 3 seeds** (+1.22 [0.16, 2.35]) — the only reliable score gain on this path. Yet its P95 remained 2.5× baseline and its 0.1% long-field FPR slightly exceeded limits. Cutting back to 3 epochs (`d2`) did not change CPU and made the gain inconclusive. **So we dropped shape folding on Student** — it was simply too expensive for this architecture.
- **`e1` brought `c1`'s CPU down to 1.46×**, tying `a3`. It was built not to win, but to serve as a shared base for Rounds E, F, and G. Training tweaks (`e2`, `e3`) on top of `e1` did not help.

> Shape folding later proved both effective and well within CPU budget on CNN — see the [CNN Round-by-Round Log](cnn.md). **The same technique can be too costly for one architecture and fit comfortably in another.**

## 6. Round F: is the model too small

**Idea.** After hitting a plateau, rule out capacity limits first. We tested three orthogonal ways to scale up: a larger hash table, longer n-grams, and wider layers.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `f1_buckets` | `e1`, 4× n-gram hash table | 1 | 88.99 | 91.75 | +0.79 [−1.46, 2.17] | 5.2 / 53.9% | 0.000% |
| `f2_six` | `e1`, n-grams up to 6 bytes | 1 | 89.03 | 91.54 | +0.58 [−0.36, 1.88] | 3.4 / 52.0% | 0.006% |
| `f3_wide` | `e1`, wider MLP (96 / 192) | 1 | 89.73 | 92.19 | +1.22 [−0.33, 2.40] | 3.4 / 49.8% | 0.011% |

**Decision:** All fell within noise. Even the highest (`f3`) was +1.22 on seed 1, which is only ~0.01 above its own base `e1`'s seed 1 (92.18). **The bottleneck is likely not capacity**; we stopped scaling up.

## 7. Rounds R and G: scoring the whole request together

**Idea.** Per-field scoring never sees neighboring fields. Letting the model view the entire request might reduce false positives.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `r1_request` | Whole-request scoring on `a3_again`; randomly mask 30% of field names and positions during training | 1 | 93.14 | 94.16 | +3.19 [1.80, 4.23] | 8.6 / 41.7% | 0.140% |
| `r2_move` | `r1` + transplant half of training attacks into other benign requests | 1 | 92.02 | 93.27 | +2.31 [1.35, 3.60] | 8.6 / 42.8% | 0.045% |
| `r3_blind_move` | `r2`, drop field names and positions entirely | 1 | 91.09 | 92.98 | +2.02 [0.85, 2.89] | 8.6 / 46.1% | 0.056% |
| `r4_move9` | `r2`, transplant ratio raised to 90% | 1 | 91.43 | 93.04 | +2.08 [1.06, 3.20] | 8.6 / 44.3% | 0.039% |
| `g1_request` | Whole-request scoring on `e1_base` | 3 | 91.30 | 93.07 | +1.36 [0.48, 2.24] | 3.4 / 44.8% | 0.117% |

**Be skeptical before celebrating.** `r1`'s capped score beat its base `a3_again` by +3.55 [2.23, 4.86] — the biggest jump since Round A. Yet attacks from a given source often share identical headers and parameter names, so the model might simply recognize "this request came from attack tool X." How to tell? **Transplant attack fields from held-out sources verbatim into unrelated benign requests and re-score**: the attack stays identical, only the surrounding request changes.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `r1_request_b` (swapped context) | Exact rerun of `r1` solely to add swapped-context eval | 1 | 90.86 | 92.03 | +1.07 [−0.12, 2.21] | 8.6 / 49.8% | 0.140% |
| `r2_move` (swapped context) | `r1` + transplant half of training attacks into other benign requests | 1 | 90.69 | 92.14 | +1.18 [0.24, 2.40] | 8.6 / 48.3% | 0.045% |
| `r3_blind_move` (swapped context) | `r2`, drop field names and positions entirely | 1 | 89.64 | 91.72 | +0.76 [−0.25, 1.67] | 8.6 / 51.7% | 0.056% |
| `r4_move9` (swapped context) | `r2`, transplant ratio raised to 90% | 1 | 90.50 | 92.27 | +1.31 [0.28, 2.37] | 8.6 / 47.2% | 0.039% |
| `g1_request` (swapped context) | Whole-request scoring on `e1_base` | 3 | 90.36 | 92.22 | +0.51 [−0.43, 1.42] | 3.4 / 49.1% | 0.117% |

(`r1_request_b` was an exact rerun of `r1` to capture the swapped-context control; its direct score was identical to `r1`.)

- Compared against the base model on the same swapped context, `r1` led by only +1.73 [0.67, 2.88]. **Roughly half the gain came from recognizing request context.**
- `r2`–`r4` transplanted attacks during training to discourage context shortcuts. Direct scores fell, while swapped-context scores differed from `r1` by under 0.4 points — no meaningful improvement.
- Across all 3 seeds on `e1`, `g1` beat the champion by only +0.51 [−0.43, 1.42] under swapped context, while its long-field FPR was ~4.5× `a3`'s.

**Conclusion: rejected.** Going forward, any method using field names or whole-request context must pass a swapped-context control.

## 8. Round H: wrapping up

We tested the remaining untouched training knobs one at a time:

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `h1_window` | `a3`, window 256, overlap 64 | 1 | 87.16 | 89.81 | −1.16 [−2.12, 0.34] | 6.9 / 54.2% | 0.017% |
| `h2_lr` | `a3`, half learning rate | 1 | 87.47 | 91.03 | +0.07 [−1.46, 0.63] | 8.6 / 53.1% | 0.022% |
| `h3_focal0` | `a3`, standard cross-entropy loss | 1 | 87.31 | 90.54 | −0.42 [−1.67, 0.30] | 8.6 / 50.6% | 0.006% |
| `h4_overlap` | `a3`, window overlap 64 | 1 | 89.45 | 91.93 | +0.97 [−0.50, 2.02] | 8.6 / 55.4% | 0.000% |

- `h1` aimed to dilute short attacks less inside smaller windows, but scored worse: smaller windows slice each field into more chunks, giving each chunk another chance to trigger a false positive (not verified separately).
- The rest sat within noise. `h4` lowered P95 CPU to 0.95× baseline — noted for later use.

**Stopped.** 24 consecutive recipes after `a3` failed to dethrone it, so expected return from further tuning was very low. The main remaining weakness was unseen long attacks (50.2% miss rate).

## 9. Round T: adding padded samples (from the Transformer path)

**What we saw.** The Transformer path built a new test: embed short attacks verbatim inside long ordinary content. Evaluated on `a3`, attacks that scored ~97% standalone dropped to 17.5% across the four trained padding types and just 1.6% on the worst type.

**Idea.** Leave the model untouched and replace a fraction of training samples with padded versions — applying padding to both attacks and benign values so padding never becomes an attack shortcut. Test dosage first, then hard benign mining.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `t1_pad1` | `a3` + ~3% padded samples | 1 | 90.58 | 91.67 | +0.71 [−0.75, 2.17] | 3.4 / 50.6% | 0.056% | 73.0% |
| **`t2_pad3`** | `a3` + ~9% padded samples | 3 | 90.67 | 92.00 | +0.29 [−0.44, 0.92] | 4.6 / 49.9% | 0.041% | 76.5% |
| `t3_pad3hard` | `t2`, 40% hard benigns | 1 | 90.65 | 92.09 | +1.13 [−0.27, 2.25] | 5.2 / 46.9% | 0.028% | 75.2% |

| 0.5% FPR budget | `a3` | `t1` (~3%) | **`t2` (~9%)** | `t3` (~9% + 40% hard) |
|---|---:|---:|---:|---:|
| 4 trained padding types, recall | 17.5% | 85.0% | **86.3%** | 84.5% |
| 2 unseen padding types, recall | 3.9% | 75.2% | **79.2%** | 76.9% |
| Worst of 6 padding types, recall | 1.6% | 73.0% | **76.5%** | 75.2% |
| Long repeated-character run, FPR | 33.9% | 0.3% | **0.1%** | 0.0% |

**Decision:** 3% already captured most of the gain; 9% was steadier. Raising hard benigns to 40% added no extra benefit and dipped slightly on padding. Across all 3 seeds, `t2` preserved the capped score (+0.29 [−0.44, 0.92]) and was promoted under the rule allowing promotion for large padding gains with no capped-score regression.

## 10. Round U: switching directly to Transformer's data

**Idea.** The Transformer champion `k2`'s gains came largely from its data. Would giving that exact dataset to Student help too? We ran one trial.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `u1_k2data` | Transformer `k2`'s data: ~3% spliced into same-type benign text, 40% hard benigns | 1 | 89.60 | 91.31 | −0.69 [−1.46, 0.23] | 8.6 / 51.7% | 0.022% | 68.0% |

Worst-padding recall actually dropped from 76.5% to 68.0%, and repeated-character FPR jumped from 0.1% to 42.5%. **Not promoted.** `k2`'s data uses only one padding style ("hidden in real benign text"), whereas `t2` trains on four. Transformer and CNN generalize from that single type to the other five; Student does not — likely because it sees only a bag of n-grams without sequence order (not proven separately).

## 11. Assumptions overturned in hindsight

| What we thought | What we later found | How we found out |
|---|---|---|
| Overall recall was 95.8%, close to target | 13-class macro recall was only 71.6% | Re-scored on all benign traffic |
| `c1` beat the champion by 1.3 points | Only +0.32 — effectively a tie | Ran seeds 2 and 3 |
| Whole-request model gained +3.55 capped score | Only +1.73 under swapped context; ~half came from source identity | Re-tested with swapped request context |
| `a3` had squeezed out all of Student's potential | Short attacks hidden in long content bypassed almost completely | Built a new test we didn't have before |

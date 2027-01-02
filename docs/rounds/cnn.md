# Round-by-Round Log: CNN — How Every Round Was Decided

**English** · [中文](../zh/rounds/cnn.md)

> [Docs Home](../README.md) · [Training Playbook](../01-training-playbook.md) · [Model Training Journey](../02-how-we-got-here.md) · [Data Journey](../03-data-journey.md) · [Terms & Scoring](../00-terms-and-scoring.md)

[Doc 05](../05-cnn-path.md) is organized by theme; this log runs chronologically: **what we saw each round, what we hypothesized, what we tried, what the numbers showed, and why we took the next step.**

- "vs. champion then" in the tables is the capped-score delta across shared seeds only; brackets show 95% confidence intervals — **if the interval includes 0, we cannot call it better.** Bold rows are recipes that served as champion.
- **1-seed runs are for screening only.** Several recipes were inspected on seed 1 first and later completed to 3 seeds; tables show the completed 3-seed numbers, while the seed-1 figures seen at decision time are noted in the text.
- Long-attack miss rate and long-field FPR are measured at the 0.5% FPR budget.
- Complete metrics for every run are in the [CNN Data Tables](../data/cnn.md).

```mermaid
flowchart TD
    N0["Baseline n0: 78.64"] --> N1["Switch only to Student benign feeding<br/>n1 promoted: 92.95"]
    N1 --> C["Round C: read raw bytes<br/>underfit, 5–6 pts behind<br/>still 2–3 pts behind after fixes"]
    N1 --> G["Round G: per-patch scoring<br/>g2 ties n1, becomes next base"]
    G --> HI["Rounds H, I: single changes<br/>none sufficient alone"]
    HI --> J["Round J: combine non-conflicting pieces<br/>j2 promoted: 93.78"]
    J --> L["Rounds K–N: decoded views, CPU trims, training tweaks<br/>no reliable gain"]
    L --> P["Rounds O–R: syntax labels<br/>+0.8–0.9, but each tripped a guardrail; stop"]
    P --> Q["Round Q: ablate j2 piece by piece<br/>only shape folding and shifted grid matter"]
    Q --> S["Rounds S, U: add padded samples<br/>u1 promoted: 93.81, padding recall 6.3% to 91.4%"]
```

## 1. Step 1: leave the network untouched, switch the feeding recipe

**What we saw.** The best prior CNN scored only 78.64 (capped), with overall scores scattered widely across its three seeds from 58.0 to 68.0.

**What we thought.** Student had just shown that benign feeding alone was worth ~15 points. Changing the CNN architecture right away would confound architecture gains with feeding gains. **So we changed feeding only and left the network completely untouched.**

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| **`n0_start`** | Baseline: prior CNN, 1 field per benign request | 3 | 63.61 | 78.64 | | 47.7 / 78.1% | 0.008% |
| **`n1_feed`** | `n0` + Student `a3` benign feeding, batch size 1,024 | 3 | 90.13 | 92.95 | +14.31 [10.68, 17.51] | 5.7 / 49.6% | 0.004% |

**Decision:** Jumped +14.31 and stabilized across seeds (93.05 / 92.83 / 92.96). Yet it beat Student `a3` by only +1.24 [−0.1, 2.2] — **still not enough to claim CNN is better.** The bulk came from data; next came CNN's own strengths.

**One rule adjusted alongside this.** Originally, long-field FPR had to stay within 1.25× the champion's rate. `n1` averaged just 0.67 false positives out of 17,909 long benign requests, so a single extra false positive would veto a candidate — meaningless at that count. We updated the cap to "within 1.25× or ≤0.03%." `c1`–`c3` had already finished when we changed this, but they were eliminated on overall score anyway, so no decision changed.

## 2. Round C: letting CNN read raw bytes

**Idea.** An n-gram table only recognizes seen n-grams. CNNs excel at discovering local patterns in raw inputs, so reading raw bytes directly might catch unseen syntax. This was originally our most anticipated direction.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `c1_native` | Read raw bytes directly, 3-level hierarchy, up to 4,096 bytes | 1 | 75.26 | 86.74 | −6.32 [−17.75, −2.70] | 8.6 / 70.8% | 0.039% |
| `c2_native_fold` | `c1` + fold long numbers and random strings | 1 | 85.00 | 88.33 | −4.73 [−8.07, −2.85] | 12.1 / 74.9% | 0.017% |
| `c3_native_dense` | `c2` + require every position in an attack to score attack | 1 | 82.77 | 86.66 | −6.39 [−10.87, −2.97] | 13.8 / 81.2% | 0.117% |
| `c4_pretrained` | `c2`, pretrain on benign traffic first | 1 | 89.45 | 91.28 | −1.78 [−3.10, −0.00] | 5.2 / 67.2% | 0.022% |
| `c5_byte_long` | Smaller `c2`, train 8 epochs | 1 | 87.19 | 90.01 | −3.05 [−5.66, −0.70] | 5.2 / 65.7% | 0.045% |

**Decision: far behind — why?** Comparing training loss: by epoch 3 the byte model was still at ~0.010 vs. 0.0024 for `n1` — **it was underfitting.** We tried two remedies: pretraining on benign traffic (`c4`) and training for 8 epochs (`c5`). Both helped, yet still trailed by −1.78 and −3.05, and `c4`'s CPU hit 2.1 / 2.25× baseline. With a fixed dataset size, there was no reason to keep pushing raw bytes.

## 3. Round G: per-patch scoring

**Idea.** When a short attack sits inside a long field, mean pooling dilutes it with benign content; scoring each patch independently and taking the max avoids dilution.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `g1_local` | `n1`, score each patch and take max, drop whole-window bag | 3 | 87.85 | 90.63 | −2.32 [−3.06, −1.41] | 2.3 / 45.5% | 0.030% |
| `g3_local_whole` | `g1`, 4,096-byte window | 1 | 88.89 | 91.47 | −1.59 [−2.69, −0.06] | 1.7 / 46.1% | 0.006% |
| `g2_local_bag` | `n1` + per-patch scoring, keep whole-window bag | 3 | 90.09 | 92.53 | −0.41 [−0.98, 0.63] | 5.2 / 48.2% | 0.011% |

- On seed 1 of `g1`, long-attack miss rate fell to 1.7% / 43.9%, suggesting the intuition was right. Yet capped score dropped by >2 points: some attacks spread their clues across multiple patches, which single-patch max misses.
- `g2` restored the whole-window bag. On seed 1 it scored 93.0 (tying `n1`) while cutting unseen long-attack miss rate to 45.4% vs. `n1`'s 52.4%. **So we adopted it as the base for the next rounds.**
- In hindsight that basis was shaky: once all 3 seeds finished, `g2`'s unseen long-attack miss rate was 48.2% vs. `n1`'s 49.6% — practically identical.

## 4. Rounds H and I: single-change trials on `g2`

| Recipe | Why we wanted to try it |
|---|---|
| `h1`, `i4`, `i5` Shifted patch grid, drop positions | CNN reads 8-byte patches; randomly shifting the start offset prevents memorizing "attacks start at position X" |
| `h5` Shape folding | `user=839201` and `user=17` should look identical |
| `h3`, `i1`, `i2` Splicing | Lead from Doc 04: too few long attack examples in training |
| `h2` Add byte inputs | Keep the n-gram table and use raw bytes as a supplement |
| `h4` Upsample small sources, `h6` longer window, `i3` span masking, `i6` longer training, `i7` higher n-gram dropout | Standard techniques, tried once each |

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `h1_slide` | `g2` + shifted patch grid + drop positions | 3 | 90.72 | 92.95 | +0.00 [−0.49, 1.11] | 6.3 / 52.2% | 0.009% | Not tested |
| `i4_noplace` | `g2` + drop positions | 3 | 90.41 | 92.66 | −0.29 [−0.73, 0.79] | 5.7 / 48.1% | 0.004% | Not tested |
| `i5_slideplace` | `g2` + shifted patch grid, keep positions | 3 | 90.86 | 92.94 | −0.01 [−0.45, 1.17] | 3.4 / 49.8% | 0.013% | Not tested |
| `h5_shape` | `g2` + shape folding | 3 | 90.55 | 93.06 | +0.11 [−0.45, 1.08] | 4.0 / 47.2% | 0.011% | Not tested |
| `h3_splice` | `g2` + splice attacks into long benign text (30%) | 1 | 90.38 | 91.98 | −1.07 [−2.21, 0.55] | 0.0 / 35.4% | 0.151% | 95.6% |
| `i1_splice_even` | `g2` + splicing (40%), apply equally to benigns | 1 | 91.67 | 92.71 | −0.35 [−1.26, 1.27] | 0.0 / 33.6% | 0.095% | 94.0% |
| `i2_slide_splice` | `h1` + splicing (40%) | 1 | 91.71 | 92.90 | −0.15 [−1.01, 1.58] | 1.7 / 33.6% | 0.089% | 94.5% |
| `h2_bytes` | `h1` + 4-byte-patch raw byte inputs | 1 | 89.54 | 92.44 | −0.61 [−1.91, 0.98] | 10.3 / 52.4% | 0.006% | Not tested |
| `h4_source` | `g2` + upsample small sources | 1 | 90.00 | 92.64 | −0.41 [−1.62, 0.93] | 5.2 / 50.6% | 0.006% | Not tested |
| `h6_whole` | `g2`, 4,096-byte window | 1 | 89.68 | 92.80 | −0.26 [−1.46, 0.83] | 5.2 / 43.2% | 0.000% | Not tested |
| `i3_holes` | `g2` + randomly mask contiguous spans (15%) | 1 | 91.14 | 92.97 | −0.08 [−0.65, 1.18] | 5.2 / 45.4% | 0.006% | Not tested |
| `i6_epochs` | `g2`, train 5 epochs | 1 | 90.33 | 92.64 | −0.41 [−1.91, 0.62] | 5.2 / 47.2% | 0.006% | Not tested |
| `i7_drop` | `g2`, n-gram dropout 25% → 40% | 1 | 88.17 | 91.27 | −1.78 [−2.64, −0.25] | 6.9 / 58.3% | 0.000% | Not tested |

**Decision:**

- **None proved better than `n1`**: every CI either included 0 or was negative. Had we followed "discard anything that fails solo," the path would have ended right here.
- **Splicing confirmed the long-attack lead**: selection long-attack miss dropped to 0%, and unseen sources fell from 45.4% (`g2` seed 1) to 35.4%. However, long-field FPR jumped to 0.151%. Suspecting the model used splice seams as an attack cue, `i1` spliced benign values identically — FPR fell to 0.095%, **confirming part of the hypothesis, yet still above the 0.03% cap.**

## 5. Round J: combining non-conflicting changes

**Idea.** Shape folding normalizes content substitutions; shifted patch grid normalizes position offsets. They address orthogonal invariances, so perhaps neither showed up alone while the other remained unfixed. We combined them, then tested adding splicing and decoded views separately.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`j2_shape_slide`** | `g2` + shape folding + shifted patch grid + drop positions | 3 | 91.79 | 93.78 | +0.83 [0.32, 2.21] | 4.0 / 45.3% | 0.013% | 6.3% |
| `j1_all` | `j2` + splicing (40%) + oversample long values | 1 | 92.41 | 93.81 | +0.76 [−0.33, 2.01] | 1.7 / 32.1% | 0.101% | Not tested |
| `j3_all_holes` | `j1`, splicing lowered to 20%, add span masking | 1 | 93.00 | 93.72 | +0.67 [0.06, 2.21] | 0.0 / 29.5% | 0.123% | Not tested |
| `j4_views` | `j2` + decoded views (cap 2,048), 2,048-byte window | 3 | 92.54 | 94.36 | +1.42 [0.66, 2.73] | 3.4 / 47.4% | 0.019% | Not tested |

- **`j2` hit 94.37 on seed 1 and stayed ahead across all 3 seeds** (+0.83 [0.32, 2.21]), beating Student by +2.07 [1.24, 3.30]. **This was the first CNN reliably beating Student**, and it became champion.
- `j1` and `j3` with splicing achieved the lowest long-attack miss rates, but pushed long-field FPR to 0.10%–0.12%, over cap.
- `j4` added decoded views and beat `j2` by another +0.58 [−0.01, 1.04] — **barely shy of significance** — with CPU P95 at 1.52× baseline (just over cap). Worth trying to cut its CPU cost.

## 6. Rounds K, L, M, and N: tightening around `j2` and `j4`

First direct tweaks on `j2`, then CPU reductions on `j4`:

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `k1_pretrained` | `j2`, pretrain on benign traffic first | 1 | 90.33 | 93.33 | −1.03 [−2.25, 0.24] | 1.7 / 48.7% | 0.006% | Not tested |
| `k2_bytes` | `j2` + 4-byte-patch raw byte inputs | 1 | 91.34 | 92.74 | −1.63 [−2.75, −0.31] | 5.2 / 46.1% | 0.034% | Not tested |
| `l1_w80` | `j4`, width 96 → 80 | 1 | 93.73 | 94.37 | −0.00 [−0.55, 0.66] | 1.7 / 39.1% | 0.095% | Not tested |
| `l2_w80_diff` | `l1`, skip unchanged folded n-grams | 1 | 92.61 | 93.74 | −0.63 [−1.40, 0.19] | 0.0 / 39.1% | 0.028% | Not tested |
| `l3_limit1024` | `j4`, cap decoded views at 1,024 bytes | 1 | 91.42 | 94.31 | −0.06 [−0.89, 0.94] | 3.4 / 43.2% | 0.011% | Not tested |
| `m3_w64l4` | `j4`, width 64, 4 layers | 1 | 91.53 | 94.21 | −0.16 [−0.76, 0.66] | 3.4 / 39.1% | 0.000% | Not tested |
| `l4_w80_splice` | `l1` + splicing (15%) | 1 | 92.64 | 93.54 | −0.83 [−1.49, 0.32] | 0.0 / 31.4% | 0.101% | 89.3% |
| `l5_w80_holes` | `l1` + span masking | 1 | 92.86 | 93.77 | −0.60 [−1.41, 0.42] | 3.4 / 39.9% | 0.006% | Not tested |
| `l6_w80_class` | `l1` + oversample rare classes | 1 | 91.24 | 93.27 | −1.10 [−2.02, 0.06] | 3.4 / 48.0% | 0.045% | Not tested |
| `m4_case` | `l1` + preserve letter case | 1 | 93.08 | 94.08 | −0.29 [−0.90, 0.39] | 1.7 / 38.7% | 0.050% | Not tested |

- **Pretraining (`k1`), raw bytes (`k2_bytes`), and rare-class oversampling (`l6`) all scored lower** — dropped.
- **CPU trims**: narrowing width (`l1`), 4 narrower layers (`m3`), and capping decoded views at 1,024 bytes (`l3`) all matched `j2` in score while sitting 0.6–0.7 below same-seed `j4`. `l3` brought CPU down to 1.29 / 1.41× with 0.011% long-field FPR — **within budget, kept as the base for the next round.** `l1` matched the score but jumped to 0.095% long-field FPR, so we dropped it.

Next, one last attempt to suppress long-field FPR: supervise patches >64 bytes away from an attack to explicitly score benign.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `m2_spot` | `l1` + patches far from attack must score benign | 1 | 92.40 | 93.75 | −0.62 [−1.10, 0.35] | 0.0 / 37.6% | 0.056% |
| `m1_spot_splice` | `m2` + splicing (40%) | 1 | 92.27 | 93.47 | −0.90 [−1.78, −0.24] | 1.7 / 32.1% | 0.084% |

**FPR dipped slightly, still over twice the 0.03% cap. Inspecting the false positives one by one** revealed mostly source code and security advisories literally quoting attack payloads. Looking at the field value alone cannot distinguish "discussing an attack" from "sending an attack." **No model tweak can solve that**, so we set long-field FPR aside for now.

Finally, we tested standard training-schedule knobs once each:

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `n1_ema` | `j4` + weight averaging (EMA) | 1 | 91.56 | 94.17 | −0.20 [−0.65, 0.60] | 3.4 / 43.2% | 0.006% |
| `n2_lr` | `j4`, 2× learning rate | 1 | 93.28 | 94.58 | +0.21 [−0.63, 1.27] | 1.7 / 42.8% | 0.034% |
| `n3_epochs` | `j4`, 5 epochs | 1 | 92.46 | 94.38 | +0.01 [−0.87, 0.90] | 3.4 / 39.1% | 0.006% |
| `n4_aux` | `j4`, class-loss weight 0.3 → 1 | 1 | 92.53 | 94.44 | +0.07 [−1.11, 0.96] | 0.0 / 45.4% | 0.022% |

All stayed within 0.3 points of `j2` and below same-seed `j4` (94.93). The training recipe was not the bottleneck.

## 7. Rounds O, P, and R: teaching syntax on the side

**Idea.** WaFi's semantic engine can label offline whether a string contains valid SQL or Shell syntax. Adding that as an auxiliary training target forces the model to learn structure — and is discarded at inference for zero CPU cost.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `o1_syntax` | `j4` + syntax labels, weight 0.3 | 1 | 93.26 | 94.48 | +0.11 [−0.45, 0.80] | 1.7 / 44.3% | 0.017% | Not tested |
| `o2_syntax1` | `j4` + syntax labels, weight 1 | 1 | 93.91 | 94.79 | +0.42 [−0.08, 1.10] | 1.7 / 42.8% | 0.039% | Not tested |
| `p4_j2_syntax` | `j2` + syntax labels, no decoded views | 1 | 93.46 | 94.31 | −0.06 [−1.13, 0.50] | 1.7 / 48.0% | 0.028% | Not tested |
| `p1_syntax` | `l3` + syntax labels, weight 1 | 3 | 93.23 | 94.61 | +0.83 [0.16, 1.36] | 2.9 / 41.1% | 0.019% | Not tested |
| `p2_syntax_lr` | `p1`, 2× learning rate | 1 | 93.34 | 94.60 | +0.23 [−0.90, 1.03] | 1.7 / 42.1% | 0.067% | Not tested |
| `p3_syntax2` | `p1`, syntax-label weight 2 | 3 | 93.18 | 94.70 | +0.92 [0.08, 1.57] | 4.0 / 43.4% | 0.015% | Not tested |
| `r1_holes` | `p1` + span masking | 1 | 93.97 | 94.66 | +0.29 [−0.34, 1.00] | 5.2 / 43.2% | 0.011% | Not tested |
| `r2_w80` | `p1`, width 96 → 80 | 1 | 93.34 | 94.96 | +0.59 [−0.20, 1.15] | 5.2 / 46.5% | 0.006% | Not tested |
| `r3_splice` | `p1` + splicing (15%) | 1 | 93.42 | 94.47 | +0.10 [−0.63, 0.91] | 0.0 / 34.3% | 0.173% | 90.3% |
| `r4_epochs` | `p1`, 5 epochs | 3 | 93.57 | 94.63 | +0.85 [−0.17, 1.62] | 0.6 / 40.2% | 0.022% | Not tested |

- `o1` and `o2` ran on `j4`; the higher weight scored better, yet same-seed `j4` was already at 94.93, so there was actually no gain (the remark "slightly better than `j4`" in experiment log 2 does not hold). Since `j4` exceeded the CPU cap anyway, we moved syntax labels onto the lower-CPU `l3`, yielding `p1`. **We declared `p1` a formal candidate before seeing its 3-seed results.**
- `p1` beat `j2` by +0.83 [0.16, 1.36] — **passing the score bar.** Yet at the 0.1% FPR budget its long-attack miss rate was 7.5% vs. `j2`'s 4.6% (+2.9 points against a 2-point cap), so it was **blocked**. With only 58 long attacks in the selection half, that was under 2 extra misses on average, but the rule was pre-registered and cannot be bent just because it blocks a tempting result.
- Raising the weight (`p3`) increased misses further (9.2%). Training 5 epochs (`r4`) cleared the miss guardrail, but its score CI crossed 0 (+0.85 [−0.17, 1.62]) — and it was only expanded to 3 seeds after seeing a strong seed 1, making it post-hoc selection.
- **Whether syntax labels help at all remains unclear.** Comparing seed 1 across bases, adding them gave +0.63 on `l3`, −0.06 on `j2` (`p4`), and −0.14 to −0.45 on `j4` — inconsistent signs.

**Stopped.** Every planned direction had been tried; 30 recipes after `j2` failed to dethrone it (the stopping rule was 5).

When we later opened the confirmation half, `p1` indeed missed more long attacks than `j2` (41.1% vs. 34.4% at 0.1%, 12.7% vs. 5.8% at 0.5%) — **vindicating the decision to block it.**

## 8. Round W: scoring the whole request together

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `w1_request` | Whole-request scoring on `j2` | 1 | 94.97 | 96.22 | +1.85 [1.25, 2.67] | 0.0 / 22.5% | 0.558% |
| `w1_request` (swapped context) | Whole-request scoring on `j2` | 1 | 93.11 | 94.26 | −0.11 [−0.63, 0.67] | 0.0 / 37.3% | 0.558% |

Direct scoring jumped +1.85 over same-seed `j2` — the highest number on the entire path. Remembering Student's lesson, we ran the swapped-context control immediately: against swapped-context `j2`, the delta collapsed to −0.003 [−0.54, 0.82]. **The entire gain came from recognizing request origin**, and long-field FPR ballooned to 0.558%. Rejected.

## 9. Round Q: ablating the champion one piece at a time, overturning two old conclusions

**Trigger.** While writing the retrospective, a single rerun of `j2` on the same seed shifted by 1.1 points. That made earlier seed-1 conclusions untrustworthy ("per-patch scoring helps on long fields," "all three changes are needed together"). **So we ablated `j2` one component at a time across all 3 seeds each.**

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `q1_nolocal` | `j2` without per-patch scoring | 3 | 92.18 | 93.75 | −0.03 [−0.57, 0.34] | 2.3 / 44.6% | 0.021% |
| `q2_shape_slideplace` | `j2` with position info restored | 3 | 91.64 | 93.69 | −0.09 [−0.47, 0.34] | 4.6 / 44.0% | 0.009% |
| `q3_shape_noplace` | `j2` without shifted patch grid | 3 | 90.75 | 92.98 | −0.80 [−1.55, −0.37] | 3.4 / 48.2% | 0.015% |
| `h1_slide` | `g2` + shifted patch grid + drop positions | 3 | 90.72 | 92.95 | +0.00 [−0.49, 1.11] | 6.3 / 52.2% | 0.009% |

(`h1_slide` is exactly `j2` without shape folding; the row above shows its delta vs. `n1`; relative to `j2` it is −0.83 [0.26, 1.54] lower.)

- **Removing either shifted patch grid or shape folding drops ~0.8 points**, with CIs excluding 0 — both genuinely matter.
- **Removing per-patch scoring or restoring position info leaves scores essentially unchanged.** Both had ridden along inside the champion with no measurable contribution.

**Without this ablation round, we would have passed two useless changes forward as "proven wisdom."**

## 10. Rounds S and U: adding padded samples

**What we saw.** Evaluating `j2` on the Transformer path's padding test showed worst-case recall of just 6.3% when short attacks were hidden in long content — far worse than even Student `t2` (76.5%).

**Idea.** First test dosage using the same four padding types as Student; then try "no padding in the final epoch" so the model finishes on the real traffic distribution and pulls long-field FPR back down.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `s1_pad1` | `j2` + ~3% padded samples | 3 | 92.79 | 93.72 | −0.06 [−0.84, 0.49] | 1.1 / 32.8% | 0.128% | 95.0% |
| `s2_pad3` | `j2` + ~9% padded samples | 1 | 93.00 | 93.81 | −0.56 [−1.08, 0.11] | 0.0 / 34.3% | 0.095% | 95.7% |
| `s3_pad3hard` | `s2`, 40% hard benigns | 1 | 92.01 | 93.14 | −1.22 [−1.91, −0.38] | 0.0 / 33.6% | 0.056% | 95.5% |
| `s4_pad3hardplain` | `s3`, no padding in final epoch | 3 | 92.16 | 93.52 | −0.27 [−0.85, 0.17] | 1.7 / 39.6% | 0.043% | 94.3% |
| `s5_pad3plain` | `s2`, no padding in final epoch | 1 | 93.02 | 94.16 | −0.21 [−0.98, 0.25] | 0.0 / 35.8% | 0.056% | 95.2% |
| `s6_pad1plain` | `s1`, no padding in final epoch | 1 | 92.80 | 94.02 | −0.35 [−1.00, 0.30] | 0.0 / 37.6% | 0.022% | 90.0% |

- **Padding resilience was solved immediately**, jumping to 90%–96% even on the worst type.
- Neither 3-seed run passed all guardrails: `s1` hit 0.128% long-field FPR (over the 0.1% cap); `s4` passed FPR, but its capped score averaged −0.27 below `j2`, failing the no-regression bar.
- `s5` and `s6` only ran seed 1 and were not expanded; recorded for reference.

**That same night, Transformer `k2` won promotion using only one padding type (splicing into real benign text).** We fed that exact data unchanged to `j2` for one round:

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`u1_k2data`** | `j2` + Transformer `k2`'s data: ~3% splicing, 40% hard benigns | 3 | 92.33 | 93.81 | +0.03 [−0.52, 0.54] | 1.1 / 36.0% | 0.082% | 91.4% |

Capped score held flat (+0.03 [−0.52, 0.54]), worst-padding recall soared from 6.3% to 91.4%, and long-field FPR stayed within budget at 0.082% — **promoted.** This also proved **padding resilience comes from the training data, not the Transformer architecture.** Its remaining quirk is long runs of a single repeated character: 15.8% FPR vs. 1.3% on four-type padded `s1`.

## 11. Assumptions overturned in hindsight

| What we thought | What we later found | How we found out |
|---|---|---|
| Reading raw bytes would best leverage CNN's strength | Worst results of all; underfit | Compared training loss |
| Per-patch scoring cuts long-attack miss rate | No measurable effect (48.2% vs. 49.6%) | Completed all 3 seeds |
| All three changes had to be combined to work | Only shape folding and shifted patch grid mattered | Ablated one piece at a time |
| Suppressing long-field FPR required model changes | False positives were benign articles quoting attack examples | Inspected FPs one by one |
| Whole-request model gained +1.85 points | −0.003 under swapped context; zero real gain | Re-tested with swapped request context |
| `j2` was already solid | Over 90% bypass on the worst padding type | Built a new padding test |

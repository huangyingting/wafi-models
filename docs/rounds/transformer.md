# Round-by-Round Log: Transformer — How Every Round Was Decided

**English** · [中文](../zh/rounds/transformer.md)

> [Docs Home](../README.md) · [Training Playbook](../01-training-playbook.md) · [Model Training Journey](../02-how-we-got-here.md) · [Data Journey](../03-data-journey.md) · [Terms & Scoring](../00-terms-and-scoring.md)

[Doc 06](../06-transformer-path.md) is organized by theme; this log runs chronologically: **what we saw each round, what we hypothesized, what we tried, what the numbers showed, and why we took the next step.** Running from 2027-01-01 11:51 until the final results were recorded at 05:13 the next morning, interleaved with the padding follow-ups on CNN and Student.

- "vs. champion then" in the tables is the capped-score delta across shared seeds only; brackets show 95% confidence intervals — **if the interval includes 0, we cannot call it better.** Bold rows are recipes that served as champion.
- **1-seed runs are for screening only.** Several recipes were checked on seed 1 first and later expanded to 3 seeds; tables show the completed 3-seed numbers.
- Long-attack miss rate and long-field FPR are measured at the 0.5% FPR budget.
- Complete metrics for every run are in the [Transformer Data Tables](../data/transformer.md).

```mermaid
flowchart TD
    T0["Baseline t0: 68.36"] --> T3["Round 1: align feeding, shape folding, shifted grid<br/>t3 promoted: 92.19"]
    T3 --> D["Round 2: what data fits Transformer<br/>only longer training clearly helps"]
    D --> D1["Round 3: complete 3 seeds<br/>d1 promoted: 93.36"]
    D1 --> G1["Round 5: convolution before attention<br/>g1 promoted: 94.07"]
    G1 --> I["Rounds 6–7: pretraining, decoded views, LR<br/>all slightly up, none proven"]
    I --> DIAG["Stop to diagnose long-attack misses<br/>metric missed the point; build padding test"]
    DIAG --> K2["Rounds 8–9: splicing + hard benigns<br/>k2 promoted: 94.23<br/>worst padding 9.6% to 95.0%"]
    K2 --> M["Round 10: synthetic padding<br/>5 straight misses; stop"]
    M --> X["Ablate one piece at a time<br/>hard benigns lift overall; splicing fixes padding & long attacks"]
    X --> N["Round 11: more layers & heads<br/>n4 +0.63, but CPU & FPR over limit"]
```

## 1. Round 1: align first, then test how attention tracks order

**Idea.** The first two paths already proved benign feeding dominates, so we skipped re-testing each piece individually and ran all 3 seeds straight away. The question specific to Transformers is **how they represent sequence order**, so we tested relative position variants alongside raw byte inputs.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| **`t0_start`** | Baseline: prior Transformer, 1 field per benign request | 3 | 55.80 | 68.36 | | 66.1 / 83.1% | 0.002% |
| `t1_feed` | `t0` + Student benign feeding, batch size 1,024 | 3 | 87.98 | 91.14 | +22.79 [18.50, 26.70] | 4.6 / 57.2% | 0.008% |
| `t2_rope` | `t1`, replace absolute position with relative (RoPE) | 3 | 87.64 | 91.19 | +22.84 [18.58, 26.20] | 7.5 / 62.9% | 0.002% |
| **`t3_fold`** | `t2` + shape folding + shifted patch grid | 3 | 90.24 | 92.19 | +23.84 [19.32, 27.93] | 5.2 / 57.2% | 0.011% |
| `t8_bias` | `t3`, alternative relative position (distance bias) | 3 | 88.69 | 91.98 | +23.63 [19.31, 27.90] | 4.6 / 53.8% | 0.006% |
| `t7_both` | `t3`, n-gram table + raw bytes combined | 3 | 90.64 | 92.79 | +24.43 [20.45, 28.65] | 6.3 / 53.5% | 0.023% |
| `t6_cell` | `t3`, drop n-gram table, read raw bytes in 8-byte patches | 1 | 63.88 | 69.02 | −0.29 [−6.95, 5.48] | 32.8 / 88.9% | 0.006% |

Every row above compares against baseline `t0`; to read each step's contribution, compare with the row above it:

- **Benign feeding**: `t0` → `t1`, +22.79 — same story across all three paths.
- **Relative position**: `t1` → `t2` barely changed; switching to distance bias (`t8`) did not help either. **Position encoding choice did not matter.**
- **Shape folding + shifted grid**: `t2` → `t3` averaged +1.0 point. What worked on CNN worked here too; `t3` was promoted.
- **Raw bytes only** (`t6`): 69.02, right back at baseline. Per-byte variants `t4` and `t5` were so slow we killed them after ~15 minutes with no scores.
- **N-grams + bytes** (`t7`): +0.60 [−0.27, 1.58] over `t3` (inconclusive) and higher long-attack miss rate at the 0.1% budget (11.5% vs. 5.7%); not promoted.

## 2. Rounds 2–3: what data fits the Transformer

**What we saw.** Even after alignment, `t3` still lagged CNN `j2` by 1.6 points. **What we thought:** Transformers have no built-in assumption that adjacent bytes are more related and must learn locality from data, so maybe it simply had not seen enough data. We screened several ways to feed more signal, 1 seed each:

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| **`d1_long6`** | `t3`, train 6 epochs | 3 | 90.59 | 93.36 | +1.17 [0.66, 1.80] | 4.0 / 48.8% | 0.013% |
| `d2_more` | `t3`, double benign samples per epoch | 1 | 89.81 | 92.31 | +0.52 [−0.66, 1.29] | 3.4 / 56.1% | 0.000% |
| `d3_views` | `t3` + decoded views | 1 | 90.51 | 92.48 | +0.69 [−0.06, 1.41] | 8.6 / 54.2% | 0.000% |
| `d4_wide` | `t3`, 2,048-byte window | 1 | 87.61 | 91.27 | −0.52 [−1.72, 0.75] | 5.2 / 58.3% | 0.000% |
| `d6_syntax` | `t3` + syntax labels | 1 | 89.17 | 92.03 | +0.24 [−0.71, 0.78] | 5.2 / 54.6% | 0.006% |
| `d7_hosted` | `t3` + ~15% splicing | 1 | 89.44 | 91.76 | −0.03 [−2.91, 1.06] | 1.7 / 43.5% | 0.095% |

- **6 epochs (`d1`) led on seed 1 and held across all 3 seeds**: +1.17 [0.66, 1.80], promoted. Neither Student nor CNN gained reliably from longer training — this was Transformer-specific.
- Doubled benigns, wider windows, and syntax labels all failed to help.
- **Splicing (`d7`)** cut unseen long-attack miss rate from 57.6% to 43.5%, but pushed long-field FPR to 0.095% — the exact same trade-off seen on CNN; noted for later.

In parallel, we trained the byte-augmented variant longer:

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `e1_both6` | `t7`, train 6 epochs | 3 | 90.92 | 93.15 | +0.96 [0.22, 2.08] | 5.2 / 51.8% | 0.032% |
| `e2_both10` | `t7`, train 10 epochs | 1 | 90.66 | 93.50 | +1.71 [0.05, 2.90] | 1.7 / 49.8% | 0.045% |
| `e3_views6` | `e1` + decoded views | 3 | 90.14 | 93.74 | +1.55 [1.06, 2.37] | 6.9 / 50.3% | 0.030% |
| `e4_mix6` | `e1`, replace layer 1 with convolution | 3 | 91.33 | 93.41 | +1.22 [0.68, 2.17] | 4.0 / 50.7% | 0.037% |

(Like `d1`, these four are compared against `t3`.) **At equal epochs, adding bytes (`e1`, 93.15) did not beat `d1` (93.36)**, so raw bytes left the main line. Training 10 epochs (`e2`) scored 93.50 on seed 1, still short of `d1`'s 93.67. The real clue was `e4`: replacing layer 1 with cheaper convolution did not hurt the score.

## 3. Round 4: too few attacks, or not enough benign exposure

**Idea.** Longer training helped for one of two reasons: too few passes over attacks, or insufficient exposure to benign structure. We ran a clean pair to separate them: `f2` simply duplicated attack samples 2×; `f1` pretrained on benign traffic (masked-byte prediction).

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `f2_attack2` | `t3`, repeat attack samples 2× | 1 | 87.87 | 91.52 | −2.15 [−3.68, −1.21] | 5.2 / 63.5% | 0.011% |
| `f1_pre6` | `e1` + pretraining | 3 | 92.55 | 94.33 | +0.26 [−0.41, 1.11] | 2.3 / 48.5% | 0.006% |
| `f3_splice6` | `e1` + ~6% splicing | 1 | 90.04 | 92.54 | −1.13 [−1.98, −0.08] | 0.0 / 32.8% | 0.106% |

- **`f2` did not help.** Its base was 3-epoch `t3` (91.79 on the same seed); repeating attacks gave 91.52, while 6-epoch `d1` reached 93.67. **Seeing attacks twice did not substitute for doubling overall training**, so under-seeing attacks was not the cause.
- **`f1` looked promising** on seed 1, but by the time all 3 seeds finished, `g1` was already champion and `f1` beat it by only +0.26 (inconclusive).
- Lowering splicing to ~6% (`f3`) still left long-field FPR at 0.106%, above the 0.03% cap then in effect.

## 4. Round 5: convolution first, then attention

**Idea.** Local attack signatures (a quote followed by `or`) are cheapest to detect with convolution, saving attention for longer-range dependencies. We dropped raw byte inputs, replaced layer-1 attention with convolution, and tested decoded views, hard benigns, and learning rate on top of it.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`g1_mix`** | `d1`, replace layer-1 attention with convolution | 3 | 91.86 | 94.07 | +0.71 [0.15, 1.48] | 4.6 / 45.8% | 0.015% | 9.6% |
| `g2_mixviews` | `g1` + decoded views | 3 | 92.24 | 94.63 | +0.57 [−0.14, 1.02] | 5.2 / 41.2% | 0.013% | Not tested |
| `g3_hard` | `g1`, 40% hard benigns | 1 | 89.84 | 93.62 | −0.31 [−1.65, 0.61] | 3.4 / 47.6% | 0.011% | Not tested |
| `g4_lr2` | `g1`, 2× learning rate | 1 | 92.22 | 94.87 | +0.94 [−0.58, 1.65] | 3.4 / 42.8% | 0.017% | Not tested |
| `g5_drop` | `g1`, higher n-gram dropout | 1 | 90.93 | 93.97 | +0.04 [−1.28, 1.00] | 6.9 / 43.5% | 0.000% | Not tested |
| `g6_lrhalf` | `g1`, 0.5× learning rate | 1 | 92.29 | 94.17 | +0.24 [−0.85, 1.41] | 5.2 / 35.1% | 0.006% | Not tested |

- **`g1` gained +0.71 [0.15, 1.48] and became champion**, with CPU at just 1.14 / 1.16× baseline.
- `g2` (decoded views) gained +0.57 with a CI crossing 0 — mirroring CNN `j4`'s +0.58 whose CI just touched 0: **roughly half a point on both paths, unproven on both.**
- `g4` (2× LR) hit 94.87 on seed 1, queued for 3-seed validation in Round 7.
- `g3` (40% hard benigns) dipped −0.31 on seed 1 and was set aside at the time. **That conclusion was later overturned** — see [Section 9](#9-ablating-the-champion-one-piece-at-a-time).

## 5. Rounds 6–7: stacking pretraining, decoded views, and learning rate

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `h1_premix` | `g1` + pretraining | 3 | 92.90 | 94.33 | +0.26 [−0.54, 0.96] | 2.3 / 43.5% | 0.010% | 22.4% |
| `i1_lr2` | `g2`, 2× learning rate | 3 | 92.11 | 94.43 | +0.36 [−0.10, 0.81] | 5.2 / 45.0% | 0.008% | Not tested |
| `i2_pre` | `g2` + pretraining | 3 | 93.21 | 94.61 | +0.54 [−0.17, 1.39] | 5.2 / 42.6% | 0.028% | Not tested |
| `i3_splice` | `g2` + ~3% splicing | 1 | 92.68 | 93.79 | −0.13 [−1.28, 1.25] | 0.0 / 25.8% | 0.095% | 94.7% |
| `i4_prelr2` | `i2`, 2× learning rate | 1 | 92.77 | 94.77 | +0.84 [−0.18, 1.81] | 3.4 / 42.8% | 0.011% | Not tested |
| `i5_both` | `g2` + raw byte inputs | 1 | 91.76 | 93.95 | +0.02 [−1.35, 1.08] | 6.9 / 46.9% | 0.034% | Not tested |

- **Pretraining (`h1`, +0.26) and pretraining + decoded views (`i2`, +0.54) both stayed inconclusive.**
- **2× learning rate**: expanded to 3 seeds on `g2` (`i1`), it averaged 94.43 — lower than plain `g2` (94.63). **The seed-1 lead vanished**, another reminder never to decide on 1 seed.
- `i3` lowered splicing to ~3% and cut unseen long-attack miss rate to 25.8% (lowest on the entire path), yet long-field FPR stood at 0.095%, still above the cap in effect then.

(`h2`, combining pretraining with raw bytes, was stopped mid-run without scores.)

## 6. Round 8: keeping splicing's benefit while curbing false positives

**Idea.** On both CNN and Transformer, splicing cut long-attack misses every single time — and raised long-field FPR every single time. If FPR rose because the model had not seen enough long benign content, we could oversample long benign values (`k1`), double hard benign mining (`k2`), or both (`k3`).

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `k1_splicelong` | `h1` + ~3% splicing + oversample long values | 1 | 93.59 | 94.72 | +0.79 [−0.42, 1.66] | 3.4 / 32.5% | 0.073% | 93.3% |
| **`k2_splicehard`** | `g1` + pretraining + ~3% splicing + 40% hard benigns | 3 | 93.30 | 94.23 | +0.16 [−0.50, 0.92] | 1.7 / 30.8% | 0.082% | 95.0% |
| `k3_splicelonghard` | `k2` + oversample long values | 1 | 94.02 | 94.67 | +0.74 [−0.28, 1.93] | 1.7 / 36.9% | 0.140% | 94.5% |
| `k4_pre10` | `h1`, 10 epochs | 1 | 93.40 | 94.39 | +0.47 [−0.41, 1.44] | 3.4 / 41.3% | 0.017% | 11.9% |
| `k5_prelong` | `h1`, oversample long content in pretraining | 1 | 92.82 | 94.17 | +0.24 [−0.53, 1.11] | 5.2 / 46.9% | 0.006% | 21.4% |
| `j1_pre128` | `i2`, cap decoded views at 128 bytes | 3 | 92.81 | 94.15 | +0.09 [−0.66, 0.79] | 4.0 / 42.4% | 0.008% | Not tested |

(At this point only seed 1 of `k2` had run: capped score 94.38, unseen long-attack miss 28.0%, long-field FPR 0.050%.)

None brought long-field FPR under 0.03%, so under the existing rules none could be promoted. **Moreover, when matched at equal long-field FPR, the 6–9 point miss reduction seen on `i3` did not reproduce on `k1` or `k2`.** Rather than keep tuning blindly, we paused to inspect what was actually being missed.

## 7. Stopping to diagnose: what long-attack miss rate actually measures

| Question | How we checked | What we found |
|---|---|---|
| Which long attacks are missed? | Inspected one by one, grouped by content | 63 of 271 came from one project's JS sandbox-escape code (just 18 variants), accounting for 58% of misses |
| Are the labels clean? | Inspected the 12 `modsec30d` items | Several were spam emails and plain HTML with dubious labels |
| How much is missed without those two groups? | Re-scored the remaining 196 attacks | 15.6% |
| Does miss rate rise with length? | Bucketed by byte length | 35% miss at 513–700 bytes, 36% at 2,000–5,000 bytes — **past 512 bytes, length barely matters** |
| Can long filler itself drown out an attack? | **Built a new test**: 2,000 unseen short attacks (~97% recall alone), embedded in 6 long padding types | **`g1` caught only 9.6% on the worst type** |
| Does a smaller window help? | Re-scored with 128-byte windows | Long-attack miss fell to 15.6%, but long-field FPR hit 0.62%; at equal FPR, no better than 512 |
| What about a separate threshold for long fields? | Set `h1`'s long-field FPR to ~0.1% | Miss rate fell 43.5% → 31.5%, yet padded attacks still slipped through; useful only as a supplement |

**The old "long-field miss rate" conflated two distinct problems**: unseen attack syntax, and attacks drowned out by filler. The first requires new training data; the second is a trivial bypass any attacker can exploit by adding filler text. Re-scoring existing models on the new padding test:

| 3-seed average unless noted | Training setup | Worst-padding recall |
|---|---|---:|
| `g1_mix` | No splicing | 9.6% |
| `h1_premix` | + pretraining | 22.4% |
| `i3_splice` (seed 1) | + splicing | 94.7% |
| `k1_splicelong` (seed 1) | + splicing | 93.3% |
| `k2_splicehard` (seed 1) | + splicing | 95.0% |

**Pretraining helped only slightly; splicing solved it outright.** We therefore updated the promotion rules (after seeing `k2` seed 1, before seeds 2 and 3 finished): a recipe delivering a large padding gain without dropping overall score could be promoted, and the long-field FPR cap rose from 0.03% to 0.1% because padding resilience is far more valuable. **This rule change favored `k2`, so we state it explicitly here**; our verdict on the overall score did not change — it remains "not proven higher."

## 8. Rounds 9–10: how much padding, and which types

**Idea.** `k2` only trained on "hidden in real text," leaving a 14% FPR on long runs of repeated characters. We added three synthetic padding types (random words, form pairs, repeated characters), tested three ratios, and tried turning padding off for the final two epochs to pull FPR back toward real traffic.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`k2_splicehard`** | `g1` + pretraining + ~3% splicing + 40% hard benigns | 3 | 93.30 | 94.23 | +0.16 [−0.50, 0.92] | 1.7 / 30.8% | 0.082% | 95.0% |
| `l1_pad1` | `k2`, switch splicing to 4 padding types, ~3% | 1 | 93.09 | 94.22 | +0.29 [−0.66, 1.30] | 1.7 / 33.9% | 0.212% | 96.2% |
| `l2_pad3` | `k2`, 4 padding types, ~9% | 1 | 93.10 | 93.69 | −0.24 [−1.77, 0.92] | 1.7 / 27.7% | 0.179% | 96.6% |
| `l3_pad6` | `k2`, 4 padding types, ~18% | 1 | 93.69 | 94.03 | +0.11 [−1.13, 1.49] | 0.0 / 28.8% | 0.262% | 96.8% |
| `l4_pad3plain` | `l2`, no padding in last 2 epochs | 3 | 92.42 | 93.90 | −0.17 [−0.81, 0.50] | 2.9 / 39.2% | 0.048% | 95.0% |
| `m1_pad1plain2` | `l1`, no padding in last 2 epochs | 1 | 92.88 | 94.12 | −0.26 [−1.71, 0.18] | 1.7 / 39.5% | 0.011% | 94.5% |
| `m2_pad1plain1` | `l1`, no padding in last 1 epoch | 1 | 93.76 | 94.21 | −0.17 [−1.15, 0.31] | 3.4 / 30.3% | 0.128% | 95.8% |
| `m3_pad1longplain2` | `m1` + oversample long values | 1 | 91.93 | 93.49 | −0.90 [−2.31, −0.18] | 3.4 / 39.1% | 0.011% | 94.2% |

- **Synthetic padding eliminated repeated-character FPR** (13.9% → 0.3%), but drove long-field FPR to 0.18%–0.26% (over cap).
- **Dropping padding for the last two epochs restored FPR** (`l4`, `m1`), yet capped scores stayed below `k2`; dropping only the final epoch (`m2`) was not enough.
- **`k2` finished all 3 seeds: capped score +0.16 [−0.50, 0.92] (tied with `g1`), worst-padding recall 9.6% → 95.0%.** Promoted on padding resilience.
- Five consecutive runs failed to dethrone it, triggering the **stop** rule.

## 9. Ablating the champion one piece at a time

`k2` changed three things at once, so we separated their contributions:

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `x1_noinit` | `k2` without pretraining | 3 | 92.86 | 93.81 | −0.42 [−0.89, 0.02] | 0.6 / 32.7% | 0.134% | 93.9% |
| `x2_nosplice` | `k2` without splicing | 3 | 93.48 | 94.50 | +0.27 [−0.20, 0.72] | 1.7 / 44.3% | 0.024% | 45.6% |
| `x3_nohard` | `k2` with hard benigns back to 20% | 3 | 92.33 | 93.80 | −0.44 [−0.80, −0.12] | 1.7 / 34.4% | 0.093% | 94.6% |

- **40% hard benigns work**: removing it costs 0.44 points (−0.44 [−0.80, −0.12]). In Round 5, `g3` dipped −0.31 on seed 1 and we dismissed it — **single-seed noise fooled us again** (or it specifically pairs with splicing; not tested separately).
- **Splicing drives padding resilience and long-attack recall without affecting overall score**: removing it leaves capped score intact, while worst-padding recall collapses to 45.6% and unseen long-attack miss returns to 44.3%.
- **Pretraining fell just short of significance**: removing it costs 0.42 points (−0.42 [−0.89, 0.02]) and pushes long-field FPR to 0.134% (over cap). Kept.

## 10. Round 11: more attention layers and heads

**Idea.** So far we had only used 1 conv layer + 1 attention layer with 4 heads, leaving unproven whether scaling depth/heads helps. We pre-registered the rules and all 4 variants before running, and stopped as soon as they finished.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `n1_l3` | `k2`, 1 → 2 attention layers | 3 | 93.35 | 94.10 | −0.13 [−0.56, 0.22] | 1.1 / 31.6% | 0.080% | 95.2% |
| `n2_l4` | `k2`, 1 → 3 attention layers | 3 | 93.64 | 94.47 | +0.24 [−0.28, 0.74] | 1.1 / 28.5% | 0.166% | 95.3% |
| `n3_h8` | `k2`, 4 → 8 heads | 3 | 92.98 | 93.98 | −0.25 [−0.71, 0.13] | 2.3 / 31.6% | 0.104% | 94.5% |
| `n4_l4h8` | `k2`, 3 attention layers, 8 heads | 3 | 94.10 | 94.86 | +0.63 [0.13, 1.10] | 0.0 / 28.4% | 0.168% | 95.7% |

**The highest-scoring variant `n4` gained** +0.63 [0.13, 1.10] (Doc 06 Section 8.1 used 2,000 bootstrap resamples whereas this table uses 200 uniformly, causing a minor last-digit difference), but its CPU hit 1.86 / 2.12× baseline (cap 1.5×) and long-field FPR reached 0.168% (cap 0.1%) — not promoted. Deeper attention barely reduced long-attack misses either, and averaging two seeds of `k2` achieves a comparable gain. Full analysis is in [Doc 06, Section 8.1](../06-transformer-path.md#81-more-attention-layers-and-heads-the-largest-variant-wins-slightly-too-slowly) (which uses 2,000 resamples vs. 200 here, hence the slight difference in CI endpoints).

## 11. Diagnostic methods: how we investigated each question

| Question | Method | Finding |
|---|---|---|
| Did the gain come from model or data? | Keep network fixed, switch only benign feeding | 68.36 → 91.14; data dominates |
| Why did longer training help? | Repeat attacks only vs. pretrain on benigns | Repeating attacks failed; pretraining slightly higher, unproven |
| Should layer 1 be attention? | Replace layer 1 with convolution, hold all else fixed | +0.71 [0.15, 1.48], and faster on CPU |
| Why were long attacks still missed? | Inspect individually, group by source, bucket by length | Mostly unseen syntax; past 512 bytes, length barely matters |
| Can long filler drown out attacks? | Score the same short attacks standalone vs. embedded in filler | Almost all bypassed previously |
| Did it memorize one padding style or learn to locate payloads? | Train on 1 padding type, test on 5 unseen types | 95%–97% across all; genuinely learned to locate payloads |
| Is padding resilience due to attention? | Feed the exact same data to CNN | CNN also hit 91%–95%; it is the data |
| Which of the 3 changes in `k2` mattered? | Ablate one at a time across 3 seeds each | Hard benigns lift overall score; splicing drives padding & long attacks |
| Were detections accidental? | Withhold credit when benign values present in normal traffic triggered the alert | Rankings unchanged |
| Did overlap inflate results? | Exclude all evaluation benign values from both training and pretraining | Conclusions unchanged |
| Do more layers and heads help? | Scale layers, heads, and both; compare against 2-seed `k2` average | Looks like "more compute buys a small bump" |
| How much headroom is left? | Measure overlap of misses across all three architectures | 69% of `k2`'s misses are missed by all three; bottleneck is data |

## 12. Assumptions overturned in hindsight

| What we thought | What we later found | How we found out |
|---|---|---|
| Attention sees farther, so it will beat CNN on long fields | Without splicing, just as weak as CNN (45.8% vs. 45.3%) | 3-seed comparison on the same test set |
| High long-field miss rate was caused by field length | Mostly unseen syntax, plus attacks drowned out by filler | Length bucketing, manual inspection, padding test |
| 2× learning rate gained +0.94 | Zero gain once expanded to 3 seeds on `g2` | Ran remaining seeds |
| 40% hard benigns didn't help | Removing it drops 0.44 points | One-by-one ablation |
| At equal long-field FPR, splicing still cuts long-attack misses by 6–9 points | Did not reproduce on `k1` or `k2`; the reliable gain is padding resilience | Repeated on different recipes |

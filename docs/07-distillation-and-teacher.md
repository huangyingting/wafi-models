# 07. Distillation and Teacher Retrospective: Small Models Learned No More, While Better Feeding Transformed the Teacher

**English** · [中文](zh/07-distillation-and-teacher.md)

> [Docs home](README.md) · [Playbook & conclusions](01-training-playbook.md) · [Model journey](02-how-we-got-here.md) · [Data journey](03-data-journey.md) · [Terms & scoring](00-terms-and-scoring.md)
>
> For this path: [**round-by-round log**](rounds/distillation.md) (reasoning and decisions per round) · [**complete metrics**](data/distillation.md) (per seed, both FPR tiers, 13-class recall, padding, CPU, training loss)

**We tried distillation five times; none beat training without distillation, so we stopped.** Effort then shifted to improving the DeBERTa teacher itself: keeping the exact same size — the smallest tier, `deberta-v3-xsmall` — and the exact same attack samples, simply switching to the small models' benign feeding recipe lifted selection-half recall from 82.8% / 89.9% to 97.0% / 99.2% (at the 0.1% / 0.5% FPR budgets).

> **We settled on `deberta-v3-xsmall` as the teacher.** Training the 2.6× larger `deberta-v3-base` on identical data gained only 0.7 points on average, with a 95% confidence interval of [−0.8, 2.1] — not proven better. See [Section 6](#6-scaling-up-to-base-no-proven-improvement).

**What we know for certain:**

- **Teacher scores carry real signal.** On identical spliced inputs, teacher supervision beat rule-based labels by roughly 4 points.
- **That signal did not translate into a better student.** Recall and padding resistance traded off against each other; no recipe improved both at once.
- **For the teacher, data and benign feeding matter far more than size.** Switching the feeding recipe gained ~14 and ~9 percentage points on the selection half; scaling parameters by 2.6× gained only 0.7 and 0.3 percentage points.

**What remains unproven:**

- Whether Student failed to absorb the signal because Student is too simple, or because the spliced unlabeled texts were the wrong inputs. Both explanations have clues, neither was isolated and proven.
- Whether distilling from DeBERTa would work better. DeBERTa had not finished training when distillation stopped, so **we never tried it**.

For what DeBERTa is and how it was wired in, see [Appendix A](#appendix-a-what-deberta-is-and-how-we-integrated-it). Contemporaneous notes live in [wafi-models#5](https://github.com/huangyingting/wafi-models/issues/5).

---

## 1. Two assumptions overturned before starting

The original plan was "score 3.43 million unlabeled fields using the old DeBERTa as teacher." Checking both premises before starting overturned both:

| Original assumption | After verification | Impact |
| --- | --- | --- |
| 3.43 million unlabeled fields available to score | That was the pre-deduplication count. Training already uses every field from benign requests; only **6,341 truly unlabeled fields** remain | Had to synthesize unlabeled content ourselves |
| Old DeBERTa catches 80% of what Student misses | That compared against the old Student. Re-scored on the current exam, old DeBERTa is **far worse** than the current Student champion | Use an ensemble of small models as the initial teacher while retraining DeBERTa |

**Lesson: re-verify old numbers referenced in a plan against the current data and exam before starting.** This took only a few minutes and saved an entire training campaign of teaching a strong student from a weak teacher.

---

## 2. Experimental setup

**The student** used the Student architecture. Its CPU cost is one-third that of CNN and Transformer, and its score gap to them is the clearest — if distillation helps, it should show up most unmistakably here. **The control** is `t2_pad3`: identical student, identical data, no teacher.

**The teacher** averaged logits from two small-model families (3 seeds each):

| Teacher | Capped score | Characteristics |
| --- | ---: | --- |
| `k2` + `j2` (Transformer + CNN) | 95.59 | Not padding-hardened: `j2` is fooled by long benign wrappers |
| `k2` + `s1` (Transformer + padding-trained CNN) | 95.57 | Both padding-hardened |
| Control: Student `t2_pad3` | 92.00 | |

**Scored inputs** fell into two categories:

- **Labeled data**: the training set plus its padded copies. Whenever teacher and ground-truth label disagreed, the label won.
- **Spliced mixtures**: ~1.16 million strings built by slicing and splicing training examples, with no reliable ground-truth labels. They ask **"how much of an attack can be missing before it stops being an attack?"** — something binary labels cannot answer, making them ideal for a teacher.

| Spliced type | How it was built | Count | Teacher calls attack | Teacher uncertain\* |
| --- | --- | ---: | ---: | ---: |
| Attack fragment | Random 20%–90% slice of an attack | 375,501 | 80.9% | 27.0% |
| Attack fragment inside short benign | Fragment = 10%–80% of original attack | 300,000 | 54.0% | 39.4% |
| Half of two attacks spliced | Head of first attack + tail of second | 179,987 | 92.5% | 16.7% |
| Half of two benigns spliced | Same as above | 299,872 | ~0% | 0.1% |

\* Logit between −4 and 4 (roughly 2%–98% attack probability). Scored by `k2` + `j2`.

**Leakage prevention:** When evaluating on any held-out unseen-source group, the teacher must not have seen that group either. Every teacher therefore had 4 checkpoints, and each spliced string tracked which attack-source group its fragments came from. Any value appearing in the selection half or held-out sources was excluded from spliced mixtures, except common benign values already present in the training set.

---

## 3. Results of the five training runs

Each distilled student ran 1 seed; `t2_pad3` is a 3-seed mean. Padding recall and long-field FPR are reported at the 0.5% FPR budget.

| Recipe | Teacher | Capped score | vs. `t2` (95% CI) | Seen padding | Worst padding | Long-field FPR |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **`t2_pad3`, no teacher** | | **92.00** | | 86.3% | 76.5% | **0.041%** |
| `a1`: follow teacher on labeled data only | `k2`+`j2` | 91.22 | −0.78 [−1.90, 0.17] | Not tested | Not tested | 0.089% |
| `b1`: `a1` + 300k spliced texts per epoch | `k2`+`j2` | 92.83 | +0.82 [−0.58, 2.35] | 72.5% | 50.7% | 0.073% |
| `b2`: labeled data uses labels only; spliced text uses teacher only | `k2`+`j2` | 92.56 | +0.56 [−1.11, 2.07] | 75.8% | 62.3% | 0.067% |
| `b0`: control for `b2` — spliced text labeled by rule | None | 88.61 | **−3.39** [−5.35, −1.79] | 57.0% | 38.9% | 0.011% |
| `b3`: `b2` with padding-hardened teacher; 30% of spliced texts padded | `k2`+`s1` | 90.48 | −1.52 [−2.92, 0.11] | 88.5% | 82.8% | 0.162% |
| `b4`: `b3` with 2× epochs and 2× spliced text volume | `k2`+`s1` | 91.27 | −0.73 [−2.55, 0.73] | **89.8%** | **86.8%** | 0.296% |

The `b0` rule labeled any string containing any attack fragment as an attack.

![Capped-score delta versus no distillation for all six recipes, alongside worst-case padding recall and long-field FPR](assets/teacher-path/01-distillation.svg)

**How to read it:** In the left panel, the green arrow shows the teacher's contribution and the red dot shows the damage caused by spliced inputs. Because the two are roughly equal in length, every recipe combining spliced inputs with teacher supervision lands near zero — none of the six proves better. The middle and right panels expose the dilemma: the two recipes with strong padding recall (green) both breach the long-field FPR ceiling (red).

How to read the table:

- **`b2` beats `b0` by ~4 points — that is the teacher's genuine contribution.** Both see identical inputs; only the supervision differs.
- **Yet `b0` scores 3.4 points below no distillation**, proving the spliced inputs themselves hurt performance. Most of the teacher's gain goes into undoing that harm, leaving `b2` merely tied with the baseline.
- **Spliced inputs also eroded padding resistance.** Even without a teacher, `b0` dropped from 86.3% to 57.0%.
- **`b3` and `b4` restored padding resistance, but capped score dropped again** and long-field FPR blew past the 0.1% cap.

`b4` was the fifth consecutive recipe that failed to unseat the champion, triggering our pre-committed stopping rule. We did not run seeds 2 and 3 for `b1` and `b2`: their padding recall degraded sharply enough that they could not pass the gate even across 3 seeds.

---

## 4. Why it failed

**On labeled data, the teacher merely repeated the labels.** Across 1.9 million rows, the teacher disagreed with the ground-truth label on only 0.017% of attacks and 0.001% of benigns, and was uncertain on just 0.18%. When the teacher gets essentially 100% on training items, copying the teacher adds nothing over reading the labels directly. That is why `a1` did not improve.

**Spliced inputs carried real signal, but Student could not use it well.** Two clues point here:

1. Student only checks *which* byte n-grams appear, ignoring order. An attack's first half and second half mostly contain n-grams that also occur in real attacks, making boundary cases hard for a bag-of-ngrams model to separate.
2. Handing the Transformer champion's training data verbatim to Student did not help Student either, whereas it did help CNN (see [Doc 05 §15](05-cnn-path.md#15-follow-up-switching-to-transformers-data-new-champion-u1_k2data)).

Doubling training in `b4` raised capped score by 0.8 over `b3`, hinting at mild underfitting, yet it still fell short of no distillation.

**These are explanations, not proofs.** Proving Student was too weak would require running the same distillation recipe on CNN. We stopped because the stopping rule had already fired and focus had shifted to the teacher itself.

---

## 5. Teacher DeBERTa: same size, major gain from better feeding

Sections 5 and 6 are summarized in this single chart:

![Miss rates of old xsmall, Student, new xsmall, and base, alongside score gains from scaling up vs. ensembling](assets/teacher-path/02-teacher.svg)

**How to read it:** The left panel shows miss rate (lower is better). Going from old `xsmall` to new `xsmall` — identical model size, only changing benign feeding — slashes miss rate from 17.2% down to 3.0%; scaling up to `base` lowers it to 1.2% (all at the 0.1% FPR budget). In the right panel, only the interval for ensembling with `k2` stays clear of zero. **The selection half is already near ceiling, so `base` looks slightly lower there, but once unseen sources enter the score, the gain is no longer conclusive.**

### 5.1 Why the old setup failed

| Selection half, 13-class macro recall, uncapped FPR | 0.1% FPR | 0.5% FPR |
| --- | ---: | ---: |
| Old DeBERTa xsmall (2-seed mean) | 82.8% | 89.9% |
| Student `t2_pad3` | 95.0% | 97.0% |
| **New DeBERTa xsmall (1 seed)** | **97.0%** | **99.2%** |

**Both runs used the exact same data snapshot, the same 53,034 attack values, and the same model size.** The differences were:

| | Old | New |
| --- | --- | --- |
| Benign samples | 1 field sampled per request (169,045 total), fixed every epoch | Full pool of 1,852,251 fields, freshly sampling 300,000 per epoch |
| Hard benign mining & padding | None | Enabled, matching the Student champion |
| Chunk length | 512 bytes | 510 tokens with 64-token overlap |

These changes were applied together rather than ablated one by one. Given that benign feeding produced the largest jump on all three prior paths, it almost certainly drove most of the gain here as well.

Full recipe:

| Setting | Value |
| --- | --- |
| Benign sampling | Proportional to square root of request count; 20% hard benign mining from epoch 2 onward |
| Padded samples | Identical to `t2_pad3` |
| Batch size & epochs | 256, 3 epochs |
| Optimizer | AdamW, peak LR `5e-5` (0.00005), weight decay 0.01 |
| Long fields | Split into overlapping chunks, take max logit; capped at 12 chunks per value during training |

### 5.2 Compared against the small models

One full seed requires 4 models. The table below uses the 2 completed checkpoints: the full-data model and the checkpoint holding out unseen-source group 1. Consequently, **this is not the full capped score and should only be compared within this table**. Repeated benign values are capped at 10 false positives each.

| Model | Select 0.1% | Group 1 0.1% | Select 0.5% | Group 1 0.5% | Mean | Long-field FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Student `t2` (3-seed mean) | 95.9% | 80.4% | 97.9% | 86.7% | 90.22 | 0.08% |
| CNN `u1` (3-seed mean) | 96.7% | 83.8% | 98.5% | 89.0% | 91.97 | 0.17% |
| Transformer `k2` (3-seed mean) | 96.8% | 84.8% | 98.5% | 89.5% | 92.37 | 0.25% |
| DeBERTa xsmall (1 seed) | 98.1% | 83.9% | 99.3% | 92.8% | 93.53 | 0.46% |
| `k2` 3-seed ensemble | 97.8% | 85.6% | 98.7% | 90.3% | 93.09 | 0.24% |
| `k2` + `j2` ensemble (1 seed each) | 98.0% | 86.9% | 98.7% | 91.6% | 93.80 | **0.09%** |
| **`k2` + DeBERTa xsmall ensemble (1 seed each)** | **99.1%** | **89.0%** | **99.6%** | **94.9%** | **95.63** | 0.14% |

- **Alone, DeBERTa xsmall posts the highest mean**, beating `k2` by 1.2 points, but on a single seed; against `k2` seed 1 its 95% CI is [−1.1, 2.7], still inconclusive. On group 1 at 0.1% FPR, it did not beat `k2`.
- **Ensembling wins because the two models make different mistakes.** Across group 1's 5,885 attacks, DeBERTa alone caught 321, `k2` alone caught 231, and only 188 were missed by both.
- **Ensembling also cut long-field FPR from 0.46% down to 0.14%.** Their false alarms rarely fall on the same inputs.
- **Architectural diversity beats extra seeds**: two distinct models (`k2` + DeBERTa) clearly outperform three seeds of `k2`.
- **The selection half is nearly saturated** (99.3%), so future teacher comparisons must focus on unseen sources.

### 5.3 Where it stays weak

| Group 1 unseen-source recall (0.5% FPR) | DeBERTa xsmall, seed 1 | `k2`, seed 1 | `k2`, 3-seed mean |
| --- | ---: | ---: | ---: |
| NoSQL | **91.1%** | 78.1% | 78.4% |
| Path traversal | 74.7% | **88.9%** | **84.1%** |
| Deserialization | 73.3% | 74.1% | 71.3% |

`k2`'s path-traversal recall varied noticeably across seeds — 88.9%, 80.7%, and 82.8% — yet all three beat DeBERTa. The full 13-class comparison lives in [Data: Distillation §10](data/distillation.md#10-deberta-teachers).

- **Most missed path-traversal items are scanner probes** such as `/wp-config.php.a` and `/webui/.env`, almost all from a single source. They contain no attack syntax; only knowing "who would request this file" marks them malicious.
- **Long-field false positives concentrate on Base64, compressed blobs, and multi-encoded benign payloads.** The subword tokenizer shatters them into long strings of meaningless fragments.
- **The tokenizer collapses newlines and runs of spaces into a single space** across every DeBERTa-v3 size. Attacks relying on line breaks — such as CRLF injection — are inherently obscured. The small models read raw bytes and do not suffer from this, which is likely one reason the two families complement each other.

---

## 6. Scaling up to base: no proven improvement

DeBERTa-v3 comes in four sizes: `xsmall`, `small`, `base`, and `large`. The cleanest way to check whether the teacher has hit diminishing returns is to **hold everything fixed and change only model size**. We skipped `small` and jumped straight to `base` to make any gap unmistakable.

| | `xsmall` | `base` |
| --- | ---: | ---: |
| Layers, attention heads, hidden width | 12 layers, 6 heads, 384 | 12 layers, 12 heads, 768 |
| Parameters | ~71M | ~184M |
| Peak learning rate | `5e-5` (0.00005) | `3e-5` (0.00003), lowered conventionally for larger width |
| Data, benign feeding, seed | Identical | Identical |

Results under the exact same evaluation protocol as §5.2, 1 seed each:

| Model | Select 0.1% | Group 1 0.1% | Select 0.5% | Group 1 0.5% | Mean | Long-field FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeBERTa xsmall | 98.1% | 83.9% | 99.3% | 92.8% | 93.53 | **0.46%** |
| DeBERTa base | **98.9%** | **85.5%** | **99.6%** | **93.1%** | **94.26** | 1.03% |
| `k2` + xsmall ensemble | 99.1% | 89.0% | 99.6% | **94.9%** | 95.63 | **0.14%** |
| `k2` + base ensemble | **99.5%** | **89.7%** | **99.7%** | 94.4% | **95.78** | 0.30% |

| Mean-score delta | Delta | 95% CI | Conclusive? |
| --- | ---: | --- | --- |
| `base` minus `xsmall` | +0.73 | [−0.82, 2.13] | **No** |
| `k2` + `base` minus `k2` + `xsmall` | +0.15 | [−0.59, 0.96] | **No** |
| `k2` + `xsmall` minus `xsmall` alone | +2.10 | [1.01, 3.27] | Yes |

- **All four sub-metrics are slightly higher for `base`, but too close to rule out chance.** That interval does not even include seed variance — changing a single seed on the small models already moves this mean by 0.4–1.3 points.
- **When ensembled, scaling up brought no benefit.** Pairing with an architecturally different small model is far more reliable and far cheaper than scaling DeBERTa up.
- **`base`'s high long-field FPR is mostly one repeated token.** Out of 185 false-positive requests at 0.5% FPR, 120 came from two nearly identical long tokens from a single source; excluding them drops it to 0.36%, close to `xsmall`.
- **Weaknesses did not budge**: path-traversal recall stayed at 70.4% (`xsmall` 74.7%, `k2` 3-seed mean 84.1%); scaling did not fix scanner probes.

**We therefore lock `xsmall` as the standalone teacher, and pair it with `k2` when maximum accuracy is needed.** Per our pre-committed rule, since `base` failed to prove a clear win, we did not spend compute training the remaining two unseen-source groups or additional seeds.

**Does this prove `xsmall` is optimal? No.** It shows only that among options tested on this dataset, it is the best trade-off: better feeding yielded huge returns, scaling size yielded tiny ones. `small` and `large` were not tested, and DeBERTa's padding resistance was not measured.

---

## 7. Engineering lessons from training larger models

Hardware: H100 94 GB, batch size 256, ~350k rows per epoch.

| Problem | Root cause | Solution |
| --- | --- | --- |
| Runtime consistently underestimated | Counted only training, forgetting the start-of-epoch **hard-benign scoring pass over all 1.85M benign values** (`base`: ~15 min train vs. ~23 min scoring per epoch) | Estimate from actual epoch 2 wall time; epoch 1 skips hard-benign mining and underestimates by more than half |
| Scoring slower than training | Short strings padded into only 3 buckets (48, 128, 512), wasting over a quarter of FLOPs on padding | Switch scoring to 12 length buckets — ~25% faster (measured on `xsmall`: 60k values dropped from 35.7 s to 26.9 s) with identical selection-half scores; keep 3 buckets for training so microbatches stay full |
| Every startup waited on tokenization | Tokenizing millions of values took several minutes per run | Cache token IDs on disk keyed by content hash, shared across all DeBERTa sizes |
| Small batches crawled | Over-fine length bucketing left the GPU kernel-launch bound | Use only 3 buckets during training: 48, 128, 512 |
| `base` ran out of VRAM | Long-sequence batches needed ~74 GB | Trigger activation checkpointing only on steps exceeding 30,000 tokens; leave normal steps untouched |
| Co-resident jobs OOM-killed training | No memory cap on side workloads | Cap co-resident GPU memory below 20% with smaller batches, or move them to CPU |
| Multiprocess tokenization kept re-launching main | Spawned worker processes re-executed top-level script code | Guard entry point with `if __name__ == "__main__"` |
| Interrupted runs had to restart from scratch | 4 checkpoints per seed take hours | Save each checkpoint independently so rerunning the exact command resumes where it left off |

**Asking "can fewer checkpoints answer the question?" beats micro-optimizing speed.** Comparing two model sizes only required training 2 of the 4 checkpoints to reach a clear verdict.

---

## 8. Lessons learned

1. **Verify the teacher actually beats the student on the exact same exam.** Old DeBERTa was a teacher in name only — it lagged behind the student.
2. **A teacher adds zero information on items it already gets right.** Distilling on labeled training data simply repeats the ground-truth labels.
3. **Synthetic unlabeled inputs require a no-teacher control.** Without `b0`, `b2`'s tie would look like "the teacher does nothing," when in truth the inputs caused harm and the teacher repaired it.
4. **Even for large pretrained models, fix benign feeding before scaling size.** At fixed size and identical attacks, better feeding lifted selection-half recall by ~14 and ~9 pp across the two FPR budgets; keeping feeding fixed and scaling parameters 2.6× lifted it by only 0.7 and 0.3 pp.
5. **Ensemble models that fail differently.** Two models with different architectures and input representations beat three seeds of the same model.
6. **Commit to stopping rules beforehand.** `b1` and `b2` looked slightly higher on point estimates — tempting enough to keep tweaking forever without a clear rule.

---

## 9. How to reproduce

First generate the training pool and exams per [Doc 04 §13](04-student-path.md#13-final-recipe-and-how-to-reproduce), then train the small-model teachers per [Doc 05](05-cnn-path.md) and [Doc 06](06-transformer-path.md), and run:

```bash
uv run --no-sync python experiments/data/build_unlabeled_mixtures.py    # spliced inputs; pass `padded` for padded versions
uv run --no-sync python experiments/distillation/score_teacher_targets.py k2_j2 mixed transformer:k2_splicehard cnn:j2_shape_slide
uv run --no-sync python experiments/distillation/train_student_distill.py try b2_split teacher=k2_j2 copies=../distill/mixed free=300000

# Teachers
uv run --no-sync python experiments/distillation/train_deberta_teacher.py deberta_pad hard_share=0.2 augment=0.3 copies=padded even_copies=true
uv run --no-sync python experiments/distillation/train_deberta_teacher.py deberta_base base=microsoft/deberta-v3-base lr=3e-5 \
   hard_share=0.2 augment=0.3 copies=padded even_copies=true
```

Checkpoints and teacher scores are stored locally under `/data/wafi-work/distill` and excluded from git.

| File | Role |
| --- | --- |
| `experiments/data/build_unlabeled_mixtures.py` | Generates spliced mixtures |
| `experiments/distillation/score_teacher_targets.py` | Scores training, padded, and spliced data with the teacher |
| `experiments/distillation/student_distill_model.py` | Student distillation loss and sampling |
| `experiments/distillation/train_student_distill.py`, `champion.json` | Training and comparison harness; champion remains `t2_pad3` |
| `experiments/distillation/deberta_teacher_model.py`, `train_deberta_teacher.py` | DeBERTa teacher model wrapper and training CLI |

Both charts in this document are rendered by `experiments/eval/plot_overview_figures.py` strictly from committed JSON reports; see [Doc 06 Appendix D](06-transformer-path.md#appendix-d-scripts-and-result-files) for commands.

---

## 10. Open questions

- Used alone, the teacher still has high long-field FPR and misses too many path-traversal scanner probes.
- DeBERTa's padding resistance has not been tested.
- We have not tried distilling from DeBERTa into Student, nor distilling into CNN.
- If we revisit distillation later, **solve "what to score" first**: we need real, fresh, unlabeled traffic — not synthetic splices cobbled together from training data.
- The teacher can also be used to **audit mislabeled data and surface high-value samples for human review** — a use case that does not depend on a small student mimicking it and may deliver better ROI than distillation. Not tried yet.

---

## Appendix A: What DeBERTa is and how we integrated it

**We did not train DeBERTa from scratch.** `deberta-v3-xsmall` and `deberta-v3-base` are publicly released Microsoft language models pretrained on massive general text corpora. We download those weights and continue training on our attack and benign data — i.e., **fine-tuning**. Student, CNN, and Transformer, by contrast, are trained from scratch.

```mermaid
flowchart LR
    V["Single field value"] --> T["Tokenizer<br/>subword tokens, vocab 128,100"]
    T --> W["510-token chunks<br/>64-token overlap"]
    W --> D["DeBERTa backbone<br/>12 attention layers<br/>Microsoft-pretrained, fine-tuned"]
    D --> P["Take leading vector<br/>from each chunk"]
    P --> A["Attack score: 1 logit<br/>newly added, trained from scratch"]
    P --> C["13-class logits<br/>newly added, training only"]
    A --> M["Max score across chunks<br/>= field score"]
```

| Specification | `xsmall` | `base` |
| --- | ---: | ---: |
| Layers and attention heads per layer | 12 layers, 6 heads | 12 layers, 12 heads |
| Hidden width; intermediate FFN width | 384; 1,536 | 768; 3,072 |
| Total parameters | 70,835,727 | 184,433,679 |
| Embedding table share | 49.19M | 98.38M |
| Non-embedding network | ~21.65M | ~86.05M (**4×**) |
| Training loss across 3 epochs (full-data model) | 0.0705 → 0.0117 → 0.0075 | 0.0602 → 0.0098 → 0.0057 |

**It shares the exact same training harness as the three small models**: sampling, hard benign mining, padded copies, loss function, and evaluator are all shared; `experiments/distillation/deberta_teacher_model.py` contains only the model definition and tokenization. Epoch count and learning rate are adjusted for a large pretrained model (see [Section 5.1](#51-why-the-old-setup-failed)).

**Why it cannot run inline in production.** Measured earlier under the same benchmark harness, DeBERTa xsmall took 235 ms P50 and 1,302 ms P95 per request — versus 0.48 ms P50 for Student in the same table (see [Data: Early Pilots §1](data/shell.md#1-all-classes-512b-window-better-inputs-vs-different-models)). It is strictly an offline teacher.

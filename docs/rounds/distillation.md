# Round-by-Round Log: Distillation & Teacher — How Every Step Was Decided

**English** · [中文](../zh/rounds/distillation.md)

> [Docs Home](../README.md) · [Training Playbook](../01-training-playbook.md) · [Model Training Journey](../02-how-we-got-here.md) · [Data Journey](../03-data-journey.md) · [Terms & Scoring](../00-terms-and-scoring.md)

[Doc 07](../07-distillation-and-teacher.md) is organized by theme; this log runs chronologically, from setting the plan at 22:30 on 2027-01-01 to locking in the teacher at 04:00 the next morning. Full numbers (both FPR budgets, 13-class recall, every padding type, training loss) are in the [Distillation Data Tables](../data/distillation.md).

- "vs. champion then" compares capped scores against seed 1 of `t2_pad3`; brackets show 95% confidence intervals — **if the interval includes 0, we cannot call it better.** All six distillation runs used only 1 seed and **serve strictly for screening.**
- Champion `t2_pad3` 3-seed average: capped score 92.00, long-field FPR 0.041%, worst-padding recall 76.5%.

```mermaid
flowchart TD
    P["Audit old plan<br/>3.43M unlabeled fields shrink to 6,341<br/>old DeBERTa lags Student"] --> A["a1: teach on labeled data only<br/>-0.78, teacher adds no new signal"]
    P --> X["In parallel: retrain DeBERTa with new feeding"]
    A --> B["b1: add 300K mixed strings<br/>+0.82, but padding resilience drops"]
    B --> C["b2: split ground-truth labels and teacher<br/>+0.56, padding still weak"]
    C --> R["b0: same strings, no teacher<br/>-3.39, strings themselves hurt"]
    R --> D["b3: padding-resilient teacher +<br/>padded mixed strings<br/>-1.52, padding recovers, overall drops"]
    D --> E["b4: double training volume<br/>-0.73, long-field FPR over limit"]
    E --> S["None beat champion; stop"]
    S --> T["Pivot to perfecting the teacher first"]
    X --> T
    T --> Y["xsmall with new feeding: 93.53<br/>above k2 alone, but inconclusive"]
    Y --> Z["Scale up to base only: +0.73<br/>CI includes 0; lock in xsmall"]
```

## 1. Before starting: verifying old numbers in the plan

**The original plan** rested on two premises: 3.43M unlabeled fields were available to score, and the old DeBERTa beat Student.

**How we checked.** First, we deduplicated against the training set: every benign field had already been used as a benign training example, leaving only 6,341 truly unlabeled values. Second, we re-scored both seeds of the old DeBERTa on the current test suite.

Putting the numbers side by side makes the picture clear (selection half, 0.5% FPR budget, 13-class macro recall, uncapped):

| | Original baseline feeding | Current feeding recipe |
|---|---:|---:|
| Student | 71.6% | 97.0% |
| DeBERTa xsmall | 89.9% | 99.2% |

- **Under the old feeding recipe, DeBERTa truly beat Student.** The old conclusion was accurate at the time.
- **Yet switching the feeding recipe mattered far more**: a small model with the new feeding recipe outperformed a large model on the old one.

Old DeBERTa averages two seeds, new DeBERTa is 1 seed, and Student averages all seeds. "Current feeding recipe" refers to each model's final recipe, which changed more than one setting.

**Three decisions followed immediately:**

1. We had to synthesize unlabeled content ourselves.
2. Start with an ensemble of existing small models as teacher: `k2` + `j2` achieved a capped score of 95.59, +3.6 above Student.
3. Retrain DeBERTa with the new feeding recipe in parallel without waiting for it.

## 2. `a1`: trying the cheapest option first

**Idea.** Add teacher soft scores only on the existing training set and its padded variant, changing nothing else. Soft "how attack-like" scores might carry richer information than hard 0/1 labels.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `a1_labelled` | Teacher supervises labeled data only | 1 | 88.70 | 91.22 | −0.78 [−1.90, 0.17] | 3.4 / 45.8% | 0.089% |

**What we saw.** No gain. Inspecting the teacher's predictions across 1.9M rows: only 0.017% of attacks and 0.001% of benign values landed on the wrong side, and only 0.18% were uncertain. **The teacher had already seen these examples, so its scores virtually duplicated the hard labels**, giving the student nothing new to learn.

**Next step:** ask the teacher to score content it had not seen and hard labels could not answer.

## 3. `b1`: adding unlabeled mixed content

**Idea.** Crop and splice training examples to synthesize ~1.16M values, sampling 300K per epoch supervised solely by the teacher. These strings ask "how much of an attack can be removed before it stops being an attack?" Here the teacher genuinely had signal: when attack fragments were embedded into short benign values, it scored 54.0% as attacks and was uncertain on 39.4%.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `b1_mixed` | `a1` + 300K spliced strings/epoch, teacher-scored | 1 | 91.63 | 92.83 | +0.82 [−0.58, 2.35] | 3.4 / 42.1% | 0.073% | 50.7% |

**What we saw.** Highest score of all six runs, but CI included 0. When we subsequently ran the padding test, recall on trained padding types fell from 86.3% to 72.5%, and the worst type plunged to 50.7%.

The worst type was "common words around the attack" — also the weakest type for teacher component `j2`, which caught just 6.3% itself. **Our suspicion then: the student had inherited the teacher's blind spot.**

## 4. `b2`: splitting ground-truth labels and the teacher

**Idea.** `a1` had already shown the teacher adds nothing on labeled data. So split duties cleanly: labeled examples follow ground truth only, while mixed strings follow the teacher only. That way **the teacher touches only mixed strings, making diagnosis clean.** (When `b2` started, `b1`'s padding test had not finished yet.)

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `b2_split` | Labeled data uses labels; spliced strings use teacher | 1 | 90.68 | 92.56 | +0.56 [−1.11, 2.07] | 3.4 / 54.2% | 0.067% | 62.3% |

**What we saw.** Overall score matched `b1`. Padding improved slightly yet stayed clearly worse than no distillation: 75.8% on trained types, 62.3% worst case. Unseen long-attack miss rate was 54.2%, also higher than the champion's 49.9%.

**One key question remained unanswered:** did the score stall because the teacher was useless, or because the synthesized mixed strings were flawed?

## 5. `b0`: the exact same content without a teacher

**Idea.** Run a single-variable control: identical mixed strings, replacing the teacher with a crude rule — "any string containing any fragment of an attack is labeled attack."

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `b0_rule` | Control for `b2`: label spliced strings by rule instead of teacher | 1 | 86.46 | 88.61 | −3.39 [−5.35, −1.79] | 12.1 / 68.6% | 0.011% | 38.9% |

**This was the most informative run on the entire path:**

- **The mixed strings themselves hurt**: without the teacher, score landed 3.39 points below no distillation (−3.39 [−5.35, −1.79], CI excluding 0), and padding recall fell to 57.0%.
- **The teacher's judgment genuinely helped**: `b2` beat `b0` by +3.95 points (1 seed each, no separate CI computed).
- Together they explain `b2`: **most of the teacher's benefit went into undoing the damage caused by the mixed strings.**
- Nor could the padding drop be blamed entirely on the teacher: `b0` had no teacher and dropped even further — likely because the unpadded mixed strings diluted the student's padding exposure (**not verified separately**).

## 6. `b3`: making both teacher and content padding-resilient

**Idea.** Fix both suspects together: replace `j2` in the teacher ensemble with padding-trained CNN `s1` (new ensemble capped score 95.57, tied with before), and pad 30% of mixed strings inside long ordinary content.

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `b3_padded` | `b2`, swap teacher to padding-resilient (`k2` + `s1`), pad 30% of spliced strings | 1 | 88.98 | 90.48 | −1.52 [−2.92, 0.11] | 3.4 / 55.4% | 0.162% | 82.8% |

**What we saw.** Padding resilience recovered and even surpassed no distillation: 88.5% on trained types, 82.8% worst case. **Yet the overall score dropped**, and long-field FPR hit 0.162%, breaching the 0.1% cap.

Two explanations: the student was undertrained, or Student was simply too small to satisfy all these objectives at once.

## 7. `b4`: undertrained or too small

**Idea.** Double epochs (3 → 6) and double mixed strings per epoch (300K → 600K). **If undertraining were the issue, scores should rebound sharply.**

| Recipe | Change | Seeds | Overall | Capped | vs. champion then | Long-attack miss, sel / unseen | Long-field FPR | Worst-padding recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `b4_patient` | `b3`, double both epochs and spliced strings | 1 | 90.44 | 91.27 | −0.73 [−2.55, 0.73] | 1.7 / 50.2% | 0.296% | 86.8% |

**What we saw.** Capped score edged up from 90.48 to 91.27, and padding recall was the best of all six runs (89.8% on trained types), suggesting slight undertraining. Yet it still trailed no distillation, while long-field FPR climbed further to 0.296%.

**Decision: stop.**

- Excluding control `b0`, all five recipes failed to beat the champion, and doubling compute did not turn it around.
- We had originally written "if Student fails, try the same distillation into CNN." **We never ran it**: the stopping rule had fired, and focus shifted to the teacher itself. Hence "whether Student was too simple" **remains unproven.**

## 8. Teacher: same size, switch the feeding recipe first

**Idea.** Across all three small-model paths, benign feeding drove the largest jump — likely true for large models too. So we **held model size and attacks fixed, switching only benign feeding and adding padded samples.**

**Result** (selection half, uncapped): 82.8% → 97.0% at 0.1% FPR budget, 89.9% → 99.2% at 0.5%.

**Why we decided before all four fold models finished.** One seed trains 4 models and takes several hours. The full model plus fold 1 were already enough to tell whether continuing was worthwhile; we recomputed the small models on those exact two subsets for a fair comparison. The caveat is that **these scores can only be compared against each other**, not against official capped scores.

**We then asked three follow-up questions:**

| Question | How we checked | Result | What we can conclude |
|---|---|---|---|
| Is it better than `k2`? | Both seed 1, request-group bootstrap | +0.91 [−1.12, 2.70] | **Inconclusive** on its own |
| Does it miss the same attacks as `k2`? | 5,885 fold-1 attacks, inspected individually | 321 caught only by xsmall, 231 only by `k2`, 188 missed by both | Combining them beats xsmall alone by +2.10 [1.01, 3.27] — **established** |
| Where is it weak? | Per-class recall + manual inspection of misses and FPs | Misses mostly scanner probes; long-field FPs clustered in Base64, compressed blobs, multi-encoded strings | Weaknesses are content-driven, not model capacity |

Fold-1 sources, 0.5% FPR budget — classes with the largest gaps vs. `k2`, plus its weakest class (Deserialization):

| Class | DeBERTa xsmall | `k2` (3-seed avg) | Delta |
|---|---:|---:|---:|
| NoSQL | 91.1% | 78.4% | +12.7 |
| XML | 97.4% | 90.6% | +6.8 |
| Shell | 94.8% | 88.5% | +6.3 |
| Template | 96.3% | 90.2% | +6.1 |
| Deserialization | 73.3% | 71.3% | +2.0 |
| Path | 74.7% | 84.1% | **−9.4** |

At the 0.1% budget, the Path gap widened further: 53.7% vs. 73.6%.

**It appears strong on syntactic attacks and weak on syntax-free probes where judgment depends on "who requests this file."** That also explains why ensembling the two works best.

## 9. Teacher: scaling up the size

**Idea.** One question remained: had xsmall hit its ceiling? **Keep training data, feeding, and seed identical; change only size**, skipping small straight to base so any difference would show clearly. Learning rate followed standard scaling from 0.00005 down to 0.00003.

**Pre-registered rule:** compare full + fold 1 first; only train the remaining two folds and extra seeds if base clearly wins.

**Results:**

- Average +0.73 [−0.82, 2.13]; ensembled with `k2`, only +0.15 [−0.59, 0.96]. **Both inconclusive.**
- Base reached lower training loss (0.0057 vs. 0.0075): **it memorized training examples better without clearly improving on unseen ones.**
- Per-class results went both ways: Deserialization rose to 81.5% (vs. xsmall's 73.3%), while Path fell to 70.4% (vs. 74.7%). Single-seed per-class numbers are noisy, but **scaling up clearly did not cure the Path weakness.**

**One alarming number got a dedicated check.** Base's long-field FPR looked more than double xsmall's: 1.03% vs. 0.46%.

1. Listed all 185 false-positive requests at 0.5% and grouped by value.
2. 120 came from a single source — just two nearly identical long tokens.
3. Excluding those two values, FPR was 0.36%, right alongside xsmall.

**So base is not inherently noisier on long fields; a single value happened to cross the threshold** — the exact same phenomenon first seen with `base64` on Student (see the [Student Round-by-Round Log](student.md)).

**Conclusion: lock in xsmall.** It is smaller and faster, with no evidence that base beats it. When higher accuracy is needed, ensemble xsmall with `k2`.

## 10. Diagnostic methods

| Question | Method | Finding |
|---|---|---|
| Do the plan's premises still hold? | Recompute old numbers on current data and tests | Neither held |
| Does the teacher add new signal? | Count teacher errors and uncertainty on labeled rows | Virtually none, explaining why `a1` failed |
| Is the teacher useless, or is the content bad? | Hold content fixed, swap teacher for a rule (`b0`) | Content hurt; teacher was repairing the damage |
| Why did padding resilience drop? | Break out each padding type vs. teacher blind spots and teacherless `b0` | Teacher blind spot was only part; content was also to blame |
| Undertrained or too small? | Double training volume (`b4`) | Slightly better, still could not recover |
| Feeding or model size? | Switch feeding first, then scale size | On selection half: feeding ~14 & 9 pts, size 0.7 & 0.3 pts |
| Should the two models be ensembled? | Count unique detections per model | Different error sets; ensemble is reliably better |
| Is a sudden FPR spike a model flaw? | List all FPs and group by value | 120 of 185 came from 2 values from one source |

## 11. Assumptions overturned in hindsight

| What we thought | What happened later |
|---|---|
| 3.43M unlabeled fields were available to score | Only 6,341 remained after deduplication |
| Old DeBERTa caught 80% of what Student missed | That compared against old Student; it trails the current one badly |
| Padding dropped because teacher `j2` was vulnerable to padding | Only partly; teacherless `b0` dropped even further |
| DeBERTa trailed `k2` by 14 points on Path | That compared against `k2` seed 1 (88.9%); vs. 3-seed average (84.1%), **the gap is 9 points** |

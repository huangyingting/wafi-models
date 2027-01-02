# 06. Troubleshooting Casebook: Problems, Root Causes, and Fixes

**English** · [中文](zh/06-troubleshooting-casebook.md)

> **Prerequisites**: No model-training background required. Read this chapter like a clinical casebook: every issue spells out **what we saw, how we traced it, why it happened, how we fixed it, and how much it improved afterward**.
>
> **How to use it**: Read front to back the first time; whenever something looks off later, jump straight to the [symptom quick-reference table](#2-symptom-quick-reference-table).

---

## 1. The big picture: where problems happen

Training a model is like running an exam: collect practice problems (data), write the answer key (labels), split them into practice and exam sets (splitting), let the student study (training), and grade the result (evaluation). **Every step can go wrong, and mistakes made early often surface only at the end.**

```mermaid
flowchart LR
    A["Data collection<br/>4 issues"] --> B["Labeling<br/>7 issues"]
    B --> P["Dedup & balancing<br/>8 issues"]
    P --> D["Model training<br/>6 issues"]
    D --> E["Exam splitting & scoring<br/>11 issues"]
    E -.->|"Scores look off;<br/>trace backward"| A
    T["Tooling & environment: 5 issues"] -.-> A
    T -.-> D
```

Looking back, the biggest time sinks were never models being too weak, but two other failure modes:

- **Untrustworthy exams**: scores jumped simply because the exam got easier.
- **Wrong labels**: we thought the model could not learn, when in fact the answer key was wrong.

Our habit now is simple: **when scores look wrong, suspect the exam and labels first, and the model last.**

---

## 2. Symptom quick-reference table

| What you observe | Most likely cause | Details |
| --- | --- | --- |
| 99% on the exam, but false alarms and misses everywhere in production | Model took a shortcut: guessing from field location, length, or data source | [Issue 1](#issue-1-guessing-right-from-field-location-without-reading-content), [Issue 3](#issue-3-knowing-the-answer-by-recognizing-the-data-source) |
| Model flags ordinary browser headers | Request-level attack labels were copied onto every field | [Issue 5](#issue-5-collective-punishment-tagging-every-field-on-an-attack-request) |
| One attack class refuses to improve | Check labels first, then verify whether that class even reached the training set | [Issue 6](#issue-6-dropping-88-of-command-injection-to-remove-5-dirty-data)–[Issue 9](#issue-9-training-and-evaluation-using-two-different-filter-rules), [Issue 19](#issue-19-an-entire-attack-family-landed-in-the-exam-with-zero-training-examples) |
| One class suddenly jumps by dozens of percentage points | Check whether self-generated payloads leaked into the exam | [Issue 15](#issue-15-grading-yourself-on-your-own-generated-payloads-98-was-fake) |
| A new version jumps dramatically | Check whether the exam changed alongside the model | [Issue 12](#issue-12-higher-scores-because-the-exam-got-easier) |
| Retraining swings scores by over ten percentage points | Random-seed variance | [Issue 13](#issue-13-changing-the-random-seed-swung-scores-by-16-percentage-points) |
| Recall at the strict FPR tier collapses, even to 0% | False-positive slots got saturated by cloned benign requests or attacks mislabeled as benign | [Issue 4](#issue-4-a-few-dozen-cloned-requests-dictating-the-entire-threshold), [Issue 20](#issue-20-scoring-0-because-the-answer-key-was-wrong) |
| Live FPR is far higher than the configured target | Threshold was calibrated per field, while blocking happens per request | [Issue 16](#issue-16-setting-01-fpr-getting-088-in-practice) |
| Ordinary short words get very high scores | Model treats "unseen" as "suspicious" | [Issue 21](#issue-21-unseen-ordinary-words-scoring-098) |
| Appending a few ordinary words after an attack bypasses detection | Attack features get diluted | [Issue 23](#issue-23-appending-a-few-ordinary-words-bypassed-detection) |
| Re-scoring an old model produces worse numbers | Text preprocessing no longer matches what was used during training | [Issue 18](#issue-18-re-scoring-the-same-old-model-dropped-its-score-by-4-points) |
| Benign traffic in a specific language, encoding, or site is heavily blocked | That format appeared almost exclusively in attacks during training | [Issue 32](#issue-32-changing-the-encoding-got-benign-text-blocked) |
| Fixing false positives caused recall to drop on one attack type | Added benign samples for that format without adding attacks in the same format | [Issue 33](#issue-33-adding-benign-php-let-attacks-hide-inside-php) |
| False positives spike suddenly, concentrated on a single site | One single value repeated many times | [Issue 35](#issue-35-one-mistake-counted-116-times) |
| Loss becomes `NaN` | Numerical precision overflow | [Issue 27](#issue-27-loss-was-nan-from-step-one) |

Here is the diagnostic order we follow today:

```mermaid
flowchart TD
    S["Scores look wrong"] --> Q1{"Did old and new versions<br/>take the exact same exam?"}
    Q1 -- "No" --> F1["Score every version on<br/>the exact same exam first"]
    Q1 -- "Yes" --> Q2{"Does the gap hold<br/>across 3 random seeds?"}
    Q2 -- "No" --> F2["Just variance;<br/>do not draw conclusions"]
    Q2 -- "Yes" --> Q3{"Print the missed items:<br/>are the labels right?"}
    Q3 -- "Labels wrong" --> F3["Fix labeling rules<br/>and rebuild the dataset"]
    Q3 -- "Labels right" --> Q4{"Are similar examples<br/>in the training set?"}
    Q4 -- "No" --> F4["Did a rule drop them,<br/>or are they genuinely missing?"]
    Q4 -- "Yes" --> F5["Only now touch the model"]
```

---

## 3. Data collection: 4 issues

### Issue 1: Guessing right from field location without reading content

- **Symptom**: Telling the model only "this value came from a query parameter vs. a Cookie" — with zero payload text — was enough to predict attacks accurately (AUC 0.86, where 0.5 is random guessing).
- **Root cause**: In real traffic, attacks cluster in URL query parameters, whereas benign traffic clusters in Cookies and form bodies.
- **Fix**: Balance every field location to the exact same attack-to-benign ratio of 3 : 5.
- **Unexpected trap**: On our first attempt using floating-point ratios, per-location attack rates differed by only **two parts per million**, yet AUC still jumped back to 0.675. Because AUC depends purely on ranking, even a minuscule difference separates classes. Switching to an exact integer ratio of 3 : 5 locked it at 0.5000.
- **Takeaway**: Always build a "blindfolded" baseline first; if it still scores high, the dataset is leaking the answer.

### Issue 2: Short attacks, long benigns: guessing by length alone

- **Symptom**: Attack and benign lengths differed sharply. Ninety percent of attacks were under 215 bytes, whereas covering 90% of benign values required going up to 875 bytes.
- **Risk**: A model can ignore content and guess by byte length.
- **Fix**: Embed 15% of training attacks inside benign prose ranging from 200 bytes to 2.2 KiB — placed at the beginning, middle, and end.
- **Result**: Length-only AUC fell to 0.55 on `locked_holdout`.

### Issue 3: Knowing the answer by recognizing the data source

- **Symptom**: The model fired wildly on new websites and technical documentation.
- **How we found it**: We broke down the training set by source. **91%** of all benign samples came from a single source, while another source (`wamm`) contributed 24,065 attacks but only 2,232 benign samples.
- **Root cause**: The model learned "looks like `wamm` means attack" instead of "looks like an attack means attack."
- **Fix**: Cap every source and every individual site; require every source to contain both attacks and benign traffic; add 9 new benign sources. The largest source's share dropped to 38%.
- **Result**: This was the single biggest gain in `v4`. On attacks with no near-duplicate in training, recall jumped from 9% to 75% (at the 0.1% FPR budget).

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2563eb"}}}}%%
xychart-beta
    title "Share of largest benign source (lower is better)"
    x-axis ["v2.1 data", "v3.0 data"]
    y-axis "Share (%)" 0 --> 100
    bar [91, 38]
```

> The 9% starting figure is partly understated because the exam included sources that never existed in the older dataset, which was slightly unfair to the older model.

### Issue 4: A few dozen cloned requests dictating the entire threshold

- **Symptom**: `v2`'s strict-tier cutoff was pushed all the way to 0.980, causing blazehttp recall to collapse to 55%.
- **How we found it**: We printed the 8 highest-scoring benign false positives; 5 came from nearly the same template, differing only in a random token or port number.
- **Root cause**: Out of 40,000 benign examples, a 0.1% FPR budget allows only **41 false-positive slots**. A few dozen clones filled the entire budget.
- **Fix**: Deduplicate benign traffic by structural "skeleton" as well: after masking numbers, ports, and random strings, keep at most 5 instances per skeleton in training and at most 2 in exams.
- **Result**: Removed roughly 24,000 clones, and recall recovered to 85%.
- **Takeaway**: Everyone remembers to deduplicate attacks, and easily forgets to deduplicate benign traffic too.

---

## 4. Labeling: 7 issues

### Issue 5: Collective punishment: tagging every field on an attack request

- **Symptom**: The model flagged ordinary browser `User-Agent` and `Referer` headers.
- **Root cause**: An attack HTTP request can carry a dozen fields, only one of which actually contains the payload. We had stamped the "attack" label onto every field in the request.
- **Fix**: Label only fields that actually contain attack syntax; exclude the other fields from training.
- **Takeaway**: Deciding the granularity at which labels attach is the very first question to settle.

### Issue 6: Dropping 88% of command injection to remove 5% dirty data

This was the single most important discovery during `v5`, and it is worth examining closely.

- **Symptom**: Command-injection recall hovered around 87%, lagging behind other major classes. Many missed samples were simple probes like `|echo ...`.
- **How we found it**: We searched the training set for the same shape and found **0 examples** — yet `val` had 309 and `locked_holdout` had 531. The model had not failed to learn it; it had **never been taught it**.
- **Root cause**: One small subset of `wamm` (1,238 requests) mislabeled SQL injection as command injection. As a shortcut, we had tagged the **entire** `wamm` command-injection category as "noisy," and the training pipeline automatically dropped noisy data. That threw away 24,690 requests — **88%** of all command-injection traffic.

```mermaid
flowchart LR
    A["wamm command injection<br/>24,690 requests"] --> B{"Old rule"}
    B -- "1,238 had wrong subtype<br/>(~5%)" --> C["Mark entire class as noisy"]
    C --> D["Exclude all from training"]
    A --> E{"New rule"}
    E --> F["All are real attacks; keep them"]
    F --> G["Only reclassify which<br/>attack subtype each belongs to"]
```

- **Fix**: An attack with the wrong **subtype** is still an attack. We now keep all of them and reassign subtype based on payload content.
- **Result**: Command-injection recall rose from 88.0% to 94.2% on `val`, and from 86.9% to 93.7% on `locked_holdout`.
- **Do not overstate it**: 24,690 requests sounds massive, but most were near-duplicates with randomized numbers; there were only about 1,100 distinct shapes.
- **Takeaway**: Every exclusion rule must log **exactly how many rows it dropped and what they looked like**. This rule silently fired across multiple releases without a single warning.

### Issue 7: One string given four different attack labels

- **Symptom**: SSRF (tricking the server into fetching an attacker-chosen URL) looked unusually weak.
- **How we found it**: Printing the missed examples revealed the same probe over and over: a random token followed by `'"` and several angle brackets.
- **Root cause**: That string is Burp Suite's **character probe**, sent merely to see which characters are filtered — it is not an exploit on its own. Upstream datasets labeled it according to whichever vulnerability scanner module happened to send it, so the exact same string was variously tagged as SSRF, path traversal, code injection, and command injection.
- **Fix**: Match this fixed probe pattern and strip it from all datasets.
- **Result**: After cleaning, SSRF recall was 96%–98%. **It had never been weak**; the earlier diagnosis was simply wrong.

### Issue 8: One attack counted as five separate misses

- **Symptom**: Deserialization, code injection, template injection, Log4j, and command injection **all** appeared weak at the same time, and by suspiciously similar margins.
- **How we found it**: Comparing misses across all five classes showed they were the **same batch of ~57 requests**.
- **Root cause**: Upstream labeled them generically as "Remote Code Execution," which could fall into any of those five classes, so we attached all five tags. Missing one request penalized five classes at once.
- **Fix**: Whenever payload syntax identifies a specific class, assign only that class.
- **Takeaway**: When several metrics degrade together, check first whether the same samples sit underneath all of them.

### Issue 9: Training and evaluation using two different filter rules

- **Symptom**: Even after fixing the issues above, rare classes still had a stubborn cluster of misses.
- **How we found it**: Grouping misses by source showed roughly half came from OWASP CRS rule tests. Checking how those tests behaved in training revealed that the training pipeline **deliberately excluded** fragments without recognizable attack syntax, whereas the exam did not. Of 364 CRS requests in `val`, 274 fell into this bucket.
- **Root cause**: The exclusion rule existed only on the training side — equivalent to testing students on material the teacher explicitly told them to skip.
- **Fix**: Apply the exact same rule to both training and exams. Request-level attack labels with no identifiable malicious field are dropped on both sides.
- **Be honest about the cost**: This made the exam **easier**, so `v5`'s numbers cannot be compared directly against old `v4` reports. We re-scored `v4` on the updated exam for a fair comparison.
- **Takeaway**: For every filtering rule, ask: is it applied identically to training and evaluation?

### Issue 10: Attacks unseen by regexes vanish from both training and exams

- **Symptom**: No visible symptom at all — nothing showed up on any scorecard.
- **How we found it**: After fixing Issue 9, we followed our own rule and spot-checked the dropped exam items. Most were indeed non-injections (sensitive-file scans, phishing links, long runs of `a`), but mixed in were several **real attacks** such as `') RLIKE (SELECT ...`.
- **Root cause**: We used a set of regexes to locate which field carried an attack. Any syntax those regexes missed was excluded from both training and exams. The model never learned it, and our metrics never reported the blind spot.

```mermaid
flowchart LR
    A["Real attack,<br/>missed by regexes"] --> B["Training set: excluded"]
    A --> C["Exam set: excluded"]
    B --> D["Model never learns it"]
    C --> E["Invisible on scorecards"]
    D --> F["Slips past in production"]
    E --> F
```

- **Fix**: Add patterns for missing constructs (`RLIKE`, `CASE WHEN`, rare HTML event handlers, Windows `FOR` loops, etc.). Roughly 250 distinct training shapes had been dropped this way.
- **Bonus catch**: Two samples labeled "benign" turned out to be command injection.
- **Takeaway**: Whatever your rules cannot see, your metrics cannot see either. **Only human inspection of discarded samples catches blind spots.**

### Issue 11: 70% of "mislabeled" attacks flagged by the model were actually real

- **Symptom**: Spot-checking 10,000 newly collected attacks turned up ~5% mislabels. Could we let the model automatically flag and delete them?
- **Experiment**: We scored them with a model **that had never trained on this batch**, pulled out 287 distinct shapes labeled "attack" where the model was strongly confident they were benign, and manually reviewed every one:

| Human verdict | Distinct shapes | Share |
| --- | ---: | ---: |
| Real attack the model simply had not learned yet | 202 | 70% |
| Genuinely mislabeled | 85 | 30% |

- **Root cause**: A model can miss a sample for two reasons: the label is wrong, or the model has never seen that pattern. The second group is precisely the most valuable training data you have.
- **Fix**: Use model scores only to **prioritize what humans review first**; humans decide what gets deleted, and discovered error patterns become explicit rules. After three rounds, the sampled error rate dropped from ~5% to ~2%.
- **Takeaway**: Auto-cleaning data by model confidence permanently cements the model's blind spots.

---

## 5. Splitting and scoring: 11 issues with the exam itself

### Issue 12: Higher scores because the exam got easier

- **Symptom**: `v3` reported 6%–13% recall gains on rare classes, looking like a breakthrough.
- **How we found it**: We scored the **old model** on the **new exam**. On LDAP, `v2` immediately jumped from 87.0% to 98.8% — virtually identical to `v3`'s 99.2%.
- **Root cause**: Data cleaning also removed mislabeled exam items. Making the test easier raises everyone's score.
- **Fix**: Old and new models must always be evaluated on the exact same exam. This is now a hard rule.
- **Consequence**: We had already published the wrong conclusion and had to issue a correction.

### Issue 13: Changing the random seed swung scores by 16 percentage points

- **Symptom**: Same data, same config, different random seed — blazehttp recall bounced between 42% and 58%.
- **Root cause**: Initial weights and data shuffling are both random, so a single run carries substantial luck.
- **Fix**: Train every candidate with at least 3 seeds and report both mean and spread. Architectural improvements (see [Issue 21](#issue-21-unseen-ordinary-words-scoring-098)) also reduced variance.
- **Consequence**: What we had thought was steady progress from `v1 → v2 → v3` actually fell inside seed-to-seed noise.

### Issue 14: Exam items nearly identical to training examples

- **Symptom**: `v4` hit 92.9% recall on `locked_holdout`, yet only 71.0% on blazehttp.
- **How we found it**: Measuring text similarity between exam items and training items showed that **82%** of sampled exam attacks had a near-duplicate in training.
- **Root cause**: We had only deduplicated **exact** string matches — changing a single number or filename bypassed deduplication. Our 55 hand-written hard-benign templates also appeared on both sides.
- **Fix**:
  1. Tag every exam item with its maximum similarity to training and report recall on truly novel items separately;
  2. Group hand-written templates so each template lives strictly on one side of the split;
  3. Create `eval_fresh`, whose **sources** never enter training.

### Issue 15: Grading yourself on your own generated payloads (98% was fake)

- **Symptom**: To shore up deserialization coverage, we built a generator assembling PHP objects from public gadget class names. After retraining, deserialization recall soared from 50% to **98%**.
- **How we found it**: The jump was too good to be true. Stripping our generated items from the exam told a very different story:

| Deserialization recall (0.5% FPR budget) | Before | After |
| --- | ---: | ---: |
| Exam including self-generated items | 50.1% | **98.5%** |
| External items only, `val` (35 items) | 83.8% | 85.7% |
| External items only, `locked_holdout` (63 items) | 83.1% | 83.6% |

- **Root cause**: Generator output went into both training and exams. The model learned the generator's style rather than deserialization attacks.
- **Fix**: Self-generated attacks go into **training only**, never into exams, guarded by an automated test. Our earlier long-tail syntax generator had the same flaw and was fixed alongside it.
- **Takeaway**: Treat suspiciously good scores as bugs until proven otherwise.

### Issue 16: Setting 0.1% FPR, getting 0.88% in practice

- **Symptom**: Calibrating thresholds for 0.1% FPR yielded 0.88% actual FPR on blazehttp; targeting 0.5% yielded 7.05%.
- **Root cause**: Thresholds were calibrated per **field**, while blocking happens per **request**. A request carries a dozen fields; if any one trips the threshold, the whole request is blocked.
- **Analogy**: If each security checkpoint has a 1% false-alarm rate, a traveler passing through 10 checkpoints faces nearly a 10% chance of being stopped.
- **Fix**: Calibrate thresholds on whole benign **requests**, using the maximum score across all fields in each request.

### Issue 17: An anti-dilution test too easy to reveal the bug

- **Symptom**: Tests claimed "attacks hidden inside 8 KiB of benign prose are still caught."
- **Root cause**: All 250 test items reused the **exact same** filler paragraph — effectively testing just one example.
- **Fix**: Replacing the filler with randomly stitched real prose dropped `v3` to ~35% recall. Only later did `v4` genuinely raise it to 83.5%.

### Issue 18: Re-scoring the same old model dropped its score by 4 points

- **Symptom**: While writing this casebook, we re-scored earlier experimental checkpoints; one dropped from 83% / 90% to 79% / 86%.
- **How we found it**: Instead of silently adopting the new numbers, we investigated why they disagreed with the original logs.
- **Root cause**: Newer code had added a "collapse consecutive whitespace" step. Because old model configs lacked that key, the loader **silently filled in the new default**. The model was receiving text formatted differently from what it had trained on.
- **Verification**: Reverting that single preprocessing step — changing nothing else — restored the exact original scores:

| Same checkpoint (2-seed mean) | 0.1% FPR budget | 0.5% FPR budget |
| --- | ---: | ---: |
| Scored with new preprocessing | 79.1% | 85.7% |
| Scored with training-time preprocessing | 82.9% | 90.5% |

- **Fix**: Fail loudly on load if any preprocessing option is missing from the model config — never invent defaults.
- **Takeaway**: A model and its text preprocessing are **one indivisible unit** and must be saved and deployed together. This will be the easiest place to introduce subtle bugs during the Rust port.

### Issue 19: An entire attack family landed in the exam with zero training examples

- **Symptom**: After adding new data, every attack class improved except `locked_holdout` deserialization, which stayed stuck around 35%.
- **How we found it**: Tracing the missed requests showed all 161 .NET deserialization samples came from **one** GitHub repository.
- **Root cause**: To prevent leakage, our splitter kept every repository wholly on one side. This repo landed intact in `locked_holdout`, leaving zero examples in training.
- **Fix**: Split large repositories (>100 samples) by file instead. Each file represents a distinct exploit tool, so keeping files separate does not leak.
- **Takeaway**: Overly coarse anti-leakage grouping backfires too — it can quarantine your best data out of training entirely. Always check per-class counts on both sides after splitting.

### Issue 20: Scoring 0% because the answer key was wrong

- **Symptom**: On a brand-new exam, `v5` scored **0%** recall at the 0.1% FPR budget, and even looked worse than `v4` at 0.5%.
- **How we found it**: Zero percent cannot be a capability problem; it can only mean the threshold hit the ceiling (1.0). Printing the highest-scoring "benign" requests revealed that most of the top 60 looked like `/blog / sleep(15) /wp-login.php`.
- **Root cause**: Those were real SQL injections mislabeled upstream as "benign" — roughly 1,500 requests in total. `v5` rightly scored them 1.0, while `v4` gave them 0.31. Because they were treated as benign false positives during threshold calibration, **the better a model recognized attacks, the harder it was penalized**.

```mermaid
flowchart LR
    A["Attack mislabeled as benign"] --> B["v5 catches it,<br/>scores 1.0"]
    A --> C["v4 misses it,<br/>scores 0.31"]
    B --> D["Counted as false alarm,<br/>threshold hits 1.0"]
    D --> E["v5 gets 0% recall"]
    C --> F["Threshold stays normal,<br/>v4 looks better"]
```

- **Why we missed it earlier**: Training export filtered these out, whereas threshold calibration read raw uncleaned data — the exact same "two rules on two sides" bug as [Issue 9](#issue-9-training-and-evaluation-using-two-different-filter-rules).
- **A second mistake we narrowly avoided**: We almost copied the training-side filter straight into calibration, but spot-checking first revealed it was far too broad: `; Touch;` inside legacy IE `User-Agent` headers was flagged as the Unix `touch` command, and ordinary file-upload forms were deleted too. That filter had already silently thrown away ~2,000 valuable hard-benign samples.
- **Fix**: Replace it with a narrow rule matching only unambiguous injections, and run it at the earliest splitting stage so training, calibration, and evaluation stay automatically aligned.
- **Takeaway**: Treat implausibly bad scores as bugs just like implausibly good ones. **Mislabels inside benign traffic damage evaluation far more than mislabels inside attacks**: at 0.1% FPR, you only have a few dozen slots.

### Two more evaluation issues

| Issue | Details |
| --- | --- |
| Only comparing against our own previous version | Only a full audit revealed that our existing `wafi-semantic` rule engine alone beat every model we had trained up to that point. Every evaluation now reports: rule engine alone, simplest baseline, and rule engine + model together |
| Writing design goals as measured numbers | Docs once claimed "inference under 150 microseconds" without ever measuring it. Later benchmarking of a C reference implementation measured 4 µs for 40 bytes and ~2.5 ms for 16 KiB |

---

## 6. Model training: 6 issues

### Issue 21: Unseen ordinary words scoring 0.98

- **Symptom**: Harmless short words like `Foo`, `self`, and `admin` were flagged as attacks.
- **Root cause**: Two small design choices compounded each other.

```mermaid
flowchart LR
    A["N-gram never seen<br/>during training"] --> B["Weight stays at random init<br/>(small noise)"]
    B --> C["Length normalization<br/>amplifies noise to full scale"]
    C --> D["Score: 0.98"]
    A --> E["Initialize near 0 instead"]
    E --> F["Remove amplification"]
    F --> G["Score near 0: no evidence means benign"]
```

- **Fix**: Initialize embeddings near zero and drop the amplification step.
- **Result**: Recall on unseen attacks rose from 75% to 82% (at the 0.1% FPR budget), and variance across random seeds shrank.
- **Takeaway**: When evidence is absent, a security classifier should default toward benign.

### Issue 22: Changing letter case blinded the model

- **Symptom**: Writing `SELECT` as `SeLeCt` bypassed **97.5%** of detections.
- **Root cause**: The model treated uppercase and lowercase characters as completely distinct symbols.
- **Fix**: Lowercase text before scoring.
- **Result**: Case-variation bypass rate dropped to 0%.

### Issue 23: Appending a few ordinary words bypassed detection

- **Symptom**: Appending a few ordinary English words after an attack bypassed `v3` **100%** of the time.
- **Root cause**: The model aggregated features across the whole string before scoring; the more benign words present, the more diluted the attack signal became.
- **Fix**: Combine two defenses:
  1. **Hide attacks during training**: splice random benign text onto half of all samples — both attacks and benigns, or the model learns "noise means attack."
  2. **Score in small chunks**: score every 128-byte window independently and take the maximum. Extra benign words spill into other chunks without diluting the chunk holding the attack.
- **Result**: Bypass rate fell from 100% to 31.7%. **Still not completely solved.**

### Issue 24: Appending decoded text made detection worse

- **Symptom**: Decoding Base64 and concatenating the decoded text onto the original value yielded only 20.4% recall.
- **Root cause**: Dilution again — the long Base64 wrapper drowned out the short decoded payload tacked onto the end.
- **Fix**: Score the raw value and each decoded view **separately**, and take the maximum score.
- **Result**: Recall jumped past 97% with zero retraining.

### Issue 25: Teaching the model on mislabeled slices

- **Symptom**: Long attacks trained poorly.
- **Root cause**: The old loader picked one random chunk from a long attack and labeled it "attack" — even when that chunk contained only surrounding benign prose and no payload at all.
- **Fix**: Evaluate all chunks during training too and backpropagate through the highest-scoring chunk, matching production inference.

### Issue 26: Teacher only read the first half

- **Symptom**: The large Teacher model underperformed expectations on long inputs.
- **How we found it**: Checking window lengths revealed that **88%** of long-attack windows exceeded the model's 384-token limit.
- **Root cause**: Windows were sliced by **bytes**, while the model measured length in **tokens**. Everything past 384 tokens was silently truncated without warning.
- **Fix**: Slice windows by token count instead.

---

## 7. Tooling and environment: 5 issues

### Issue 27: Loss was `NaN` from step one

- **Root cause**: Public DeBERTa-v3 checkpoints loaded in fp16 by default, overflowing their dynamic range on the very first step.
- **Fix**: Explicitly request `float32`, and abort immediately on the first `NaN` rather than burning an hour of GPU time.

### Issue 28: Data file "corrupted" halfway through reading

- **Symptom**: Training crashed midway with truncated JSON errors.
- **Root cause**: Python's `splitlines()` treats unusual Unicode separators like `\u2028` as line breaks, splitting a single JSONL record in two — and attack corpora are full of such characters.
- **Fix**: Read line by line using `open(..., newline="\n")`.

### Three other issues

| Issue | Root cause | Fix |
| --- | --- | --- |
| Crash during dataset export | Attack payloads contained lone Unicode surrogates ("half" characters) that valid UTF-8 cannot serialize | Sanitize surrogates before export |
| Student crashed on first training run | Part of the batch lived on GPU while another part stayed on CPU | Move all tensors onto the same device |
| Intermediate artifacts vanished after reboot | Stored under `/tmp` | Write intermediate artifacts to a persistent directory |

---

## 8. A complete investigation: how v5 overturned its own conclusion

After `v4` shipped, we reviewed the miss breakdown and reached an obvious-looking conclusion: **"Labels are mostly clean; rare attack classes simply lack training data — let's collect more."**

Before hunting for new data, we paused to read the actual missed requests. Most of that conclusion turned out to be wrong:

```mermaid
flowchart TD
    A["Hypothesis: rare attacks lack data;<br/>collect more"] --> B["Print the actual misses first"]
    B --> C["SSRF misses were<br/>character probes"]
    B --> D["Command-injection misses<br/>had 0 matches in train"]
    B --> E["Five classes missed<br/>the same batch"]
    C --> C1["Wrong labels<br/>(Issue 7)"]
    D --> D1["Dropped by exclusion rule<br/>(Issue 6)"]
    E --> E1["Double-counted<br/>(Issue 8)"]
    C1 --> F["Fix data pipeline,<br/>do not touch model"]
    D1 --> F
    E1 --> F
    F --> G["Command injection 88% -> 94%"]
```

Only after fixing the data pipeline did we collect new data (documented in `wafi-datasets`'s [DATA_SOURCE_LOG.md](https://github.com/huangyingting/wafi-datasets/blob/main/docs/DATA_SOURCE_LOG.md)). We kept both steps separate and evaluated each independently so we knew what each contributed. The model architecture and training recipe never changed.

Same `val` exam, 3-seed mean, 0.1% FPR budget, excluding self-generated items:

| Recall | `v4` | Labels fixed only | Labels fixed + new data |
| --- | ---: | ---: | ---: |
| Novel attacks (no near-duplicate in train) | 85.3% | 89.3% | **93.0%** |
| Command injection | 72.6% | 84.0% | **91.4%** |
| Code injection | 66.0% | 73.1% | **84.9%** |
| NoSQL injection | 67.3% | 72.6% | **87.6%** |
| Template injection | 73.8% | 76.8% | **87.6%** |
| Log4j / expression language | 76.7% | 80.3% | **88.2%** |
| SSRF | 81.9% | 82.5% | **87.9%** |

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2563eb"}}}}%%
xychart-beta
    title "Novel-attack recall (0.1% FPR budget)"
    x-axis ["v4", "Labels fixed only", "Labels + new data"]
    y-axis "Recall (%)" 70 --> 100
    bar [85.3, 89.3, 93.0]
```

> **These numbers are optimistic**: some exam items shared provenance with the newly added training sources. On the completely fresh 2026 exam, 0.1% FPR recall rose only from 59.0% to 60.9%, and 0.5% FPR recall rose from 69.7% to 73.8%. See [Doc 04](04-iterations-and-lessons.md#7-v5-fixing-labels-then-adding-data) for the official results.

**Order matters.** Had we collected new data first, the same exclusion rule would have discarded the new command-injection samples too, and every labeling bug would have propagated straight into the new data.

---

## 9. Is more data always better?

As long as the data is **genuinely diverse**, yes. We retrained on subsets of the training set and measured recall on novel attacks (at the 0.1% FPR budget):

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2563eb"}}}}%%
xychart-beta
    title "Training volume vs. novel-attack recall"
    x-axis ["25% data", "50% data", "100% data"]
    y-axis "Recall (%)" 60 --> 90
    line [69.8, 77.4, 82.7]
```

The curve is still climbing, showing diverse data remains valuable, though each doubling yields diminishing returns (+7.6 pp, then +5.3 pp).

**Near-duplicates of the same shape add nothing.** That is why we cap each shape at 60 instances in training and 20 in exams, and judge new data sources by how many *unseen shapes* they contribute rather than raw row counts.

---

## 10. Ideas we tried that did not help

Negative results are just as valuable — at least they keep you from repeating dead ends. Each entry below ran 1–3 seeds against its same-group baseline; the first two columns record contemporaneous numbers at the 0.5% FPR budget.

### What worked

| Change | `locked_holdout` | 2025–2026 CVEs | Verdict |
| --- | ---: | ---: | --- |
| No training noise → add training noise | 95.7% → 98.6% | 75.8% → 88.2% | Keep. Largest training-technique gain |

### No clear difference

| Change | `locked_holdout` | 2025–2026 CVEs | Verdict |
| --- | ---: | ---: | --- |
| Baseline | 98.0% | 83.2% | |
| Label smoothing | 98.2% | 83.6% | Within noise |
| Remove Focal Loss (stop upweighting hard examples) | 98.2% | 83.6% | Within noise |
| Stronger weight decay | 98.1% | 83.0% | Within noise |
| N-gram dropout 0 / 0.2 / 0.4 | 97.9 / 98.0 / 98.2% | 83.5 / 83.2 / 83.3% | Negligible difference; picked 0.4 |
| Double network width | 97.8% | 81.7% | Compared against 98.0% / 81.2%; no gain |
| Distill Teacher into Student | See [Doc 04](04-iterations-and-lessons.md#5-changing-one-thing-at-a-time-which-techniques-actually-help) | | No consistent benefit, far more complexity |

### Trade-offs

| Change | Benefit | Cost | Verdict |
| --- | --- | --- | --- |
| Window size 256 → 128 → 64 bytes | Harder to dilute | CVE recall dropped 83.4% → 81.6% → 78.5% | Kept middle ground (128) |
| Dual windows (128 + 64) | Word-appending bypass fell 9% → 3% | Recall dropped 4–5 pp | Rejected |
| Adversarial training (worst rewrite each epoch) | No clear gain | Slower training | Rejected |
| Drop ambiguous attacks (602 samples) | Slightly fewer FPs on similar benigns (only 46 test cases) | Recall on that attack style fell 15–25 pp | Rejected |

**What about ambiguous samples?** Whether a value like `http://127.0.0.1:3000/ui` is an attack depends on where it appears. We hypothesized downweighting them to 0.3 would help; experiments showed no difference from full weight, so we kept the simplest rule: retain them normally. The real fix belongs in the gateway, using field semantics rather than raw string content alone.

---

## 11. Pre-v6 data health check: 8 new issues

Before training `v6`, we did not touch the model. Instead we asked one question: **of all the data we worked hard to collect, how much actually made it into the training set?** We added an accounting ledger to the pipeline: every dropped attack had to record its reason and count.

```mermaid
flowchart LR
    A["Collected attacks"] --> B{"Log every stage"}
    B -->|"Kept"| C["Training set"]
    B -->|"Dropped"| D["Record reason & count"]
    D --> E["Inspect the largest drops"]
    E -->|"Wrongly dropped"| F["Fix rule and add<br/>automated check"]
    F --> B
```

### Issue 28: Rarest attacks discarded as "insufficient evidence"

- **What we saw**: The ledger showed 2,186 of our rarest newly collected attacks never entered training, even though they appeared in exams.
- **Why**: A rule treated "matches no familiar attack syntax" as "insufficient evidence." By definition, rare attacks rarely match familiar syntax.
- **Fix**: When the upstream source explicitly identifies the payload field, stop requiring it to look like a previously known attack.

### Issue 29: 915 distinct attacks collapsed into one

- **What we saw**: Out of a batch of 915 attacks from GitHub security tests, only 5 survived deduplication.
- **Why**: Deduplication masked quoted string literals. When payloads sat inside JSON strings, the entire payload sat inside quotes, so masking made all 915 identical.
- **Fix**: Compare the attack payloads themselves. Retention for that source jumped from 71% to 93%, and Metasploit retention rose from 79% to 95%.

### Issue 30: Random dropping when quota ran short

- **What we saw**: Whenever a field location lacked enough benign samples to maintain balance, excess attacks were trimmed at random.
- **Fix**: Drop near-duplicates first, then trim the largest sources, touching rare attacks last.

### Issue 31: URLs that only ever appeared under attack

- **What we saw**: Stripping the injection payload out of attack URLs still left ~7% of the clean bare URLs triggering alarms.
- **Why**: Only ~10% of those URLs had ever appeared as benign traffic. The model memorized the URL paths instead of the attack.
- **Fix**: Add a clean benign copy of every attacked URL. Coverage jumped from 10% to 99.9%.

### Issue 32: Changing the encoding got benign text blocked

This had the largest practical impact, and **none of our prior exams could detect it**.

- **What we saw**: We hand-wrote a checklist of benign values and scored `v5` on it. GBK-encoded Chinese was blocked 42% of the time, windows-1251 Russian 100%, and PHP serialized data 80%. Encode the exact same text in UTF-8, and zero were blocked.
- **Why**: Counting each format in the training set made the cause obvious:

| Format | Benign | Attack | Everyday benign usage |
| --- | ---: | ---: | --- |
| `%uXXXX` | 1 | 466 | Legacy JavaScript `escape()` |
| PHP serialized | 12 | 861 | WordPress settings, shopping carts |
| Non-UTF-8 | 225 | 1,916 | Legacy Chinese, Russian, Japanese websites |
| Contains `DOCTYPE` | 81 | 622 | HTML pages, SVG icons, Apple plists |

  The model had learned "unusual format = attack."

- **Fix**: Convert real benign traffic into these formats (transcode prose into legacy encodings, rewrite JSON as PHP serialized strings) and add them to training. Build a dedicated exam, `eval_formats`, for them.
- **Prevention**: Automated gate fails the build if attack share exceeds 75% in any of these formats.

### Issue 33: Adding benign PHP let attacks hide inside PHP

- **What we saw**: Adding benign PHP data cut false positives, but recall on attacks embedded inside PHP serialized payloads dropped from 99.8% to 92.3%.
- **Why**: The model simply flipped from "all PHP is bad" to "all PHP is good" — still not reading the payload.
- **Fix**: Add both sides. Wrap training attacks in those same formats as well; recall bounced back to 97.1% (versus 98.3% sent raw).

> **Lesson: fixing only one side just creates a shortcut in the opposite direction.** To make a format label-neutral, both benigns and attacks must appear in it.

### Issue 34: Zero short numbers in the entire training set

- **What we saw**: The first `v6` candidate saw hard-benign FPR jump from 0.21% to 1.72%. Inspecting one seed revealed that 116 of its 122 new false positives came from a single cookie value: `0:`.
- **Why**: Checking the training set turned up **zero short numeric benign values**, even though real traffic is full of them. Three rules — each sensible in isolation — combined to wipe them out completely:

```mermaid
flowchart LR
    A["Real traffic:<br/>16,832 short-number shapes<br/>in first 120k requests"] --> B["Dedup: all numbers<br/>collapse to 1 shape, cap 5"]
    B --> C["Filter: skip values<br/>under 3 chars"]
    C --> D["Balancing: prefer<br/>15-600 chars"]
    D --> E["Training set: 0"]
```

- **Fix**: Sample the most frequent short values from real traffic (capped at 40 per shape), adding 1,616 values to training. False positives on plain numbers dropped from 23% in `v5` to 0%.
- **Note**: Our initial hunch blamed the exam-leakage exclusion rule, but checking showed only 7 values were excluded for that reason. **Verify hypotheses before patching.**

### Issue 35: One mistake counted 116 times

- **What we saw**: On the regression above, confidence intervals flagged a "statistically significant degradation."
- **Why**: The interval treated those 116 requests as independent observations, when in reality they all came from one site and one repeated cookie.
- **Fix**: Cluster requests from the same site together when computing error bars, and also report **how many distinct values** caused the false positives.
- **What remained**: Final `v6` still had 1.07% FPR on this exam, driven mostly by another site's cookie value `||`. Because `||` is also a core injection operator, more training data cannot make it unambiguous. We solved it with a rule instead: values shorter than 4 characters after decoding skip the ML model and fall back to the rule engine, cutting FPR to 0.28%.

### Four more gaps closed along the way

| Issue | Fix |
| --- | --- |
| Old model had seen the new exam: out of 1,051 "unseen source" exam items, `v5` had trained on 472, inflating its score in direct comparison | Retrain a fair baseline on the old dataset with those sources removed |
| Unclear how large a difference counts as real progress | Report error bars on every comparison, incorporating seed, exam, and threshold variance |
| 58 of the newly added short values overlapped external exams | Automated leakage gate caught and blocked training immediately; new samples must pass the exact same filters |
| Training started even though the final dataset-build step failed: the runner checked only the quality report, not build exit status | Require every stage to exit 0 before advancing to the next |

---

## 12. Checklist for the next training run

**Before training**

- [ ] Location-only and length-only baselines cannot score high
- [ ] Every source contains both attacks and benigns, and no single source dominates
- [ ] Every filtering rule prints how many rows it dropped, and 20 dropped rows were spot-checked
- [ ] Training and exams use the exact same filtering rules
- [ ] Self-generated data goes into training only
- [ ] Every attack class appears in both training and exams (no entire batch stranded on one side)
- [ ] Both attacks and benigns are deduplicated by structural shape
- [ ] Reviewed the pipeline ledger: how many attacks each source lost and why
- [ ] Every special format contains both attacks and benigns
- [ ] Everyday common values (numbers, plain words, `true`) exist in the training set
- [ ] Dataset build, validation checks, and training each require a clean exit before the next step starts

**After training**

- [ ] At least 3 random seeds
- [ ] Old and new versions evaluated on the exact same exam
- [ ] Thresholds calibrated per request, not per field
- [ ] Compared against both the simplest baseline and the existing rule engine
- [ ] Reported recall separately on novel items (no near-duplicate in training)
- [ ] Only claim gains or regressions that exceed the error bars
- [ ] Tested benign formats and short values with the benign checklist
- [ ] Red-teamed with case changes, comments, and appended ordinary words

**Before writing conclusions**

- [ ] Personally read at least 50 missed attacks and the few dozen benign requests setting the threshold
- [ ] Verified that the ground-truth labels on the misses are actually correct
- [ ] Clearly separated measured results from design targets
- [ ] Documented limitations and untested scenarios

---

> **Previous**: [05. Industry Insights, Unified Evaluation Framework, and Roadmap](./05-industry-insights-and-roadmap.md) · **Back**: [Docs home](./README.md)

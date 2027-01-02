# 02. Data Engineering: How 1.44M Raw HTTP Requests Were Denoised and Hardened Against Shortcuts

**English** · [中文](zh/02-data-engineering.md)

> **Prerequisites**: No ML background required. This chapter distills the most valuable asset from five rounds of data curation across `wafi-datasets v1.0 → v3.0`: **why data cleaning must come first, the 8 types of "toxic noise" we uncovered, and how each one was fixed.**

---

## Three Core Terms First (20-Second Primer)

- **TPR (Recall)**: Out of 100 real attackers, how many were caught (higher means fewer missed attacks).
- **FPR (False-Positive Rate)**: Out of 100 normal users, how many were wrongly blocked (production WAFs typically require **`≤ 0.1% – 0.5%`**).
- **ROC-AUC (0.5 ~ 1.0)**: Overall ranking ability to score attacks above benign requests. **`0.50` = coin flip, `1.00` = perfect separation**. In our anti-shortcut audit, we require the AUC of predicting the label from field position or length alone to stay close to `0.50`.

---

## 1. Why Anti-Shortcut Data Engineering Matters 10× More Than Model Choice

In security AI, 90% of models that score "99.9 offline and collapse into false positives and misses in production" fail because of **Shortcut Learning**:

> **Everyday analogy**: Suppose a teacher creates 1,000 practice questions where every photo of a bad guy happens to have a blue wall behind them and every photo of a good guy has a white wall. A student does not need to learn faces at all—just shout "bad guy" at every blue wall to score 100 on practice exams, then fail completely on the real exam where every wall is white.

HTTP traffic is packed with "blue walls." We processed 1.44 million raw requests (from 12 public and in-house sources) through a Medallion layered pipeline guarded by automated anti-shortcut gates:

```mermaid
flowchart TB
    S0["Layer 0 Raw Corpus (12 sources)<br/>openappsec_legit / WAMM / modsec30d / Nuclei CVE 2000-2026 / CRS / waftester / hf_aiwaf / wafi_hard_benign ..."]
    S1["Layer 1 Normalized Silver (1,442,515 HTTP v3 messages)<br/>• Unified HTTP parsing; malformed messages isolated into quarantine<br/>• Cleaned CRS rule-narrowing false benigns &amp; unexpanded Go-FTW macros<br/>• 3.3× expansion of wafi_hard_benign (2,790 examples)"]
    S2["Layer 2a Zero-Leakage Split (blind test salt wafi-split-v2)<br/>• Group-isolated by site / date / CVE / skeleton<br/>• Cross-source raw_sha256 dedup (higher-priority eval splits win)<br/>• train / val / locked_holdout / eval_temporal(2025-26)"]
    S3["Layer 2b Gold ML Field-Level Purification (Parquet)<br/>• Cross-track Air-Gap removing values overlapping 4 external Track A benchmarks<br/>• Field-level attack attribution + disallow plain external URL fallback<br/>• Benign value skeleton dedup (train≤5 / eval≤2)<br/>• Exact 3:5 dyadic-rational slot balancing + 1-2 KiB long-context wrapping"]
    GATE["Automated Anti-Shortcut Gate (shortcut_audit.json)<br/>• Slot-position AUC (holdout &amp; val) = 0.5000 (≤0.60)<br/>• Length AUC (train/holdout) = 0.6064 / 0.5503 (≤0.65)<br/>• Anonymous hash / boilerplate header / Track A / value overlap all = 0"]

    S0 --> S1 --> S2 --> S3 --> GATE
```

---

## 2. Eight Real Types of "Toxic Noise" We Caught and Eliminated

Every one of the 8 defects below was **caught red-handed in our own error logs**:

### 1. Bag-to-Field Label Noise — Fixed in `v1.2`
- **Real dirty examples**: An attack request `GET /login?id=1' OR 1=1--` also carries:
  - `User-Agent: Mozilla/5.0 (Windows NT 6.1; WOW64) ... Chrome/74.0`
  - `Referer: https://portal.finance-analytics.co/reports`
  - `Cookie: SID=g.a000yQhGY0Vo...`
- **Impact**: Propagating the request-level `label=1` directly to every extracted field teaches the model to alert on ordinary browser User-Agents and Referers.
- **Fix**: Implemented **field-level attack attribution (`value_has_strong_attack_construct`)**, labeling `1` only on fields that genuinely contain attack syntax, and corrected cross-class mislabels (`refine_field_langs`, such as XXE mislabeled as SSRF in WAMM). The audit metric `boilerplate_header_leaks_in_attacks` dropped to **`0`**.

### 2. Position Shortcut & the `2e-6` Floating-Point Tail-Error Mystery (Issue #2) — Permanently Fixed in `v2.0`
- **First trap**: In raw traffic, attacks concentrate in `GET/uri_path` and `GET/query`, while benign traffic concentrates in `GET/cookie` and `POST/body_arg`. Early on, predicting solely from `(method, surface)` without reading content yielded an AUC of **`0.8645`**. Raw parameter names (`param_key`) also leaked source identity (e.g., `?p=` vs `_ga`), so `param_key` was hidden from `model_input` by default and boilerplate headers (`Host / Connection / Content-Length / Sec-CH-UA*`) were stripped.
- **Second mystery (a subtle math bug exposed by re-salting with `wafi-split-v2`)**:
  Originally, each slot was balanced using a floating-point benign ratio (~`1.548`). When we rotated the split salt, position-only AUC suddenly spiked from `0.527` to **`0.6753`**! Inspecting individual slots revealed a surprisingly subtle artifact:
  - `('GET', 'uri_path')` training attack rate = `0.392441`
  - `('GET', 'query')` training attack rate = `0.392439`
  - `('POST', 'body_arg')` training attack rate = `0.392435`
  **All 10 major slots matched to 5 decimal places!** Yet integer rounding left a **`0.000002` (two parts per million)** residual—and **ROC-AUC is a pure ranking metric with zero tolerance for near-ties**, ranking all 28,000 `GET/uri_path` rows strictly above `POST/body_arg`!
- **Permanent fix**: Switched to **exact dyadic-rational unit balancing (`3 attacks : 5 benigns`)**—an attack rate of `3/8 = 0.375` has **zero rounding error** in IEEE-754 binary floating point. Rare orphan slots lacking benign samples were merged into well-populated slots on the same surface. Result: **under any split salt, `train_max_slot_rate_deviation == 0.0`, and position-only AUC on `locked_holdout` and `val` is locked strictly at `0.5000`!** (Guarded by an automated dual-salt test gate.)

### 3. Length Shortcut — Fixed in `v1.2 → v2.0`
- **Impact**: Attack payloads are usually short (p90 ~215 bytes), while benign bodies and cookies are long (p90 ~875 bytes), letting models guess by byte length.
- **Fix**: Capped repeated scanner templates (`max_per_payload_skeleton: 5`) and wrapped 15% of training attacks inside **200B–2.2 KiB benign long-form text** (placing the attack at the **beginning, middle, or end**). This lowered `length_only_train_auc` to **`0.6064`** and `holdout` to **`0.5503`**, while improving resistance to dilution when short attacks hide inside long prose.

### 4. OWASP CRS Regression "Rule-Narrowing False Benigns" & Unexpanded Macros — Fixed in `v2.0 → v2.1`
- **Real dirty examples** (pulled from `v1/v2` top false positives):
  - `UNION ALL SELECT NULL,NULL,CONCAT(...)`
  - `() { :;}; /bin/bash -c "curl ..."` (a real Shellshock RCE!)
  - `{{ "union+x+" | repeat 9000 }}%21select` (an unexpanded Go-FTW test macro!)
- **Root cause**: In CRS YAML test suites, `no_expect_ids: [932230]` only means "**this specific rule / PL1 should not trigger**"—not that the request is benign (many are real PL2+ attacks or caught by neighboring rules).
- **Fix**: Updated `crs_regression.py` to label `match_regex` entries properly as attacks and filtered out ~100 rule-narrowing negative tests carrying genuine payloads as well as unexpanded `| repeat` macros.

### 5. Fallback Attribution Mislabeling Plain External URLs & `hf_aiwaf` 13-Language Phishing Noise — Fixed in `v2.1`
- **Real dirty examples** (pulled from `v2` top false negatives):
  - `modsec30d` labeled `shell/sql`: `https%3A%2F%2Fpicturesofmen.bestsexyblog.com`
  - `wamm` labeled `path`: `%2Fphoto%2F%3Ffbid%3D1278159210986364`, `https://policies.google.com/`
  - `hf_aiwaf` labeled **all 13 languages**: `https://ads.attacker-net.info/promo` (a phishing redirect URL, not an injection!)
- **Root cause**: Early fallback logic treated `%2f` and `:/` as attack characters, causing bags without strong attack syntax to label ordinary external links as attacks.
- **Fix**: Added `is_plain_external_url_or_path` and a stricter `has_fallback_attack_operator`, and filtered `hf_aiwaf` 13-language phishing URLs with no injection syntax directly in fallback attribution.

### 6. Un-Deduplicated Benign Skeletons: 50 Cloned Templates Hijacked the Entire `0.1%` Strict Threshold — Biggest Breakthrough in `v2.1`
- **Real dirty examples** (taking 5 of the top 8 false positives in `v2`!):
  - `select%20*%20from%20x%20where%20a%20%3D%20'{"bp":{"_a1s":"d=AQABBFUz..."}}'` (frontend YQL telemetry query repeated dozens of times with only a trailing random token changed)
  - `wss://127.0.0.1:5900/`, `5931`, `63333` (local desktop WebSocket callbacks repeated dozens of times with only the port number changed)
- **Fatal consequence**: `val` contained 40,910 benign samples, so the `0.1%` quantile allowed only **41 slots**—and those few dozen near-identical clones consumed the entire budget, pushing `Teacher v2`'s `0.1%` threshold all the way up to **`0.98015`** and crushing strict-tier `blazehttp` recall down to `55.17%`!
- **Fix**: Added `benign_value_skeleton` (URL decoding + masking random tokens/ports/numbers) and capped identical benign skeletons at `≤ 5` in `train` and `≤ 2` in `val/holdout`, clearing out **`~10,300` clones from `val` and `~13,500` clones from `holdout`**. Strict-tier `blazehttp` recall for `Teacher v3` bounced back from `55.17%` to `84.95%`. Note that this was primarily **restoring a sane threshold**: compared at the same actual FPR, `v2` and `v3` Teachers showed no clear difference.

### 7. Encoding Bias & "Quoting an Attack ≠ Launching an Attack" — Expanded in `v2.0 → v2.1`
- **Context**: Real traffic routinely contains legitimate encodings (Base64/Hex/URL/Unicode) and legitimate discussions of attacks (support tickets pasting a blocked `<script>alert(1)</script>` or SQL tutorials).
- **Fix**: Expanded our in-house hard-benign generator `wafi_hard_benign` by `3.3×` to **2,790 examples** (retained with `1.5×` priority weight), covering developer SQL/HTML/Jinja/Python/TS snippets, local `wss://127.0.0.1` callbacks, symmetrically encoded benign payloads (URL/Base64/Hex/JSON `\u00XX`), and multi-sentence support/security tickets quoting attack strings.

### 8. Four-Layer Anti-Leakage Locks
1. **Group isolation**: The same site, date, CVE, or endpoint skeleton never crosses `train / val / locked_holdout`;
2. **Cross-source hash deduplication**: Identical raw HTTP messages are kept only in the highest-priority evaluation split (`eval_temporal > locked_holdout > val > train`);
3. **Track A Cross-Track Air-Gap gate**: Removed 30,758 training records matching raw hashes or skeletons in the 4 external Track A benchmarks (`blazehttp`, `httpparams`, `csic2010`, `wafi_cve_pocs`), guaranteeing **value-level SHA-256 overlap = `0`**;
4. **Blind re-salting (`wafi-split-v2`)**: Because the `v1.x` holdout had been inspected across multiple rounds, `v2.0` rotated the split salt. However, `v2.1` cleaning inspected holdout false positives and misses, so `locked_holdout` is **no longer a blind exam** and should only be used to compare recipes.

---

## 3. `v3.0`: Four Structural Problems Found by a Health Check

The eight items above were all "dirty samples." After `v2.1`, a broader health check uncovered subtler **structural flaws**: each row looked fine on its own, yet together they biased the model or distorted evaluation.

| Problem | Why it hurts | `v3.0` fix |
| --- | --- | --- |
| **Single dominant source**: 91% of training benign samples came from one source | The model only saw one style of website and false-positived on technical docs and multilingual chat | Added 9 cleanly licensed sources with per-source caps and per-site/author caps; largest source dropped to 38% |
| **Source leaks the label**: `wamm` had 24,065 attacks but only 2,232 benign samples | Recognizing "`wamm` style" was enough to guess the label without reading the attack | Required every source to contribute both attack and benign traffic; `wamm` benigns increased to ~24,000 |
| **Exam too close to training**: 82% of sampled holdout attacks had near-duplicates in `train` | High scores could simply reflect memorization | Tagged every attack with its maximum similarity to `train` and reported unseen items separately |
| **Exam and training shared the same sources** | Could not measure performance in a new environment | Added `eval_fresh`, whose sources **never** enter training |

### What new data was added

| Split | Source | Gap filled |
| --- | --- | --- |
| Train · Benign | GitHub Security Advisories | Prose discussing attacks that is not itself an attack |
| Train · Benign | GitHub Docs, tldr-pages | `{{ }}` templates, YAML, command-line examples |
| Train · Benign | APIs.guru OpenAPI directory | Real API example parameters from ~700 vendors |
| Train · Benign | Text-to-SQL, DB queries, GraphQL, open-source code | Legitimate queries and code that resemble injections |
| Train · Benign | Aya | Real human prompts across 71 languages |
| Train · Attack | VPS honeypots (Jun–Oct 2026) | Real-world attack traffic |
| Train · Attack | Nemesida, in-house long-tail syntax | Scarce classes: LDAP, XPath, NoSQL, deserialization |
| **Exam only** | Flypaper honeypots (Oct–Dec 2026), Finch honeypots | Real attacks strictly later in time than training data |
| **Exam only** | afrog, Vulhub | Exploit PoCs written by independent authors |
| **Exam only** | OASST2 chat, Kubernetes docs | Unseen benign content |

### Three lessons

1. **Deduplication must measure similarity, not just exact equality.** Exact duplicates were long gone, yet near-duplicates differing only by a number or filename still inflated exam scores.
2. **Every source needs both attack and benign samples.** Otherwise the source identity itself becomes the answer.
3. **Hold out entire sources, not just random slices.** `wafi-semantic` had a 0.14% FPR on the old hard-benign exam, but 5.07% on unseen technical docs and chat—a gap the old exam completely hid.

### `v3.2`: Auditing what our own pipeline dropped

`v3.2` did not hunt for external data; instead, it audited our own pipeline accounting. That revealed rare attacks being dropped by filter rules, benign formats appearing almost exclusively in attacks, and zero plain short integers in benign training data. After fixing these bugs, every check became an automated pipeline gate. See [Document 06, Section 11](./06-troubleshooting-casebook.md#11-pre-v6-data-health-check-8-new-issues) for the full story.

### Unresolved issues

- **Labeling rules can over-filter.** Before training `v5`, we discovered an exclusion rule that dropped 88% of command-injection requests from `train`. See [Document 06](./06-troubleshooting-casebook.md#issue-6-dropping-88-of-command-injection-to-remove-5-dirty-data).
- **No real production traffic.** Cleanly licensed multi-site production HTTP logs are almost nonexistent publicly. The best source is anonymized traffic logged by the gateway running in detect-only mode.
- **Honeypot labeling blind spots.** Flypaper and VPS captures arrive unlabeled; we identify injections with strict rules, so attacks missed by those rules never enter the exam.
- **Field attribution still relies mostly on regexes.** Attacks that escape regex attribution may be under-labeled.

---

> **Previous**: [01. Overall Architecture](./01-architecture.md) · **Next**: [03. Algorithms & Training Principles: 7 Core Techniques Without Formulas](./03-algorithms-and-training.md)

# 03. Algorithms & Training Principles: 7 Core Techniques Without Formulas

**English** · [中文](zh/03-algorithms-and-training.md)

> **Prerequisites**: No calculus or PyTorch knowledge required. This chapter breaks down the **7 core algorithms and inference techniques** used in `wafi-models` into intuitive engineering principles and Mermaid diagrams—so you understand both what they do and why.

---

## Algorithm 1: Bounded Dual-View Decoder (`common/normalize.py`) — "Peel the Onion First, Then Inspect the Core Independently"

When analyzing `v1` misses, nearly half of undetected attacks were simply URL-encoded (`select%20*%20from...`), whereas feeding raw Base64/Hex directly to a model both misses encoded attacks and false-positives on benign Base64. We therefore added a linear-time $O(N)$, ~40-line **bounded dual-view normalizer** (trivially portable byte-for-byte to Rust) at both training and inference entry points:

```mermaid
flowchart LR
    IN["Raw field<br/>[SLOT:QUERY] [METHOD:GET] &lt;val&gt;"] --> U["① 2-round bounded URL decode<br/>(%20 / %252e%252e%252f)"]
    U --> H["② HTML entity + JSON \\u00XX decode<br/>(&amp;lt; / \\u007b\\u007b → {{)"]
    H --> V1["Primary view: decoded text"]
    H --> B{"Contains valid readable<br/>Base64 / Hex span?"}
    B -- "Yes (≥90% printable ASCII,<br/>ignores random crypto tokens/JWTs)" --> V2["Independent sub-views (up to 2):<br/>[SLOT:...] &lt;decoded plaintext&gt;"]
    B -- "No (99% of ordinary requests)" --> MAX["Score independently &amp; take max"]
    V1 --> MAX
    V2 --> MAX
```

### Why must decoded sub-views be scored independently and combined with `max`, instead of appended to the original string?
- **Hard-won empirical comparison**:
  - Appending decoded text to the original (`<long Base64 shell> [B64:] <short attack>`) lets the 1.3–2× longer encoded wrapper dilute the attack signal inside the Student's bag-of-n-grams sum—Base64 recall was only **`20.4%`** and Hex only **`7.6%`**!
  - Switching to **scoring independent sub-views and taking `max`** (zero retraining, 5 lines of inference code) immediately lifted Student recall on Base64 and Hex to **`97.2% – 97.6%`**, while benign encoded values remained benign in both views, keeping FPR at **`0.0% – 0.4%`**!
- **JSON `\u00XX` decoding (added in `v3`)**: Defeats Unicode-escape evasion in modern JSON APIs—for instance, a real 2026 CVE `{"instruction":"\u007b\u007b(969545*938219)|int\u007d\u007d"}` automatically decodes to `{{(969545*938219)|int}}` and is caught on the spot by `wafi-classifier` at `0.9434`.
- **Comment-stripped view (added in `v4`)**: Inputs like `un/**/ion` produce an additional comment-stripped view `un ion` scored independently. The original view is kept as well, since comments themselves are a signal.

---

## Algorithm 2: Teacher Model `DeBERTa-v3-xsmall` (22M) — Why 300× Smaller Than an LLM Works Better for WAF

7B+ LLMs carry encyclopedic knowledge, poetry, and chat skills at ~500 ms per inference; a WAF only needs a precision scanner built to understand syntax and local context.

`DeBERTa-v3-xsmall` has just **22 million parameters**, and its core strength is **Disentangled Relative Attention**:
- Rather than looking only at which words appear, it explicitly models **relative positions between tokens**;
- Thus two strings both containing `SELECT` and `FROM` receive opposite verdicts:
  - `1' UNION SELECT password FROM users--` → preceded by a quote and `UNION`, terminated by `--` → scored as **Attack (`0.9929`)**;
  - `Support ticket #9012: customer reported WAF blocked ' OR 1=1-- on /login` → embedded inside natural-language troubleshooting prose → scored as **Benign (`0.005–0.03`)**!
- Context length was set to **`max_len = 384` tokens** in `v2/v3`, large enough to read a full support ticket or long JSON payload; and `crates/wafi-classifier` in the main gateway repo includes a pure-Rust AVX-512 SIMD inference kernel running in **`5.1–9.4 ms`** on 4 CPU cores.

---

## Algorithm 3: Focal Loss + Label Smoothing + 13-Language Multi-Task Learning

```mermaid
flowchart LR
    X["Input text (384 tok)"] --> ENC["DeBERTa-v3-xsmall Encoder"]
    ENC --> H1["Primary head (2-class: benign/attack)<br/>Focal Loss (γ=1.5) + Label Smoothing (0.015)<br/>× sample weight w (hard benign / residual / long-tail)"]
    ENC --> H2["Auxiliary multi-label head (13 independent languages)<br/>Binary Cross-Entropy (weight 0.30)"]
    H1 --> LOSS["Total loss = primary loss + 0.30 × language aux loss<br/>(strict FP32 compute + H100 TF32 to prevent NaN)"]
    H2 --> LOSS
```

1. **Focal Loss ($\gamma = 1.5$) — "Skip the easy questions, drill the mistakes"**:
   - Easy examples the model already gets right with 99% confidence have $(1 - p_t)^{1.5} \approx 0$, focusing gradient updates on ambiguous gray-zone examples.
2. **Label Smoothing (`0.015`) — "Leave 1.5% humility to eliminate threshold cliffs"**:
   - Hard `0/1` targets push neural networks to extreme confidence (piling scores at `0.0001` and `0.9999`, which caused `v2` to jump off a cliff between `0.034` at 0.5% FPR and `0.980` at 0.1% FPR).
   - Smoothing targets to `0.0075 / 0.9925` raises the floor of raw training loss slightly, **yet produces a much smoother probability distribution**, making gray-zone cascade thresholds far easier to tune.
3. **13-language multi-task head + 8 long-tail language up-weighting (`×1.35`)**:
   - Supervising all 13 attack languages forces the model to learn underlying syntax; 8 rarer languages (`deser / ssrf / code / lookup / ldap / xpath / template / nosql`) were up-weighted by `1.35×`. Later ablations showed removing this (together with residual weighting) caused no measurable drop.

---

## Algorithm 4: Two-Round "Fill-the-Gaps" Loop (`wafi-semantic` Residual Weighting + Super-Hard Negative Mining)

```mermaid
flowchart LR
    subgraph P1["Before Round 1: Residual Complementarity with Deterministic Engine (wafi-ml tag-residual)"]
        GW["Real wafi-gateway<br/>(wafi-semantic)"] -->|"Full scan of 208,621 unique training values"| RW["3,675 missed attacks → weight ×2.2<br/>751 benign FPs → weight ×2.5"]
    end
    RW --> R1["Teacher Round 1 training (3 Epochs)"]
    R1 --> MINE["Before Round 2: Super-Hard Negative Mining<br/>Scan 100,000 unseen benign traffic values across all surfaces"]
    MINE -->|"Found only 97 values with p ≥ 0.20 (0.097%)"| R2["Teacher Round 2 low-LR fine-tuning<br/>(97 hard negatives ×2.5 + original train replay)"]
    R2 --> EXP["Export Teacher"]
```

- **Intent of residual complementarity**: Online AI supplements `wafi-semantic` rather than replacing it. Scanning the training set through the real `wafi-gateway` ahead of time focuses capacity on the `5.89%` of attacks `wafi-semantic` misses and the `0.514%` of benign values it false-positives on. **Measured result:** single-seed ablation showed no clear benefit; see [Document 04](./04-iterations-and-lessons.md#5-changing-one-thing-at-a-time-which-techniques-actually-help).
- **Intent of super-hard negative mining**: After 3 epochs, scanning 100,000 unseen benign traffic values pulls out the **97 most attack-like benign strings** for 1 low-learning-rate refinement epoch.

---

## Algorithm 5: Student — A Tokenizer-Free Small Model (`v4` Onward)

> `v5` and `v6` keep this exact architecture and training recipe, changing only the dataset.

Student slices text into 2–5 byte n-grams, looks up an embedding vector for each n-gram in a hash table, pools them, and scores the pooled representation with a tiny neural network.

```mermaid
flowchart LR
    IN["Field value"] --> N["① Normalize<br/>Decode URL / HTML / JSON escapes<br/>strip comments, collapse whitespace, lowercase"]
    N --> W["② Windowing<br/>128-byte windows, 64-byte overlap"]
    W --> H["③ Hash lookup<br/>Hash each 2–5 byte n-gram<br/>into one of 65,536 buckets"]
    H --> P["④ Pool<br/>Sum ÷ √n-gram count, concatenated with elementwise max"]
    P --> M["⑤ Tiny MLP scorer"]
    M --> X["⑥ Max score across all windows"]
```

`v4` introduced four key design choices, each addressing a real failure mode we hit:

### 1. Default to benign when there is no evidence

Older versions gave ordinary short words like `Foo`, `self`, and `admin` scores as high as `0.98`. Two issues combined to cause this:

- N-grams unseen during training remained at **random initialization**;
- Post-pooling **length normalization** then amplified that random noise into a full-strength signal.

`v4` initializes embeddings near zero and divides only by √(n-gram count) without length normalization. Unseen n-grams contribute almost nothing, so unknown inputs default naturally to "benign." This single fix also cured wild score swings across random seeds.

### 2. Hide attacks inside noise during training

Half of all training samples (both attack and benign) have ordinary words, other benign values, or random characters randomly spliced around them, regenerated every epoch. This teaches the model to look only for attack fragments regardless of surrounding text.

> **Both classes must receive noise.** Adding noise only to attacks teaches the model that "noise = attack."

### 3. Smaller windows: push attacker-appended words into other windows

Appending ordinary words to an attack dilutes bag-of-n-grams features. Shrinking the window to 128 bytes pushes appended padding words into **other windows**, leaving the window containing the attack intact.

### 4. Score the same way during training and inference

A field's score is the maximum across all its windows, and training directly optimizes that maximum. Older versions randomly labeled a single window from a long attack as "attack," even when that window contained no attack bytes—teaching the model to make mistakes.

### Size and speed

- Model size: `4.16 MiB` (`int8`), `8.03 MiB` (`f16`).
- Latency: single-core C reference implementation, SSE2 only, warm cache, excluding decoding:

| Field length | Latency |
| ---: | ---: |
| 16 bytes | 2.9 µs |
| 40 bytes | 4.0 µs |
| 128 bytes | 8.3 µs |
| 384 bytes | 41 µs |
| 4 KiB | 0.61 ms |
| 16 KiB | 2.5 ms |

The Rust kernel in the gateway has not been written yet. Because adjacent windows overlap by 50%, reusing shared computations can cut long-input latency further.

### Why we stopped using distillation

`v1`–`v3` used Teacher logits to distill into Student. Three-seed comparisons showed no consistent benefit, so `v4` switched to training directly on ground-truth labels, simplifying the pipeline.

---

## Algorithm 6: Long-Content Handling in the Teacher

The Teacher reads at most 384 tokens at once. The older implementation sliced windows at 1,152 bytes, yet 88% of long attack windows exceeded 384 tokens and silently truncated the tail. Windowing is now **token-based** with a 64-token overlap, guaranteeing every token is seen.

---

## Algorithm 7: Calibrating Thresholds Per Request, Not Per Field

A single HTTP request contains many fields; a false positive on any one blocks the whole request. Setting a 0.1% per-field FPR on a 10-field request produces nearly a 1% per-request FPR.

Therefore `wafi-ml evaluate` calibrates thresholds on **whole benign requests** in `val`: first taking the maximum score across all fields in each request, then selecting the threshold that satisfies the request-level FPR budget.

---

> **Previous**: [02. Data Engineering](./02-data-engineering.md) · **Next**: [04. Iteration Retrospective (`v1 → v6`): Real Scores, Corrections, and Lessons](./04-iterations-and-lessons.md)

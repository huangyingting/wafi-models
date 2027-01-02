# 01. Overall Architecture: Why WaFi Uses a "Three-Stage Security Checkpoint"

**English** · [中文](zh/01-architecture.md)

> **Prerequisites**: No AI or deep-learning background required. This chapter explains in plain engineering terms why traditional WAFs need AI, why you cannot put an LLM directly on the request path, how a three-stage funnel balances high accuracy with microsecond throughput, and how the three repositories divide responsibilities.

---

## 1. The Traditional WAF Dilemma

Engineers building Web Application Firewalls (WAFs) have long been caught between two conflicting realities:

1. **Regex rules alone (such as the classic OWASP CRS)**:
   - **Strengths**: Microsecond latency and complete predictability.
   - **Weaknesses**: Rules can only recognize **known ways of writing an attack**. If an attacker slightly alters SQL concatenation, applies JSON `\u007b` escaping, or exploits a newly disclosed vulnerability, rules can miss it. Conversely, tightening rules triggers widespread false positives on ordinary browser tracking cookies and developer prose (in our measurements on `wafi-datasets`, standard CRS had a **40%–52%** false-positive rate on hard benign cookies).

2. **What about calling a Large Language Model (LLM) or cloud decision API directly as a WAF?**
   - **Strengths**: Strong semantic understanding that handles unusual obfuscation and edge cases.
   - **Weaknesses**: **Far too slow and expensive.** A single call easily takes **500 ms (0.5 s)** and requires costly GPUs. Loading a single ordinary web page fires 20–50 HTTP requests—a high-concurrency gateway simply cannot queue every request behind half a second of inference.

> **Core takeaway**: Rules alone cannot keep up with obfuscation and novel exploits, while LLMs alone cannot survive gateway concurrency. The leading industry architecture (such as Cloudflare WAF Attack Score) is a **fast-to-slow tiered cascade**.

---

## 2. WaFi's Solution: An Airport-Security-Style "Three-Stage Funnel"

Think of airport security: subjecting every traveler to a 30-minute manual inspection would bring the airport to a halt. Instead, screening is split into **ID verification → metal detector → X-ray quick scan → specialist manual review**. WaFi's request inspection pipeline follows the exact same tiered funnel:

```mermaid
flowchart TB
    REQ["Incoming HTTP request at WaFi gateway"] --> L0

    subgraph L0["Layer 0: Deterministic Boundary (&lt; 5 µs, never guessed by AI!)"]
        C0["• OpenAPI ApiContract: business authorization boundary (readOnly / BOPLA / IDOR ownership checks)<br/>• Protocol validity checks + bounded canonical decoding (URL / HTML / JSON \\uXXXX / Base64 / Hex)"]
    end

    L0 --> L1

    subgraph L1["Layer 1: Deterministic Semantic Parser wafi-semantic + CRS (~10–50 µs)"]
        C1["• Parses 13 languages like a real compiler (SQL / XSS / Shell / Path / ...)<br/>• Primary line of defense: 90.0% recall and 0.23% FPR on blazehttp<br/>• Largely unaffected by mixed casing, appended words, and similar rewrites"]
    end

    L1 -->|"Remaining suspicious / obfuscated / unknown payloads"| L2A

    subgraph L2A["Layer 2a: Small Student Model (~4–8 µs on short fields, C reference implementation)"]
        C2A["• Only 4.2 MiB (int8), no GPU, no tokenizer<br/>• Outputs a 0..100 continuous risk score + 13 independent language sub-scores<br/>• Supplementary only: easily bypassed by rewrites when used standalone"]
    end

    L2A -->|"Very low score (~96%)"| ALLOW["✅ Allow to upstream"]
    L2A -->|"Very high score (~3%)"| BLOCK["🛑 Block (403)"]
    L2A -->|"Only ~1.0% uncertain gray zone"| L2B

    subgraph L2B["Layer 2b: Deep-Learning Final Review wafi-classifier Teacher (5–9 ms, pure Rust CPU)"]
        C2B["• DeBERTa-v3-xsmall (22M parameters, 300× smaller than a 7B LLM)<br/>• Full contextual semantic judgment (e.g., separating 'ticket quoting an attack' from a real attack)"]
    end

    L2B -->|"p &lt; threshold"| ALLOW
    L2B -->|"p ≥ threshold"| BLOCK
```

### Checking the Latency Budget: How Do We Get Both "LLM-Grade Judgment" and "Firewall Speed"?

| Layer | Latency scale | Analogy | What problem it solves |
| --- | --- | --- | --- |
| **Layer 0 `ApiContract`** | `< 5 µs` | Boarding pass & ID check | Business authorization bypasses (a regular user smuggling `paid=true` or reading another user's order)—**authorization is never guessed by AI** |
| **Layer 1 `wafi-semantic`** | `~10 µs` | Metal detector | Deterministic syntax-level attacks (very low FPR, fully explainable) |
| **Layer 2a `Student` (4.2 MiB `int8`)** | ~4–8 µs on short fields (C reference implementation; Rust kernel not written yet) | X-ray quick scan | Catches part of the attacks missed by the semantic engine. **Easily bypassed standalone; cannot serve as the primary defense** (see [Document 04](./04-iterations-and-lessons.md#6-v4-the-first-genuine-gain-after-fixing-the-exam)) |
| **Layer 2b `Teacher` (`wafi-classifier`)** | `5–9 ms` | Security specialist | Reviews only the **~1.0% uncertain gray zone** (such as a support ticket pasting `<script>alert(1)</script>` from a bug report) |

In offline simulation on `blazehttp`, the strict operating point escalates only `1.02%` of fields to the Teacher; however, the balanced tier escalates `22.9%` of fields on `httpparams`, so compute cost varies widely with traffic mix. The full cascade has not yet been benchmarked end to end inside the Rust gateway.

---

## 3. Why Output a "0–100 Continuous Risk Score + 13-Language Multi-Label Scores" Instead of Yes/No?

When newcomers build security classifiers, they often output a binary `0` or `1` with a hard `0.5` cutoff. In real production traffic, **a fixed `0.5` threshold is almost guaranteed to fail**:

- Payment and login endpoints can tolerate occasional step-up challenges and need a lower threshold;
- Developer documentation, forums, and support-ticket endpoints naturally carry code and HTML snippets and require a higher threshold;
- Alerting "attack" without identifying **which attack language** fired leaves security operators unable to triage incidents or write targeted exceptions.

Both WaFi model tiers therefore follow the **Cloudflare WAF Attack Score paradigm**:
1. **Strictly probability-calibrated `0..100` continuous risk score**: Each route, action (audit-only alert / interactive challenge / direct block), and HTTP surface (`uri_path / query / body_arg / header / cookie`) can configure its own threshold;
2. **13 independent multi-label attack-language sub-scores**: Simultaneously outputs independent probabilities for `SQL / XSS / Shell / Path / Lookup(Log4j) / Template(SSTI) / NoSQL / SSRF / XML(XXE) / Deser / LDAP / XPath / Code`, flagging every component of polyglot payloads (such as combined SQLi + XSS) in a single pass.

---

## 4. How the Three Repositories Divide Responsibilities

```mermaid
flowchart LR
    DS["huangyingting/wafi-datasets<br/>(public · zero PyTorch)"] -->|"Publishes dataset snapshots<br/>to public HuggingFace"| MD["huangyingting/wafi-models<br/>(public · GPU training &amp; distillation)"]
    MD -->|"Exports .safetensors weights<br/>+ calibrated threshold JSON"| GW["huangyingting/wafi<br/>(private · pure Rust SIMD gateway)"]
    GW -.->|"Reverse dispatch<br/>8-engine fair benchmark regression"| DS
```

| Repository | Visibility | Contents | Why it is separate |
| --- | --- | --- | --- |
| **`huangyingting/wafi-datasets`** | Public | Multi-source data cleaning pipeline, anti-shortcut audits, 8-engine fair benchmark suite, public HuggingFace datasets | Zero PyTorch dependencies, fast and lightweight; fully open and reproducible evaluation |
| **`huangyingting/wafi-models`** (this repo) | Public | GPU training, threshold calibration, unified evaluation, adversarial testing, and documentation | Isolates heavy CUDA/PyTorch dependencies; unified home for WAF, Prompt Guard, Agent security, and DLP model families |
| **`huangyingting/wafi`** | Private | Pure-Rust high-performance gateway and zero-dependency SIMD inference engine (`crates/wafi-classifier`) | Keeps production 100% pure Rust with zero Python and zero third-party inference runtimes |

---

> **Next**: [02. Data Engineering: How 1.44M Raw HTTP Requests Were Denoised and Hardened Against Shortcuts](./02-data-engineering.md)

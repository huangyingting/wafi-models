# WaFi Models Documentation Hub

**English** · [中文](zh/README.md)

> **Prerequisites**: This documentation set is written for **backend and security engineers with no ML training background**. No formulas—everything is explained with diagrams, real data examples, and measured numbers.

---

## Current Conclusions

**Training has ended. The best standalone model at detecting attacks is Transformer `k2_splicehard`; the offline-only Teacher is DeBERTa `xsmall`.** These are offline experimental results and have not been released yet; the released model is still [`v6`](../MODEL_CARD.md).

| 3-seed average | Student `t2_pad3` | CNN `u1_k2data` | **Transformer `k2_splicehard`** |
|---|---:|---:|---:|
| Capped score (cap 10), selection half | 92.00 | 93.81 | **94.23** |
| Capped score (cap 10), untouched confirmation half | 87.31 | 86.79 | **91.84** |
| Unseen sources, 13-class macro recall | 88.0% | 88.8% | **91.5%** |
| Short attacks hidden in long content, worst-case recall | 76.5% | 91.4% | **95.0%** |
| Unseen sources, long-attack miss rate | 49.9% | 36.0% | **30.8%** |
| Long-field benign request FPR, selection half | **0.041%** | 0.082% | 0.082% |
| Single-threaded CPU, P95 | **3.45 ms** | 12.12 ms | 11.89 ms |

For the last five rows other than CPU, the FPR budget is 0.5%. In total, 160 recipes were formally compared across 268 training runs.

- **The gains came mainly from data, not the model.** Changing only the benign feeding recipe boosted all three model families by 14 to 23 points; adding layers or attention heads gained at most 0.6 points while exceeding the CPU budget.
- **Not ready for direct blocking yet.** The gateway does not have code to run it yet; a 0.1% FPR budget calibrated on one set of sites becomes 0.21% in practice on another set of sites; and 30.8% of unseen long attacks are still missed.
- **Next steps**: Port it into the gateway in detect-only (logging) mode first, and add attack samples from new sources. Do not keep swapping model architectures on this same dataset.

See [Document 12, Section 1](12-training-playbook.md#1-final-conclusions) for full evidence and details.

---

## I want…, where should I look?

| I want… | Read |
|---|---|
| Just the conclusions and what is usable, in ten minutes | [Document 12](12-training-playbook.md) |
| How the **model** was selected step by step | [Document 13](13-how-we-got-here.md) |
| How the **data** was processed, why, and whether each change helped | [Document 14](14-data-journey.md) |
| To start the next training run | [Document 12, Section 5 checklist](12-training-playbook.md#5-before-starting-a-new-experiment), then [Document 06 checklist](06-troubleshooting-casebook.md#12-checklist-for-the-next-training-run) |
| Deep dive into one model's data, architecture, recipe, and rerun commands | [08 Student](08-student-path.md) · [09 CNN](09-cnn-path.md) · [10 Transformer](10-transformer-path.md) · [11 Distillation & Teacher](11-distillation-and-teacher.md) |
| Why a specific round was tried | [Round-by-round logs](#layer-4-raw-records) |
| To verify a number or re-analyze from a different angle | [`data/`](data/README.md) |
| To look up a term or how scores are computed | [Document 00](00-terms-and-scoring.md) |
| To diagnose suspicious scores | [Document 06 symptom quick-reference table](06-troubleshooting-casebook.md#2-symptom-quick-reference-table) |

---

## Four-Layer Documentation Structure

**Top to bottom goes from high-level to fine-grained. Stop at whichever layer answers your question.**

```mermaid
flowchart TD
    A["<b>Layer 1: Conclusions</b><br/>12 Training Playbook"] --> B["<b>Layer 2: End-to-End Story</b><br/>13 How We Got Here · 14 Data Journey"]
    B --> C["<b>Layer 3: Individual Paths</b><br/>08 Student · 09 CNN · 10 Transformer · 11 Distillation &amp; Teacher"]
    C --> D["<b>Layer 4: Raw Records</b><br/>rounds/ reasoning per round · data/ every test number"]
    E["00 Terms, Exams, and Scoring Rules"] -.->|"Shared across all layers"| B
    F["<b>Background &amp; Earlier Versions</b><br/>01 Architecture · 02 Data · 03 Algorithms · 04 Iterations · 05 Roadmap · 06 Troubleshooting"] -.->|"Earlier history"| B
```

### Layer 1: Conclusions

| Document | Questions answered |
|---|---|
| [**12. Training Playbook**](12-training-playbook.md) | Which model won and why? Which techniques worked and how many points were they worth? What should we stop retrying? Where were our earlier judgments wrong? |

### Layer 2: End-to-End Story

| Document | Questions answered |
|---|---|
| [**13. How We Got Here**](13-how-we-got-here.md) | What did we observe at each step, how did we reason about it, and why did we take the next step? |
| [**14. Data Journey**](14-data-journey.md) | Where did the data come from, which versions were built, what triggered each change, what happened afterward, and how did we decide what to fix next? |

### Layer 3: Individual Paths

| Document | Final champion | Questions answered |
|---|---|---|
| [**08. Student**](08-student-path.md) | `t2_pad3`, 92.00 | How was the training pool organized? Why did scores surge without changing the network? |
| [**09. CNN**](09-cnn-path.md) | `u1_k2data`, 93.81 | How do we leverage a CNN's strengths? Why are long fields hard? |
| [**10. Transformer**](10-transformer-path.md) | `k2_splicehard`, 94.23 | Why could attacks hidden inside long content bypass detection, and how did we fix it? Are more layers and heads worth it? |
| [**11. Distillation & Teacher**](11-distillation-and-teacher.md) | Teacher `deberta-v3-xsmall` | Why didn't teacher-to-student distillation beat the standalone student? Why did DeBERTa jump so much at the exact same size? |

### Layer 4: Raw Records

| Path | Reasoning for every round | Complete numbers for every run |
|---|---|---|
| Student | [rounds/student](rounds/student.md) | [data/student](data/student.md) |
| CNN | [rounds/cnn](rounds/cnn.md) | [data/cnn](data/cnn.md) |
| Transformer | [rounds/transformer](rounds/transformer.md) | [data/transformer](data/transformer.md) |
| Distillation & Teacher | [rounds/distillation](rounds/distillation.md) | [data/distillation](data/distillation.md) |
| Small-scale exploration before formal comparisons | [Document 13, Sections 1 & 2](13-how-we-got-here.md#1-starting-point-comparing-four-models-without-a-clear-answer) | [data/shell](data/shell.md) |

### Shared Reference

| Document | Questions answered |
|---|---|
| [**00. Terms, Exams, and Scoring Rules**](00-terms-and-scoring.md) | What does a term mean? What exams exist? How are scores computed, and what counts as a win? |

### Background and Earlier Versions (`v1`–`v6`)

These documents were written before the four-path exploration and explain the overall architecture and how the released `v6` model was built. **Their scores cannot be directly compared with the numbers above**, because both the exams and the scoring rules changed.

| Document | Questions answered |
|---|---|
| [**01. Architecture: Why WaFi Uses a Three-Stage Security Checkpoint**](01-architecture.md) | Why can't we rely only on regex rules, or jump straight to an LLM? How do the three repositories divide responsibilities? |
| [**02. Data Engineering: How 1.44M Raw HTTP Requests Were Denoised and Hardened Against Shortcuts**](02-data-engineering.md) | What do the 8 types of toxic noise look like, and how were they removed? (For the full journey, see [Document 14](14-data-journey.md).) |
| [**03. Algorithms & Training Principles: 7 Core Techniques Without Formulas**](03-algorithms-and-training.md) | Why decode before scoring? How do DeBERTa, hard benign mining, and Student work? |
| [**04. Iteration Retrospective (`v1 → v6`)**](04-iterations-and-lessons.md) | What changed in each release, did it actually improve, and which earlier conclusions were overturned? |
| [**05. Industry Insights & Roadmap**](05-industry-insights-and-roadmap.md) | What lessons came from industry benchmarks? Note that the roadmap was written around `v6`; **for the model's next steps, follow [Document 12](12-training-playbook.md#1-final-conclusions)**. |
| [**06. Troubleshooting Casebook**](06-troubleshooting-casebook.md) | What should you check first when scores look off? Which bugs did we hit, how were they spotted and fixed, and did the fixes work? |

---

## Companion Reference Files

- [**`MODEL_CARD.md`**](../MODEL_CARD.md): Specifications, benchmark results, intended scope, and limitations of the released `v6` model.
- [**`CONVENTIONS.md`**](../CONVENTIONS.md): Naming conventions for model directories, YAML recipes, checkpoints, and evaluation reports (enforced by CI).
- [**`reports/README.md`**](../reports/README.md): Index of raw JSON evaluation reports.

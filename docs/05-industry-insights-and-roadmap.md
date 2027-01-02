# 05. Industry Insights (Harness JEV), Unified Evaluation Framework, and P0–P3 Roadmap

**English** · [中文](zh/05-industry-insights-and-roadmap.md)

> **Prerequisites**: This chapter places the first four chapters in broader industry context—mapping each takeaway from Harness's December 2026 **JEV 10-scenario security benchmark** (marking what was already solved in `v2/v3` versus upcoming greenfield opportunities), explaining how **security red-teaming and performance benchmarking** converge into one engineering framework, and laying out a concrete **P0 → P3 roadmap**.

---

## 1. Seven Takeaways from Harness's *Evaluating JEV as a Security Control*

Harness benchmarked the dedicated security decision model `jev-1.13` (~500 ms per call) across **10 security scenarios × 1,000 samples each**. Seven findings directly shaped WaFi:

| # | Harness JEV empirical finding | Status | WaFi implementation, measurements, and next steps |
| --- | --- | :---: | --- |
| **1** | A 500 ms model can never be the first hop on the hot path; a microsecond front line + lightweight deep inspection cascade is mandatory | 🔜 Partial | Offline cascade verified; Student's Rust kernel and end-to-end latency are still pending |
| **2** | Never share a universal `0.5` threshold across scenarios (at `0.5`, JEV had 9.4% WAF FPR, 35.8% encoded FPR, and 61.2% prompt-injection FPR) | ✅ Shipped | Strict `val` temperature calibration + **independent per-HTTP-surface thresholds** (`httpparams` reached `99.36% @ 0.00% FPR`); `wafi-llm` will calibrate per channel the same way |
| **3** | Feeding raw encoded traffic misses Base64/Hex attacks while driving benign FPR to 35.8% | ✅ Shipped | 2-round URL + HTML + JSON `\u00XX` + **independent Base64/Hex sub-views combined with `max`** + symmetrically encoded benigns → `97.2%–100%` recall @ `0.0–0.8%` FPR (**45–90×** lower FPR) |
| **4** | Large 8 KiB payloads dilute attacks and inflate benign FPR (90/250 benigns crossed 0.5) | ✅ Major gain | `v4` small windows + noise training lifted recall on attacks hidden in 4 KiB diverse text from 34% to 83.5%, with 0% benign FPR |
| **5** | "Quoting an attack" in support tickets or docs is the #1 false-positive source (JEV flagged 113/113 quoted PI and 23/92 quoted WAF samples) | 🔜 Insufficient evidence | `wafi_hard_benign` added quoted tickets, but the test slice has only 8 examples and resembles training templates |
| **6** | AI cannot replace deterministic authorization (JEV scored `paid=true` at `0.03` and `emailVerified` at `0.02`, while falsely blocking 21/23 legitimate admins) | ✅ Architectural boundary | Syntax obfuscation belongs to the semantic engine and ML; read-only fields (`readOnly`/BOPLA) and tenant ownership (`x-wafi-bind`/IDOR) remain strictly enforced by OpenAPI **`ApiContract`** |
| **7** | **AI Agent security is the highest-leverage new frontier**: **Intent Deviation gating achieved 100% AUC / 99.8% F1**; natural-language indirect injection hijacked more reliably than `"ignore previous instructions"`, and forged delimiters bypassed 91/91 | 🔜 **P2 focus** | Reuse `wafi-classifier` (5–9 ms pure CPU) to build **Prompt Guard + Intent Deviation + Tool-Call Argument Guardrails** for `wafi-llm` |

---

## 2. How to Unify Security and Performance Evaluation? (One Foundation, Three Cadences)

The main WaFi repository's `scripts/bench/eval/` already provides a **5-axis, 28-scenario end-to-end framework** (covering `P1–P8` SLO / head-of-line isolation / 100k-connection memory, `L1–L2` LLM latency, GoTestWAF, WAF-Bypass, WAFFLED, HTTP Garden, Smuggler, h2spec/h3spec) plus the deterministic instruction-count gate `scripts/bench/callgrind-check.sh`. **No rebuild is needed—simply unify security red-teaming and performance benchmarking on this shared topology**:

```mermaid
flowchart TB
    subgraph T0["Tier 0: Per-PR Fast Gate (&lt; 5 min, hard blocker)"]
        A0["• security-audit-tests.sh + crs-conformance (go-ftw ratchet)<br/>• callgrind-check.sh (CPU instructions-per-iter regression guard)<br/>• wafi-models / wafi-datasets unit tests &amp; anti-shortcut audit"]
    end

    subgraph T1["Tier 1: Weekly / Data &amp; Model Updates (free cloud runners)"]
        A1["• wafi-datasets 8-engine fair leaderboard (BlazeHTTP / HttpParams / new CVEs / holdout)<br/>• wafi-models evaluate (same-exam comparison + rewrite &amp; padding tests)<br/>• Recommended addition: unified JSON reporting for GoTestWAF / WAFFLED"]
    end

    subgraph T2["Tier 2: Release / Major Change 4-Rig Full Audit (~112 min)"]
        A2["• scripts/bench/eval/parallel.sh + report.py --compare (5-axis scorecard)<br/>• Performance P1-P8 (SLO capacity, CPU µs/req, p99 with Student+Teacher cascade)<br/>• Protocol &amp; stress: HTTP Garden / Smuggler / slowhttp / h2attack / soak<br/>• Dynamic red-team trio: sqlmap(--tamper) + Schemathesis(OpenAPI/GraphQL) + Garak/Promptfoo(LLM)"]
    end

    T0 --> T1 --> T2
    T2 -.->|"Newly discovered bypass requests<br/>automatically fed back"| FB["wafi-datasets regression generators<br/>(wafi_evasion_synth / wafi_protocol_edge)"]
```

---

## 3. Next Action Plan (P0 → P3 Roadmap)

### ✅ Completed: Fix evaluation, fix labels, expand data, and train through `Student v6`
Unified evaluation, the three new exams (`eval_fresh`, `eval_2026`, `eval_formats`), `v3.2` data, and `Student v6` are all complete; see [Document 04](./04-iterations-and-lessons.md) for results.

### P0: Integrate into the Gateway
1. Implement Student's Rust kernel in the main gateway repo, verify bit-accurate parity against Python, and measure real end-to-end latency.
2. Share repeated computation across overlapping adjacent windows to cut long-payload latency (currently ~2.5 ms at 16 KiB).
3. Deploy in detect-only (logging) mode first to collect anonymized real traffic—the single biggest data gap today.

### P1: Close Remaining Weaknesses
1. Lower rewrite bypass rates, focusing on attacks with appended ordinary words. `v6` improved over `v5` (37.9% → 32.0%), yet roughly a third still slip past.
   Simultaneously compress repetitive templates in older data: most training attacks come from two sources with many near-clones varying only in tag names or column counts.
   Prepare a fresh exam as well: `eval_2026` has already scored `v6` twice and is no longer suitable for final claims.
2. Fix `wafi-semantic` false positives: on the new exam, 5.07% of benign requests were blocked, 87% of them from `shell.command_substitution` flagging inline Markdown backtick code as shell command substitution.
3. Retrain the Teacher only if it proves measurable incremental detection on top of Student.

### P2: Extend `wafi-models` to AI Agent Security (Powering `wafi-llm`)
1. **`src/wafi_models/prompt_guard/`**: Cover subtle natural-language indirect prompt injection (tool outputs / RAG document hijacking) and forged delimiter sanitization, with **per-channel thresholds** in `wafi-llm`.
2. **Dedicated `Intent Deviation` & `Tool-Call Safety` small model (built on `DeBERTa-v3-xsmall`)**:
   - Input format: `USER_INTENT: <user prompt> [SEP] TOOL_CALL: <tool name + args JSON>`;
   - Use `wafi-classifier`'s `5–9 ms` pure-CPU inference to intercept unauthorized or intent-deviating actions before forwarding Agent tool calls, verified with automated **Garak / Promptfoo** red-teaming.

### P3 (Ongoing): Automated Flywheel and Versioned Distribution
1. **HF Model Hub versioned releases**: Publish gate-verified `.safetensors` weights + calibrated threshold JSON via `wafi-ml publish-hf` with SHA-256 verification.
2. **Anonymized online gray-zone feedback loop**: Periodically feed anonymized gray-zone traffic and operator-corrected labels back into `wafi-datasets`, `tag-residual`, and hard-negative mining so **false positives keep falling and new CVEs are absorbed faster**.

---

> **Previous**: [04. Iteration Retrospective](./04-iterations-and-lessons.md) · **Next**: [06. Troubleshooting Casebook](./06-troubleshooting-casebook.md)

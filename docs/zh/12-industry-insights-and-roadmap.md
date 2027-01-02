# 12. 行业启发（Harness JEV）、统一评测框架与 P0–P3 路线图

[English](../12-industry-insights-and-roadmap.md) · **中文**

> **阅读前提**：本章把前 4 篇放进更广阔的行业坐标——逐条对照 Harness 2026 年 12 月的 **JEV 10 场景安全实测**（标明哪些已在 `v2/v3` 解决、哪些是下一波蓝海），讲清如何将 **安全红队 + 性能压测** 统一到一套工程框架，并给出清晰的 **P0 → P3 落地路线图**。

---

## 一、读 Harness《Evaluating JEV as a security control》的 7 条启发对照

Harness 用 **10 个安全场景 × 每场景 1,000 条样本** 评测了专门的安全决策模型 `jev-1.13`（单次 ~500 ms）。以下 7 条核心结论对 WaFi 影响深远：

| # | Harness JEV 实测发现 | 状态 | WaFi 的落地与实测 / 后续方向 |
| --- | --- | :---: | --- |
| **1** | 500 ms 模型绝不能做热路径第一跳，必须微秒级前哨 + 轻量深检级联 | 🔜 部分 | 离线级联已验证；Student 的 Rust 内核和端到端延迟都还没有 |
| **2** | 绝不能全场景共用 `0.5` 阈值（JEV 在 `0.5` 上 WAF 误报 9.4%、编码 35.8%、PI 61.2%） | ✅ 已落地 | 严格 `val` 温度校准 + **按 HTTP 通道独立阈值**（`httpparams` 达 `99.36% @ 0.00% FPR`）；未来 `wafi-llm` 同样分通道标定 |
| **3** | 直接喂编码流量既漏 Base64/Hex 攻击又把良性误报打到 35.8% | ✅ 已落地 | 2 轮 URL + HTML + JSON `\u00XX` + **Base64/Hex 独立子视图取 `max`** + 对称编码良性 → `97.2%–100%` 检出 @ `0.0–0.8%` FPR（误报低 **45–90×**） |
| **4** | 8 KiB 大负载会稀释攻击、放大良性误报（90/250 良性反超 0.5） | ✅ 大幅改善 | `v4` 用小窗口和噪声训练：藏进 4 KiB 多样文本的攻击检出率从 34% 升到 83.5%，正常文本误报 0% |
| **5** | 工单/文档“引用攻击”是最大误报源（JEV PI 引用 113/113、WAF 引用 23/92 全误报） | 🔜 证据不足 | `wafi_hard_benign` 加入了引用工单，但测试只有 8 条，且与训练模板相似 |
| **6** | AI 替代不了确定性授权（JEV 对 `paid=true` 仅打 `0.03`、`emailVerified` `0.02`，且误拦 21/23 合法管理员） | ✅ 架构确认 | 语法混淆归语义引擎和 ML，业务字段只读（`readOnly`/BOPLA）与租户归属（`x-wafi-bind`/IDOR）永远由 OpenAPI **`ApiContract`** 死守 |
| **7** | **AI Agent 安全是最值钱的新战场**：**意图偏离门禁（Intent Deviation）AUC 高达 100% / F1 99.8%**；纯自然语言间接注入比 `"ignore previous instructions"` 劫持率更高，且伪造分隔符漏报 91/91 | 🔜 **P2 重点** | 复用 `wafi-classifier`（5–9 ms 纯 CPU）为 `wafi-llm` 构建 **Prompt Guard + Intent Deviation + Tool-Call 参数护栏** |

---

## 二、安全与性能如何统一评测？（一套底座，三档节奏）

WaFi 主仓的 `scripts/bench/eval/` 已经具备**5 轴 28 场景端到端框架**（含 `P1–P8` SLO/队头隔离/10 万连接内存、`L1–L2` LLM 延迟、GoTestWAF、WAF-Bypass、WAFFLED、HTTP Garden、Smuggler、h2spec/h3spec）以及 `scripts/bench/callgrind-check.sh` 确定性指令数门禁。**无需重建，只需按如下统一拓扑把安全红队与性能压测彻底收敛在一起**：

```mermaid
flowchart TB
    subgraph T0["Tier 0：每次 PR 快门禁（< 5 分钟，硬阻断）"]
        A0["• security-audit-tests.sh + crs-conformance (go-ftw 棘轮)<br/>• callgrind-check.sh（CPU 每迭代指令数防退步）<br/>• wafi-models / wafi-datasets 单元测试与防作弊审计"]
    end

    subgraph T1["Tier 1：每周 / 数据与模型更新（云端免费 Runner）"]
        A1["• wafi-datasets 8 引擎公平榜单 (BlazeHTTP / HttpParams / 新 CVE / holdout)<br/>• wafi-models evaluate（同卷对比 + 改写与填充测试）<br/>• 建议新增：GoTestWAF / WAFFLED 统一 JSON 上榜"]
    end

    subgraph T2["Tier 2：发版 / 重大改动 4-Rig 全量终审（~112 分钟）"]
        A2["• scripts/bench/eval/parallel.sh + report.py --compare（5轴记分卡）<br/>• 性能 P1-P8（接入 Student+Teacher 级联后的 SLO 容量、CPU µs/req、p99）<br/>• 协议/抗压：HTTP Garden / Smuggler / slowhttp / h2attack / soak<br/>• 补齐动态红队三件套：sqlmap(--tamper) + Schemathesis(OpenAPI/GraphQL) + Garak/Promptfoo(LLM)"]
    end

    T0 --> T1 --> T2
    T2 -.->|"新发现绕过原始报文<br/>自动沉淀回流"| FB["wafi-datasets 回归生成器<br/>(wafi_evasion_synth / wafi_protocol_edge)"]
```

---

## 三、下一步行动计划（P0 → P3 落地路线图）

### ✅ 已完成：修评测、修标签、扩数据、训练到 `Student v6`
统一评测、`eval_fresh`、`eval_2026` 和 `eval_formats` 三份新考卷、`v3.2` 数据和 `Student v6` 都已完成，结果见 [11 篇](./11-iterations-and-lessons.md)。

### P0：接入网关
1. 在主仓写 Student 的 Rust 内核，与 Python 侧逐值对齐，并实测端到端延迟。
2. 合并相邻窗口的重复计算，降低长内容的耗时（目前 16 KiB 约 2.5 ms）。
3. 先以"只记录、不拦截"的方式上线，收集脱敏的真实流量。这是目前最缺的数据。

### P1：继续补弱点
1. 降低改写后的绕过率，重点是在攻击后追加普通单词。`v6` 比 `v5` 好一些（37.9% → 32.0%），但仍有约三成能绕过。
   同时压缩旧数据里的重复写法：训练攻击的大部分来自两个来源，很多只是换标签、换列数。
   再准备一份全新的考卷：`eval_2026` 已经给 `v6` 打过两次分，不适合再用来下结论。
2. 修 `wafi-semantic` 的误报：新考卷上 5.07% 的正常请求被拦，其中 87% 来自 `shell.command_substitution`，Markdown 反引号里的行内代码被当成了命令替换。
3. 只有证明 Teacher 能在 Student 之上多抓攻击，才重新训练它。

### P2：把 `wafi-models` 扩展到 AI Agent 安全（赋能 `wafi-llm`）
1. **`src/wafi_models/prompt_guard/`**：覆盖自然语言隐蔽间接注入（工具返回值 / RAG 文档劫持）与伪造分隔符清理，在 `wafi-llm` 支持**按输入通道独立阈值**。
2. **`Intent Deviation` & `Tool-Call Safety` 专用小模型（基于 `DeBERTa-v3-xsmall`）**：
   - 输入 `USER_INTENT: <用户原话> [SEP] TOOL_CALL: <工具名 + 参数 JSON>`；
   - 利用 `wafi-classifier` `5–9 ms` 纯 CPU 能力在转发 Agent 工具调用前拦截越权/偏离意图动作，并用 **Garak / Promptfoo** 自动化红队验收。

### P3（持续演进）：自动化飞轮与版本化分发
1. **HF Model Hub 版本分发**：通过 `wafi-ml publish-hf` 附带 SHA-256 校验发布经门禁验收的 `.safetensors` + 校准 JSON。
2. **线上灰区脱敏回流闭环**：网关在线灰区与运维标错样本定期脱敏回灌 `wafi-datasets` 与 `tag-residual` + 难负样本挖掘，做到**越跑误报越低、新 CVE 跟进越快**。

---

> **上一篇**：[11. 迭代复盘](./11-iterations-and-lessons.md) · **下一篇**：[13. 训练排错实录](./13-troubleshooting-casebook.md)

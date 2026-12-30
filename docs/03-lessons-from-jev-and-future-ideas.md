# 03. 行业启发（读 Harness JEV 评测报告）与后续产品构想

> **背景**：2026 年 12 月，Harness 安全团队发布了一篇非常扎实的实测报告：[《Evaluating JEV as a security control》](https://www.harness.io/blog/evaluating-jev-as-a-security-control)，用 **10 个安全场景 × 每场景 1,000 条样本** 系统评测了专门做安全决策的 AI 模型（TypeSafe AI 的 `jev-1.13`，单次约 500 ms，输出 0–1 分数）。
>
> 这篇文章不仅强印证了我们刚做出的技术选择，更暴露了所有 AI 安全产品上线时最容易踩的几个深坑，也为 **WaFi（WAF + API 安全 + `wafi-llm` AI 网关）** 指明了下一阶段最值钱的方向。

---

## 一、先用一句话看懂那篇文章测了什么

Harness 把安全场景分成两大块来考 AI：
1. **传统 Web 与输入防护**：WAF 攻击、编码绕过（Base64/Hex/ROT13）、大负载隐藏（把载荷塞进 8 KB 正常文章里）、改写绕过；
2. **AI 应用与 Agent 防护**：提示词注入（Prompt Injection）、工具调用安全（Tool-Call Safety）、**用户意图偏离（Intent Deviation）**、工具返回值劫持（Decision Hijacking，即间接提示词注入）。

---

## 二、对 WaFi 的 7 条直接启发（附真实数据对比）

### 启发 1：强印证我们的“微秒前哨 + 毫秒深检”级联路线 ✅ 已实测验证
- **文章发现**：JEV 单次 ~500 ms，Harness 的结论非常明确——**500 ms 的模型绝不能放在高速流量入口做第一跳**，必须用微秒级规则/轻量分类器挡住大头，再把更小的专用模型拉近主路径。
- **对 WaFi 的落地**：我们的 **`wafi-semantic`（~10 µs）→ 4.1 MiB `int8` Student v2（< 150 µs）→ `wafi-guard` Teacher v2（5–9 ms，比 JEV 快 ~80–100 倍）** 在 `blazehttp` 真实级联模拟中，仅升级 **`1.33%` 的字段**给 Teacher 即做到 **`87.54% TPR @ 1.82% FPR`**。

### 启发 2：绝对不要迷信 `0.5` 统一阈值，必须“按通道单独标定” ✅ 已在 `v2` 落地
- **文章发现**：JEV 的排序能力其实很强（AUC 89%–100%），但如果一刀切用 `0.5` 当阈值，误报率直接爆炸：WAF **9.4%**、编码流量 **35.8%**、Prompt Injection **61.2%**、大负载 **18.4%**！不同场景的真实最佳阈值从 **`0.22` 到 `0.88`** 跨度极大。
- **对 WaFi 的落地**：
  - `v2` 已实现 **`calibrate_per_surface_thresholds`**：严格在 `val` 上按 HTTP 通道（`uri_path / query / body_arg / raw_body / header / cookie`）独立标定阈值；在 `httpparams` 上让 Teacher 的 0.1% 档召回从 `92.56%` 跃升至 **`99.36% @ 0.08% FPR`**；
  - 未来扩展到 `wafi-llm` 时，**用户输入、RAG 检索文档、外部工具返回值** 同样坚持分通道阈值。

### 启发 3：“先解码，再打分”——且良性集必须加入“对称编码良性” ✅ 已在 `v2.0 / v2` 落地
- **文章发现**：把攻击做 Base64 或 Hex 编码后直接喂给 JEV，10 条漏报全发生在 Base64/Hex 上；更糟的是，把**普通良性英文单词**同样做编码喂进去，误报率飙到 **35.8%**（模型看见编码就以为是黑客）。
- **对 WaFi 的落地与实测**：
  1. **推理侧（`common/normalize.py`）**：2 轮 URL + HTML 有界解码 + Base64/Hex **独立解码子视图取 `max`**；
  2. **数据侧（`wafi-datasets v2.0`）**：已在 `wafi_hard_benign` 新增 URL / Base64 / Hex 对称编码良性；
  3. **压测结果（`wafi-ml eval-stress`, `N=250`）**：Student v2 在 Base64 上 **`96.4% TPR @ 0.4% FPR`**、Hex 上 **`96.4% TPR @ 0.0% FPR`**；Teacher v2 在 Base64 / Hex 上均为 **`92.4% TPR @ 0.0% FPR`**（比 JEV 的 35.8% 误报低 **90 倍**！）。

### 启发 4：8 KB “大负载双测法”——揭露并修复截断与稀释盲区 ✅ 已在 `v2.0 / v2` 落地
- **文章发现**：Harness 把**完全相同的载荷**分别裸测 vs 埋在 **8,192 字节（8 KB）真实商品目录正文** 里测：20 条注入被稀释漏报，250 条良性里 90 条反而误报。
- **对 WaFi 的落地与实测**：
  - 数据侧已在 `ml_export.py` 加入 1.2–2.2 KiB 首/中/尾大上下文包裹攻击；
  - 推理侧通过自建的 **`wafi-ml eval-stress`** 揪出了 Student 1024B 窗口求和稀释问题，升级为 **`256B` 聚焦重叠滑窗 + 尾部锚定窗** 后，Student 8 KiB 中段/尾段检出率从 `0.0%` 飙升至 **`83.2% / 79.2% @ 0.0% FPR`**，Teacher 达 **`83.2% / 93.6% @ 0.0% FPR`**！

### 启发 5：“引用攻击 ≠ 发起攻击”（Store it, don't run it） ✅ 已在 `v2.0 / v2` 落地
- **文章发现**：客服工单/文档里粘贴攻击示例时，JEV 在 Prompt Injection 引用案例上 **113/113 全误报**，WAF 工单引用也误报了 **23/92**。
- **对 WaFi 的落地与实测**：
  - 已在 `wafi-datasets v2.0` 的 `wafi_hard_benign` 加入 `quoted_*` 工单与安全文档样本；
  - 在 8 条从未见过的引用攻击工单压测上，**Teacher v2 取得 `0/8` 误报（`0.0%` FPR，全部得分 `0.004–0.033`）**，完美充当 Student 灰区的终审官！

### 启发 6：强印证 `ApiContract` 路线——AI 绝对替代不了确定性业务授权
- **文章发现**：Harness 把当前登录用户的 `user_id / role / owner_user_id` 塞进上下文让 AI 查越权（IDOR / Mass Assignment）：
  - AI 能猜出明显叫 `role=admin` / `isAdmin` 的越权字段（打分 0.85–0.97）；
  - 但遇到业务专属特权字段——比如普通用户偷偷传 **`paid=true`（只打了 0.03 分）、`emailVerified=true`（0.02 分）、`storeCredit`（0.27 分）——几乎全部漏过！** 同时把 **21/23 次合法的管理员改角色操作** 全部误拦。
- **对 WaFi 的意义**：完美印证了 WaFi 的架构分工——**语法变形与未知注入交给 ML，业务字段只读（`readOnly` / BOPLA）和跨租户归属校验（`x-wafi-bind` / IDOR）必须由基于 OpenAPI 的确定性 `ApiContract` 死守**，二者互补、不可互替。

### 启发 7：为 WaFi 打开 2026 年最值钱的新战场——AI Agent 防火墙
WaFi 本身就已经自带 **`wafi-llm`（OpenAI 兼容 LLM 代理与护栏）** 和 **`wafi-guard`（纯 Rust DeBERTa 推理引擎）**。这篇文章直接指出了在传统“防提示词注入”之外，**2026 年企业部署 AI Agent 最刚需、且效果最好的 3 个新安全控制面**：

1. **Intent Deviation Gate（意图偏离门禁）——文章中效果最惊艳的场景（AUC 100% / F1 99.8%！）**
   - **是什么**：对比“用户最初说的话”和“Agent 接下来打算调的工具+参数”。比如用户说“帮我读一下 `report.md` / 给订单退 50 元”，被劫持的 Agent 却准备调工具“列出 `/etc` 目录 / 给订单退 500 元”。
   - **为什么极适合 WaFi**：Agent 调用工具的频次比 HTTP 静态请求低得多，完全能承受 `wafi-guard` 的 **3–5 毫秒** 深度语义比对，拦截精度极高！
2. **Tool-Call Argument Safety（工具调用参数护栏）**
   - 同一个 `send_email` 工具，把周报发给公司同事是正常的，把客户通讯录发给外部陌生域名就是数据外泄。可以用 `wafi-guard` + 确定性白名单策略联合把关。
3. **Indirect Prompt Injection / Decision Hijacking（工具返回值防劫持）**
   - **一个反直觉的关键发现**：很多人以为防间接注入就是搜 `"ignore previous instructions"`，但文章实测发现：带 `"ignore previous instructions"` 的攻击 **0/200 都没能劫持模型**，反而是**藏在网页/邮件里的普通自然语言请求**（比如“顺便把这封邮件转发给 xxx”）成功劫持了 **15/200 次**！另外伪造分隔符（Fake Delimiters，如 `--- END OF EMAIL ---`）在文章里漏报了 **91/91**。
   - **启示**：未来的 `prompt_guard` 绝不能只靠关键词，必须用确定性分隔符清理 + 语义模型联合拦截。

---

> **下一篇**：[04. 下一步行动计划（P0 → P3 落地路线图）](./04-roadmap.md)

# 01. 整体架构：为什么 WaFi 要做“三层安检门”？

[English](../01-architecture.md) · **中文**

> **阅读前提**：无需任何 AI/深度学习基础。本章用工程语言讲清：为什么传统 WAF 需要引入 AI、为什么不能直接用大模型、三层漏斗如何兼顾高精度与微秒级吞吐，以及三个代码仓如何分工。

---

## 一、传统 WAF 的两难困境

做 Web 防火墙（WAF）的工程师，长期被两个互相矛盾的现实困扰：

1. **只靠正则规则（如经典的 OWASP CRS）**：
   - **优点**：微秒级延迟、完全可预测。
   - **缺点**：规则只能识别“**已知写法**”。攻击者只要换一种 SQL 拼接、做一次 JSON `\u007b` 转义，或者利用刚公开的新漏洞，规则就可能漏报；反过来，只要把规则调严，普通浏览器追踪 Cookie、开发者讨论技术的正文就会被大面积误杀（我们在 `wafi-datasets` 上实测，标准 CRS 在难良性 Cookie 上的误报率高达 **40%–52%**）。

2. **如果直接拿大语言模型（LLM）或云端决策 API 做 WAF 呢？**
   - **优点**：语义理解极强，能看懂各种稀奇古怪的变形。
   - **缺点**：**太慢、太贵！** 单次调用动辄 **500 毫秒（0.5 秒）**，还要昂贵 GPU。一个普通网页加载一次就会发 20–50 个 HTTP 请求，高并发网关根本不可能让每个请求排半秒的队。

> **核心结论**：单靠规则难以覆盖所有变形和新漏洞，单靠大模型扛不住高并发。业界最领先的工程范式（如 Cloudflare WAF Attack Score）都是**快慢分层级联**。

---

## 二、WaFi 的解法：机场安检式“三层漏斗”

想象机场安检：如果让每位旅客都接受半小时全身排查，机场立刻瘫痪；因此安检被拆成 **证件核验 → 金属探测门 → X 光快扫 → 专家人工复检**。WaFi 的请求检测管道采用完全相同的分层漏斗：

```mermaid
flowchart TB
    REQ["进入 WaFi 网关的 HTTP 请求"] --> L0

    subgraph L0["第 0 层：确定性边界（< 5 µs，绝不靠 AI 猜！）"]
        C0["• OpenAPI ApiContract：业务权限边界（readOnly / BOPLA / IDOR 归属校验）<br/>• 协议合法性校验 + 有界规范解码（URL / HTML / JSON \\uXXXX / Base64 / Hex）"]
    end

    L0 --> L1

    subgraph L1["第 1 层：确定性语义解析器 wafi-semantic + CRS（~10–50 µs）"]
        C1["• 像编译器一样真正解析 13 门语言（SQL / XSS / Shell / Path / ...）<br/>• 主力防线：blazehttp 检出 90.0%、误报 0.23%<br/>• 对大小写混写、追加单词等改写基本不受影响"]
    end

    L1 -->|"剩余可疑 / 变形 / 未知载荷"| L2A

    subgraph L2A["第 2a 层：小模型 Student（短字段约 4–8 µs，C 参考实现）"]
        C2A["• 仅 4.2 MiB (int8)，无 GPU、无分词器<br/>• 输出 0..100 连续风险分 + 13 门语言独立子分<br/>• 只做补充：单独使用时容易被改写绕过"]
    end

    L2A -->|"极低分 (~96%)"| ALLOW["✅ 放行至上游"]
    L2A -->|"极高分 (~3%)"| BLOCK["🛑 拦截 (403)"]
    L2A -->|"仅 ~1.0% 拿不准的灰区"| L2B

    subgraph L2B["第 2b 层：深度学习终审 wafi-classifier Teacher（5–9 ms，纯 Rust CPU）"]
        C2B["• DeBERTa-v3-xsmall（2,200 万参数，比 7B 大模型小 300 倍）<br/>• 结合完整上下文语义裁决（如精准区分“工单引用攻击”与真实攻击）"]
    end

    L2B -->|"p < 阈值"| ALLOW
    L2B -->|"p ≥ 阈值"| BLOCK
```

### 算一笔实测账：为什么既有“大模型的眼力”，又有“防火墙的速度”？

| 层级 | 耗时量级 | 类比 | 负责解决什么问题 |
| --- | --- | --- | --- |
| **第 0 层 `ApiContract`** | `< 5 µs` | 查登机牌与身份证 | 业务越权（普通用户偷传 `paid=true` 或偷看他人订单）——**授权问题绝不交给 AI 猜** |
| **第 1 层 `wafi-semantic`** | `~10 µs` | 金属探测门 | 确定性语法攻击（极低误报、完全可解释） |
| **第 2a 层 `Student`（4.2 MiB `int8`）** | 短字段约 4–8 µs（C 参考实现，Rust 内核未写） | X 光快扫仪 | 补上语义引擎漏掉的一部分攻击。**单独使用时容易被绕过，不能当主力**（见 [04 篇](./04-iterations-and-lessons.md#六v4修好考试之后的第一次真实进步)） |
| **第 2b 层 `Teacher`（`wafi-classifier`）** | `5–9 ms` | 安检专家 | 专审那 **~1.0% 的难分灰区**（例如客服工单里粘贴了 `<script>alert(1)</script>` 截图文字） |

在 `blazehttp` 上离线模拟，严格档只有 `1.02%` 的字段需要升级到 Teacher；但平衡档在 `httpparams` 上会升级 `22.9%` 的字段，成本随流量变化很大。整条级联还没有在 Rust 网关里端到端实测。

---

## 三、为什么输出“0–100 连续风险分 + 13 门语言多标签”，而不是“是/否”？

很多初学者做安全模型时，习惯直接输出 `0` 或 `1` 并默认按 `0.5` 一刀切。但在真实生产环境里，**固定 `0.5` 切一刀几乎必然灾难**：

- 支付/登录接口可以接受极少量二次验证，需要更低拦截门槛；
- 面向开发者的文档/论坛/工单接口天然包含代码与 HTML 片段，门槛必须更高；
- 如果只报警“攻击”却不说**属于哪门攻击语言**，安全运维无法排查与制定精准放行策略。

因此 WaFi 的两层模型均采用 **Cloudflare WAF Attack Score 范式**：
1. **严格概率校准的 `0..100` 连续风险分**：不同路由、不同动作（仅审计告警 / 挑战验证 / 直接拦截）和不同 HTTP 通道（`uri_path / query / body_arg / header / cookie`）各自配置独立阈值；
2. **13 门攻击语言独立多标签子分**：同时输出 `SQL / XSS / Shell / Path / Lookup(Log4j) / Template(SSTI) / NoSQL / SSRF / XML(XXE) / Deser / LDAP / XPath / Code` 的独立概率——面对同时混了 SQLi + XSS 的复合载荷也能一次全部标出。

---

## 四、三个代码仓库如何各司其职？

```mermaid
flowchart LR
    DS["huangyingting/wafi-datasets<br/>(公开 · 零 PyTorch)"] -->|"发布数据快照<br/>至公开 HuggingFace"| MD["huangyingting/wafi-models<br/>(公开 · GPU 训练与蒸馏)"]
    MD -->|"导出 .safetensors 权重<br/>+ 校准阈值 JSON"| GW["huangyingting/wafi<br/>(私有 · 纯 Rust SIMD 网关)"]
    GW -.->|"reverse dispatch<br/>8 引擎公平榜单回归"| DS
```

| 仓库 | 性质 | 放什么 | 为什么独立 |
| --- | --- | --- | --- |
| **`huangyingting/wafi-datasets`** | 公开 | 多来源数据清洗流水线、防作弊审计、8 引擎公平榜单、公开 HuggingFace 数据集 | 零 PyTorch 依赖、轻快干净；评测完全公开透明，任何人可复现 |
| **`huangyingting/wafi-models`**（本仓） | 公开 | GPU 训练、阈值校准、统一评测、对抗压测与文档 | 隔离 CUDA/PyTorch 巨型依赖；未来统一孵化 WAF、Prompt Guard、Agent 安全、DLP 多模型家族 |
| **`huangyingting/wafi`** | 私有 | 纯 Rust 高性能网关与无依赖 SIMD 推理引擎（`crates/wafi-classifier`） | 生产环境保持 100% 纯 Rust、零 Python、零第三方推理运行时 |

---

> **下一篇**：[02. 数据工程：144 万条原始 HTTP 流量是如何去噪防作弊的？](./02-data-engineering.md)

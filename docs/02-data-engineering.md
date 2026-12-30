# 02. 数据工程：144 万条原始 HTTP 流量是如何去噪防作弊的？

> **阅读前提**：无需任何 ML 基础。本章总结我们在 `wafi-datasets v1.0 → v1.2 → v2.0 → v2.1` 四轮治理中积累的最宝贵资产：**为什么要先洗数据，我们抓出了哪 8 种“毒噪声”，以及每一种怎么处理。**

---

## 先懂 3 个基础词（20 秒速成）

- **TPR（召回率 / Recall）**：100 个真黑客里抓住了几个（越高越防漏报）。
- **FPR（误报率）**：100 个正常用户里冤枉了几个（WAF 线上生死线通常是 **`≤ 0.1% – 0.5%`**）。
- **ROC-AUC（0.5 ~ 1.0）**：把坏人排在好人前面的综合排序力。**`0.50` = 闭眼抛硬币，`1.00` = 完美分开**。在防作弊审计中，我们要求“只看字段位置或长度来猜答案”的 AUC 必须接近 `0.50`。

---

## 一、为什么说“数据防作弊”比选模型重要 10 倍？

在安全 AI 领域，90% 的“离线 99.9 分、上线全是误报和漏报”都死在 **Shortcut Learning（抄近道 / 作弊学习）**：

> **生活类比**：老师出 1,000 道模拟题，恰好所有坏人照片的背景都是蓝墙、所有好人照片都是白墙。学生根本不用学怎么看人脸，只要看见蓝墙就喊“坏人”，模拟考也能拿 100 分——可一到真实考场（全是白墙），瞬间不及格！

HTTP 流量里到处都是这种“蓝墙”。我们把 144 万条原始请求（12 个公开+自研数据源）按 Medallion 分层流水线处理，并通过了严格的自动化防作弊门禁：

```mermaid
flowchart TB
    S0["Layer 0 原始语料（12 个数据源）<br/>openappsec_legit / WAMM / modsec30d / Nuclei CVE 2000-2026 / CRS / waftester / hf_aiwaf / wafi_hard_benign ..."]
    S1["Layer 1 规范化 Silver（1,442,515 条 HTTP v3 报文）<br/>• 统一解析 HTTP 报文，畸形报文隔离进 quarantine<br/>• 清理 CRS 规则收窄假良性 &amp; 未展开 Go-FTW 宏<br/>• 3.3× 扩容 wafi_hard_benign（2,790 条）"]
    S2["Layer 2a 零泄露切分（盲测盐 wafi-split-v2）<br/>• 按站点/日期/CVE/骨架整组隔离<br/>• 跨源 raw_sha256 去重（优先归高阶评测集）<br/>• train / val / locked_holdout / eval_temporal(2025-26)"]
    S3["Layer 2b Gold ML 字段级提纯（Parquet）<br/>• 跨轨迹 Air-Gap 清除与 4 套外部 Track A 基准重叠值<br/>• 字段级攻击归因 + 禁止普通外链 URL fallback<br/>• 良性值骨架去重（train≤5 / eval≤2）<br/>• 精确 3:5 二进有理数槽位配平 + 1-2 KiB 长上下文包裹"]
    GATE["自动化防作弊门禁（shortcut_audit.json）<br/>• 槽位位置 AUC (holdout &amp; val) = 0.5000 (≤0.60)<br/>• 长度 AUC (train/holdout) = 0.6064 / 0.5503 (≤0.65)<br/>• 匿名哈希 / 样板头误标 / Track A / 值重叠 全部 = 0"]

    S0 --> S1 --> S2 --> S3 --> GATE
```

---

## 二、我们亲手揪出并铲除的 8 种真实“毒噪声”

下面 8 个问题，**每一条都是从我们自己的真实误差日志里抓出来的现行犯**：

### 1. 整包连坐误标（Bag-to-Field Label Noise）—— `v1.2` 铲除
- **真实脏样本**：攻击请求 `GET /login?id=1' OR 1=1--` 里同时带着：
  - `User-Agent: Mozilla/5.0 (Windows NT 6.1; WOW64) ... Chrome/74.0`
  - `Referer: https://portal.finance-analytics.co/reports`
  - `Cookie: SID=g.a000yQhGY0Vo...`
- **危害**：如果把整条请求的 `label=1` 直接赋给所有拆分出来的字段，模型会被教成“看见普通浏览器 UA 和 Referer 就报警”！
- **根治**：实现**字段级攻击归因（`value_has_strong_attack_construct`）**，仅对真正包含攻击语法结构的字段标 `1`，并校正跨类误标（`refine_field_langs`，如修正 WAMM 标成 SSRF 的 XXE）。审计指标 `boilerplate_header_leaks_in_attacks` 归 **`0`**。

### 2. 位置抄近道 & `2e-6` 浮点数尾差奇案（Issue #2）—— `v2.0` 永久根治
- **第一层坑**：真实流量里，攻击集中在 `GET/uri_path` 和 `GET/query`，良性集中在 `GET/cookie` 和 `POST/body_arg`。早期只看 `(method, surface)` 位置不看内容，AUC 高达 **`0.8645`**；同时原始参数名（`param_key`）也能直接泄露数据源（如 `?p=` vs `_ga`），因此默认从 `model_input` 隐藏 `param_key` 并剔除 `Host / Connection / Content-Length / Sec-CH-UA*`。
- **第二层奇案（换盐 `wafi-split-v2` 暴露的数学坑）**：
  原本按浮点比例（约 `1.548`）给每个槽位配平良性后，换新盐时位置 AUC 突然从 `0.527` 飙到 **`0.6753`**！逐槽拆解发现一个极其隐蔽的现象：
  - `('GET', 'uri_path')` 训练攻击率 = `0.392441`
  - `('GET', 'query')` 训练攻击率 = `0.392439`
  - `('POST', 'body_arg')` 训练攻击率 = `0.392435`
  **所有 10 个主槽位其实已经一致到小数点后 5 位！**但整数四舍五入产生 **`0.000002`（百万分之二）** 的尾差——而 **ROC-AUC 是纯排序指标，对任何微小差值零并列容忍**，直接把 2.8 万行 `GET/uri_path` 全排在了 `POST/body_arg` 之上！
- **永久根治**：改用 **精确二进有理数单位配平（`3 条攻击 : 5 条良性`）**——攻击率 `3/8 = 0.375` 在 IEEE-754 二进制浮点里**完全无舍入误差**！极稀有缺良性的孤儿槽位攻击归并到同表面良性充足的槽位中。结果：**在任意盐下，`train_max_slot_rate_deviation == 0.0`，`locked_holdout` 和 `val` 的位置 AUC 严格锁定 `0.5000`！**（由双盐自动化测试门禁守护。）

### 3. 长度抄近道（Length Shortcut）—— `v1.2 → v2.0` 铲除
- **危害**：攻击载荷普遍很短（p90 ~215 字节），良性正文/Cookie 很长（p90 ~875 字节），模型会偷懒按字数猜答案。
- **根治**：限制重复扫描模板骨架（`max_per_payload_skeleton: 5`）；对 15% 的训练攻击做 **200B–2.2 KiB 良性长正文包裹**（分别把攻击藏在文章**开头、中间、末尾**），使 `length_only_train_auc` 降至 **`0.6064`**、`holdout` 降至 **`0.5503`**，并同步提升模型对长正文藏短攻击的抗稀释能力。

### 4. OWASP CRS 回归集的“规则级假良性”与未展开模板宏 —— `v2.0 → v2.1` 铲除
- **真实脏样本**（从 `v1/v2` Top 误报中抓出）：
  - `UNION ALL SELECT NULL,NULL,CONCAT(...)`
  - `() { :;}; /bin/bash -c "curl ..."`（真 Shellshock RCE！）
  - `{{ "union+x+" | repeat 9000 }}%21select`（Go-FTW 框架还没展开的测试宏！）
- **原因**：CRS YAML 测试里的 `no_expect_ids: [932230]` 只表示“**这一条特定规则/PL1 不应命中**”，并不代表请求本身是良性的（很多是 PL2+ 真攻击或由隔壁规则拦住）！
- **根治**：在 `crs_regression.py` 中把 `match_regex` 正确标为攻击，并过滤掉 ~100 条携带真攻击载荷的规则收窄负样本与未展开 `| repeat` 宏。

### 5. Fallback 归因把普通外链 URL 误标成攻击 & `hf_aiwaf` 13 语言钓鱼脏标签 —— `v2.1` 铲除
- **真实脏样本**（从 `v2` Top 漏报中抓出）：
  - `modsec30d` 标成 `shell/sql`：`https%3A%2F%2Fpicturesofmen.bestsexyblog.com`
  - `wamm` 标成 `path`：`%2Fphoto%2F%3Ffbid%3D1278159210986364`、`https://policies.google.com/`
  - `hf_aiwaf` 标成**全部 13 门语言**：`https://ads.attacker-net.info/promo`（钓鱼跳转链接，不是注入！）
- **原因**：早期 fallback 检查把 `%2f` 和 `:/` 当成攻击字符，导致没有强攻击结构的包把普通外链全标成了攻击。
- **根治**：新增 `is_plain_external_url_or_path` 与更严格的 `has_fallback_attack_operator`，并在 fallback 中直接过滤无注入语法的 `hf_aiwaf` 13 语言钓鱼链接。

### 6. 良性集未做骨架去重：50 条克隆模板“劫持”整个 `0.1%` 严格阈值 —— `v2.1` 最大突破！
- **真实脏样本**（在 `v2` Top-8 误报里连占 5 席！）：
  - `select%20*%20from%20x%20where%20a%20%3D%20'{"bp":{"_a1s":"d=AQABBFUz..."}}'`（前端 YQL 遥测查询，仅换末尾随机 token 重复出现几十次）
  - `wss://127.0.0.1:5900/`、`5931`、`63333`（本地桌面客户端 WebSocket，仅换端口号重复几十次）
- **致命后果**：`val` 里有 40,910 条良性，`0.1%` 分位总共只有 **41 个名额**——这几十条几乎一模一样的克隆直接把名额全占满，把 `Teacher v2` 的 `0.1%` 阈值硬顶到 **`0.98015`**，活活把 `blazehttp` 严格档召回压扁到 `55.17%`！
- **根治**：新增 `benign_value_skeleton`（URL 解码 + 屏蔽随机 token/端口/数字），在 `train` 限制同良性骨架 `≤ 5` 条、`val/holdout` 限制 `≤ 2` 条——一举清掉 **`~10,300` 条 `val` 克隆与 `~13,500` 条 `holdout` 克隆**！`Teacher v3` 严格档 `blazehttp` 召回从 `55.17%` 回到 `84.95%`。注意这主要是**阈值恢复正常**：在相同误报率下比较，`v2` 和 `v3` 的 Teacher 没有明显差距。

### 7. 编码偏见 & “引用攻击 ≠ 发起攻击” —— `v2.0 → v2.1` 扩容补齐
- **背景**：现实业务里常出现合法编码（Base64/Hex/URL/Unicode）和合法讨论攻击（客服工单里贴出被拦的 `<script>alert(1)</script>` 或 SQL 教程）。
- **根治**：把自研难良性生成器 `wafi_hard_benign` 扩容 `3.3×` 至 **2,790 条**（`1.5×` 优先权重保留），全面覆盖：开发者 SQL/HTML/Jinja/Python/TS 代码片段、本地 `wss://127.0.0.1` 回调、URL/Base64/Hex/JSON `\u00XX` 对称编码良性、以及多句自然语言语境下的客服/安全引用工单。

### 8. 四重防“考前泄题”（Anti-Leakage）铁锁
1. **整组隔离**：同一网站、同一天、同一 CVE、同一端点骨架绝不跨 `train / val / locked_holdout`；
2. **跨源哈希去重**：相同原始 HTTP 报文只归优先级最高的评测集（`eval_temporal > locked_holdout > val > train`）；
3. **Track A 跨轨迹 Air-Gap 门禁**：训练前剔除 30,758 条与 4 套外部权威基准（`blazehttp`、`httpparams`、`csic2010`、`wafi_cve_pocs`）匹配原始哈希或骨架的训练记录，确保 **值级 SHA-256 重叠 = `0`**；
4. **盲测重盐（`wafi-split-v2`）**：`v1.x` 的 holdout 在多轮开发后已“被看过”，`v2.0` 起换盐重洗。但 `v2.1` 的清洗参考了封存集的误报和漏报，所以它**已经不算盲考**，只能用来比较方案。

### 还没解决的数据问题

- **来源单一**：正常请求约 88% 来自 `openappsec_legit`，攻击约 60% 来自 `wamm`。
- **近似重复**：抽样 1,500 条封存集攻击，82% 能在训练集找到近似样本（5 字符片段 Jaccard ≥ 0.5）。
- **模板泄漏**：`wafi_hard_benign` 的 55 个模板同时出现在训练集和评测集。
- **标签依赖正则**：攻击字段由一组强特征正则挑出，这组正则单独就能检出封存集 88% 的攻击，难写成正则的攻击可能被漏标。

---

> **上一篇**：[01. 整体架构](./01-architecture.md) · **下一篇**：[03. 算法与训练原理：零公式看懂 7 大核心技术](./03-algorithms-and-training.md)

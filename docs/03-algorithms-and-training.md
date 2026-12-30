# 03. 算法与训练原理：零公式看懂 7 大核心技术

> **阅读前提**：不需要懂微积分或 PyTorch。本章把我们在 `wafi-models` 中用到的 **7 个核心算法与推理技巧**，全部拆成直观的工程原理和 Mermaid 结构图——让你既知其然，更知其所以然。

---

## 算法 1：有界双视图解码器（`common/normalize.py`）——“先剥洋葱，再独立看芯”

分析 `v1` 漏报时，近一半未检出的攻击只是做了 URL 编码（`select%20*%20from...`）；而直接把 Base64/Hex 喂给模型既会漏攻击、又会把正常 Base64 误判成攻击。因此我们在训练与推理入口统一加入线性复杂度 $O(N)$、仅 ~40 行（可直接逐字节移植到 Rust）的**有界双视图规范化**：

```mermaid
flowchart LR
    IN["原始字段<br/>[SLOT:QUERY] [METHOD:GET] &lt;val&gt;"] --> U["① 2 轮有界 URL 解码<br/>(%20 / %252e%252e%252f)"]
    U --> H["② HTML 实体 + JSON \\u00XX 解码<br/>(&amp;lt; / \\u007b\\u007b → {{)"]
    H --> V1["主视图：解码后原文"]
    H --> B{"含合法可读<br/>Base64 / Hex 片段?"}
    B -- "是（≥90% 可读 ASCII，<br/>自动忽略随机加密 Token/JWT）" --> V2["独立子视图（最多 2 个）：<br/>[SLOT:...] &lt;解码后明文&gt;"]
    B -- "否（99% 普通请求）" --> MAX["独立打分取 max"]
    V1 --> MAX
    V2 --> MAX
```

### 为什么必须“独立子视图取 `max`”，而不是拼在原文后面？
- **血泪实测对比**：
  - 把解码结果拼在原文后面（`<长Base64外壳> [B64:] <短攻击>`）时，长达 1.3–2 倍的编码外壳在 Student 词袋求和里直接把攻击特征稀释掉——Base64 检出率只有 **`20.4%`**、Hex 只有 **`7.6%`**！
  - 改成 **独立子视图单独打分取 `max`**（零重训、仅 5 行推理代码）后，Student 在 Base64 和 Hex 上的检出率立刻飙到 **`97.2% – 97.6%`**，而编码良性的两个视图都是良性，误报率维持在 **`0.0% – 0.4%`**！
- **JSON `\u00XX` 解码（`v3` 新增）**：专门破解现代 JSON API 的 Unicode 转义绕过——例如 2026 真实 CVE `{"instruction":"\u007b\u007b(969545*938219)|int\u007d\u007d"}` 自动还原为 `{{(969545*938219)|int}}`，被 `wafi-guard` 当场以 `0.9434` 拦截。

---

## 算法 2：教授模型 `DeBERTa-v3-xsmall`（22M）——为什么比大模型小 300 倍却更适合 WAF？

7B+ 大语言模型要记住百科知识、写诗和对话，体量庞大且单次推理 ~500 ms；而 WAF 只需要一台专门“看懂语法结构与语境”的精密安检仪。

`DeBERTa-v3-xsmall` 只有 **2,200 万参数**，它的看家本领是 **解耦相对位置注意力（Disentangled Relative Attention）**：
- 它不仅看“出现了哪些词”，更重点计算**词与词之间的相对位置关系**；
- 所以同样包含 `SELECT` 和 `FROM`：
  - `1' UNION SELECT password FROM users--` → 前接引号与 `UNION`、尾接 `--` → 判为 **攻击 (`0.9929`)**；
  - `Support ticket #9012: customer reported WAF blocked ' OR 1=1-- on /login` → 包裹在自然语言报障句法中 → 判为 **良性 (`0.005–0.03`)**！
- 上下文长度在 `v2/v3` 中设为 **`max_len = 384` tokens**，足以完整看清一篇工单或长 JSON 载荷；且主仓 `crates/wafi-guard` 已内置纯 Rust AVX-512 SIMD 推理内核，4 核 CPU 仅 **`5.1–9.4 ms`**！

---

## 算法 3：Focal Loss + Label Smoothing + 13 门语言多任务学习

```mermaid
flowchart LR
    X["输入文本 (384 tok)"] --> ENC["DeBERTa-v3-xsmall 编码器"]
    ENC --> H1["主分类头 (2类: 良性/攻击)<br/>Focal Loss (γ=1.5) + Label Smoothing (0.015)<br/>× 样本权重 w (难例/残差/长尾)"]
    ENC --> H2["辅助多标签头 (13门独立语言)<br/>Binary Cross-Entropy (权重 0.30)"]
    H1 --> LOSS["总损失 = 主损失 + 0.30 × 语言辅助损失<br/>(严格 FP32 计算 + H100 TF32 防 NaN)"]
    H2 --> LOSS
```

1. **Focal Loss（$\gamma = 1.5$）——“会的题跳过，专啃错题本”**：
   - 模型已经 99% 把握答对的简单题，系数 $(1 - p_t)^{1.5}$ 自动趋近于 `0`；把绝大部分梯度留给难分边界的灰区样本。
2. **Label Smoothing（`0.015`）——“留 1.5% 谦虚余地，消除阈值断崖”**：
   - 硬 `0/1` 标签会把神经网络逼成“极端偏执狂”（分数全堆在 `0.0001` 和 `0.9999`，导致 `v2` 在 `0.5%` 档阈值 `0.034` 与 `0.1%` 档 `0.980` 之间断崖式跳变）。
   - 加入 `0.015` 标签平滑后，目标变成 `0.0075 / 0.9925`：**虽然训练 loss 绝对数值会略高（存在理论底噪），但概率分布变得极其顺滑**，灰区级联区间极好调控！
3. **13 门语言多任务 + 8 门长尾语言加权（`×1.35`）**：
   - 同时监督 13 门语言标签，迫使模型学懂语法本质；并对样本偏少的 8 门长尾语言（`deser / ssrf / code / lookup / ldap / xpath / template / nosql`）额外加权 `1.35×`，在 `v3` 一举让全部 13 门语言盲测召回**全员突破 `91.3% – 99.7%`**！

---

## 算法 4：双轮“查漏补缺”闭环（`wafi-semantic` 残差加权 + 超级难负样本挖掘）

```mermaid
flowchart LR
    subgraph P1["第 1 轮前：与确定性引擎残差互补 (wafi-ml tag-residual)"]
        GW["真实 wafi-gateway<br/>(wafi-semantic)"] -->|"全量扫描 208,621 条唯一训练值"| RW["漏报攻击 3,675 条 → 权重 ×2.2<br/>误报良性 751 条 → 权重 ×2.5"]
    end
    RW --> R1["Teacher 第 1 轮训练 (3 Epochs)"]
    R1 --> MINE["第 2 轮前：Super-Hard Negative Mining<br/>扫描 100,000 条未见全通道良性流量"]
    MINE -->|"仅检出 97 条 p ≥ 0.20 (0.097%)"| R2["Teacher 第 2 轮低学习率精调<br/>(97 条难负样本 ×2.5 + 原训练集回放)"]
    R2 --> EXP["导出全部 24.3 万条软标签<br/>交给 Student 蒸馏继承"]
```

- **残差互补的意义**：线上 AI 不是替代 `wafi-semantic`，而是补齐它的盲区。用真实 `wafi-gateway` 提前扫一遍训练集，把 AI 的容量精准砸在 `wafi-semantic` 漏掉的那 `5.89%` 攻击和误杀的 `0.514%` 良性上，两者合体远强于单打独斗。
- **超级难负样本挖掘的意义**：3 轮训完后再拿 10 万条从未见过的真实良性流量“找茬”，把仅存的 **97 条长得最像黑客的好人** 回炉精调 1 轮，同时连同软标签一起传给下一层的 Student！

---

## 算法 5：知识蒸馏 + 无分词器 FNV-1a `2/3/4/5-gram` + `4.14 MiB int8` Student

为了在全量热路径做到 **`< 150 µs` 纯 CPU 推理**，我们的 Student 彻底抛弃了慢速的 Transformer 和词表分词器：

```mermaid
flowchart LR
    IN["解码后文本<br/>[SLOT:QUERY] [METHOD:GET] 1' OR 1=1--"] --> HASH["① 单趟 FNV-1a 32位字节哈希<br/>一次线性遍历提取 2/3/4/5 字节片段<br/>(2-gram 专抓 -- /* || &amp;&amp; ${ {{ ..)<br/>h &amp; 65535 → 桶号"]
    HASH --> BAG["② EmbeddingBag 查表累加<br/>65,536 桶 × 64 维<br/>(f16: 8.02 MiB ｜ int8: 4.14 MiB)"]
    BAG --> LN["③ L2 归一化 + LayerNorm<br/>得到 1 个 64 维浓缩特征"]
    LN --> MLP["④ 极简两层 MLP<br/>Linear(64→96) → SiLU → Linear(96→14)"]
    MLP --> OUT["输出：0..100 全局攻击分<br/>+ 13 门语言独立子分"]
```

- **知识蒸馏（Knowledge Distillation，12 Epochs）**：训练 Student 时，**`35%` 对照真实加权硬标签（Focal BCE）+ `65%` 对齐 Teacher 的温度软标签（$T_d = 2.5$ KL 散度）**。教授把“哪些样本是灰区、哪些样本身兼两门攻击语言”的细腻直觉毫无保留地传给小模型。
- **逐行对称 `int8` 量化（`4.14 MiB`）**：向量表 `65536 × 64` 占了 99.8% 体积。每行存 64 个 1 字节 `int8` 整数 + 1 个 `f16` 缩放系数，体积直接砍半到 **`4.14 MiB`**（轻松常驻 CPU L3 缓存！），在 83,578 条盲测上与 `f16` 的平均概率误差仅 **`0.000071`**！

---

## 算法 6：破解 8 KiB 大负载攻防——`256B` 尾锚滑窗 + 长良性切片训练

```mermaid
flowchart TB
    subgraph PROBLEM["❌ 问题 1：1024B 大窗导致 Student 词袋稀释（8 KiB 检出率 0%！）"]
        P1["[ 999B 良性目录 (~3,900 n-gram) ] + [ 25B SQLi (~100 n-gram) ] → 攻击信号被稀释成 2.5%！"]
    end
    subgraph SOL1["✅ 解法 1（Student）：短值(≤384B)单趟快跑；长值(>384B) 256B 聚焦滑窗 + 尾部锚定窗"]
        W1["窗 1 (0..225B)"] --- W2["窗 2 (140..365B)"] --- WD["..."] --- WK["命中窗 (攻击占比 ~25%!)"] --- WT["尾锚窗 (强制覆盖末尾 225B!)"]
        WK --> M["取全部窗口 max"]
        WT --> M
    end
    subgraph SOL2["✅ 解法 2（Teacher）：训练注入 9,348 条 180-420B 良性中/尾切片"]
        P2["治好多窗口取 max 的良性极值放大：Teacher 8 KiB 尾段 0.5% 档 FPR 从 100% 暴跌至 2.0%！"]
    end
```

---

## 算法 7：验证集温度校准 + 按 HTTP 通道独立阈值 + 两级灰区级联

1. **温度校准（Temperature Scaling）**：严格仅在 `val` 上拟合一个标量 $T$（把原始 logit 除以 $T$ 再算概率），让模型的 `0..100` 风险分真实对应攻击概率，严禁偷看 `locked_holdout` 和 Track A。
2. **分通道阈值（`per_surface_thresholds`）**：按 `uri_path / query / body_arg / raw_body / header / cookie` 分别在 `val` 上标定 `0.1% / 0.5% / 1.0%` FPR 阈值，避免含富文本 HTML 的 `body_arg` 拖累干净的 `uri_path` 与 `header`。
3. **两级灰区级联**：Student 在 `< low` 极速放行、`≥ 0.92` 极速拦截，只把中间 `[low, 0.92)` 的 **~1.0% 灰区字段** 升级交给 Teacher 终审——用极小 CPU 代价拿到两者的最佳交集。

---

> **上一篇**：[02. 数据工程](./02-data-engineering.md) · **下一篇**：[04. 三次迭代复盘（`v1 → v2 → v3`）与 10 条黄金踩坑经验](./04-iterations-and-lessons.md)

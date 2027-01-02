# WaFi Models 文档中心

[English](../README.md) · **中文**

> **阅读前提**：全套文档写给**没有模型训练背景的后端和安全工程师**。不用公式，用图、真实的数据案例和实测数字讲清楚。

---

## 现在的结论

**训练已经结束。单独认攻击最好的是 Transformer `k2_splicehard`；只离线用的老师是 DeBERTa `xsmall`。** 它们是离线实验的结果，还没有发布；已发布的仍是 [`v6`](../../MODEL_CARD.md)。

| 3 个种子平均 | Student `t2_pad3` | CNN `u1_k2data` | **Transformer `k2_splicehard`** |
|---|---:|---:|---:|
| 封顶分，选拔时 | 92.00 | 93.81 | **94.23** |
| 封顶分，没参与挑选的确认集 | 87.31 | 86.79 | **91.84** |
| 没见过的来源，13 类平均检出 | 88.0% | 88.8% | **91.5%** |
| 短攻击藏进长内容，最差的检出 | 76.5% | 91.4% | **95.0%** |
| 没见过的来源，长攻击漏检 | 49.9% | 36.0% | **30.8%** |
| 长字段正常请求误报，选拔集 | **0.041%** | 0.082% | 0.082% |
| 单线程 CPU，P95 | **3.45 ms** | 12.12 ms | 11.89 ms |

后五行除 CPU 外，误报预算都是 0.5%。一共正式比较了 160 个做法、268 次训练。

- **提升主要来自数据，不是模型。** 只换正常样本的喂法，三种模型就各涨 14 到 23 分；加层、加头最多涨 0.6 分，还超出 CPU 上限。
- **还不能直接拦截。** 网关里没有能跑它的代码；0.1% 的误报预算换一批站点，实际是 0.21%；没见过的长攻击仍漏三成。
- **下一步**：移植进网关，先只记录不拦截；补新来源的攻击样本。不要在这批数据上继续换结构。

依据和细节见 [01 篇第 1 节](01-training-playbook.md#1-最终结论)。

---

## 我想……，看哪篇

| 我想…… | 看这里 |
|---|---|
| 只花十分钟知道结论、能用什么 | [01 篇](01-training-playbook.md) |
| 知道**模型**怎么一步步选出来的 | [02 篇](02-how-we-got-here.md) |
| 知道**数据**怎么处理、为什么这么处理、有没有用 | [03 篇](03-data-journey.md) |
| 开始下一次训练 | [01 篇第 5 节的清单](01-training-playbook.md#5-开新实验前)，再看 [13 篇的清单](13-troubleshooting-casebook.md#十二给下次训练的检查清单) |
| 看某个模型的数据、架构、配方、怎么重跑 | [04 Student](04-student-path.md) · [05 CNN](05-cnn-path.md) · [06 Transformer](06-transformer-path.md) · [07 蒸馏和老师](07-distillation-and-teacher.md) |
| 知道某一轮为什么那样试 | [逐轮记录](#第四层原始记录) |
| 核对某个数字，或换个角度重新分析 | [`data/`](data/README.md) |
| 查一个词、或者成绩怎么算 | [00 篇](00-terms-and-scoring.md) |
| 成绩不对劲，想查原因 | [13 篇的症状速查表](13-troubleshooting-casebook.md#二症状速查表) |

---

## 文档分四层

**从上往下，越来越细。看到哪一层够用，就停在哪一层。**

```mermaid
flowchart TD
    A["<b>第一层：结论</b><br/>01 训练经验总表"] --> B["<b>第二层：来龙去脉</b><br/>02 模型训练全程 · 03 数据处理全程"]
    B --> C["<b>第三层：每条路径</b><br/>04 Student · 05 CNN · 06 Transformer · 07 蒸馏和老师"]
    C --> D["<b>第四层：原始记录</b><br/>rounds/ 每一轮的思路 · data/ 每次测试的数字"]
    E["00 用词、考卷和评分规则"] -.->|各层共用| B
    F["<b>背景和早期版本</b><br/>08 架构 · 09 数据 · 10 算法 · 11 迭代 · 12 路线图 · 13 排错"] -.->|更早的经过| B
```

### 第一层：结论

| 篇目 | 回答什么问题 |
|---|---|
| [**01. 训练经验总表**](01-training-playbook.md) | 选了哪个模型，为什么？哪些做法有用、值多少分？哪些不要再试？我们判断错过什么？ |

### 第二层：来龙去脉

| 篇目 | 回答什么问题 |
|---|---|
| [**02. 模型训练全程**](02-how-we-got-here.md) | 每一步看到了什么、怎么想、下一步为什么那样走？ |
| [**03. 数据处理全程**](03-data-journey.md) | 数据从哪来，改过哪些版，因为看到什么才改，改完怎样，怎么决定下一次改什么？ |

### 第三层：每条路径

| 篇目 | 最终擂主 | 回答什么问题 |
|---|---|---|
| [**04. Student**](04-student-path.md) | `t2_pad3`，92.00 | 训练池怎么整理？网络不变，成绩为什么能大涨？ |
| [**05. CNN**](05-cnn-path.md) | `u1_k2data`，93.81 | CNN 的长处怎么用？长字段为什么难？ |
| [**06. Transformer**](06-transformer-path.md) | `k2_splicehard`，94.23 | 攻击藏进长内容为什么能绕过，怎么解决？加层、加头值不值？ |
| [**07. 蒸馏和老师**](07-distillation-and-teacher.md) | 老师 `deberta-v3-xsmall` | 老师教小模型为什么没成功？DeBERTa 大小没变，成绩为什么大涨？ |

### 第四层：原始记录

| 路径 | 每一轮怎么想的 | 每次测试的全部数字 |
|---|---|---|
| Student | [rounds/student](rounds/student.md) | [data/student](data/student.md) |
| CNN | [rounds/cnn](rounds/cnn.md) | [data/cnn](data/cnn.md) |
| Transformer | [rounds/transformer](rounds/transformer.md) | [data/transformer](data/transformer.md) |
| 蒸馏和老师 | [rounds/distillation](rounds/distillation.md) | [data/distillation](data/distillation.md) |
| 正式比较之前的小规模探索 | [02 篇第 1、2 节](02-how-we-got-here.md#1-起点四种模型一起比却比不清楚) | [data/shell](data/shell.md) |

### 共用

| 篇目 | 回答什么问题 |
|---|---|
| [**00. 用词、考卷和评分规则**](00-terms-and-scoring.md) | 这个词什么意思？有哪几份考卷？成绩怎么算，怎样才算赢？ |

### 背景和早期版本（`v1`–`v6`）

这几篇写在四条路径之前，讲整体架构和已发布的 `v6` 是怎么来的。**成绩和上面的不能直接比**，考卷和算法都换过。

| 篇目 | 回答什么问题 |
|---|---|
| [**08. 整体架构：为什么 WaFi 要做“三层安检门”？**](08-architecture.md) | 为什么不能只用正则，也不能直接上大模型？三个仓库怎么分工？ |
| [**09. 数据工程：144 万条原始 HTTP 流量是如何去噪防作弊的？**](09-data-engineering.md) | 8 种噪声各长什么样，怎么去掉？（全过程看 [03 篇](03-data-journey.md)） |
| [**10. 算法与训练原理：零公式看懂 7 项核心技术**](10-algorithms-and-training.md) | 为什么先解码再打分？DeBERTa、难例挖掘、Student 各是怎么回事？ |
| [**11. 迭代复盘（`v1 → v6`）**](11-iterations-and-lessons.md) | 每个版本改了什么，到底有没有进步，哪些旧结论被推翻？ |
| [**12. 行业启发与路线图**](12-industry-insights-and-roadmap.md) | 行业测试给了什么启发？路线图按 `v6` 写成，**模型的下一步以 [01 篇](01-training-playbook.md#1-最终结论)为准** |
| [**13. 训练排错实录**](13-troubleshooting-casebook.md) | 成绩不对时先查什么？遇到过哪些问题，怎么发现、怎么解决、有没有用？ |

---

## 配套参考文件

- [**`experiments/README.md`**](../../experiments/README.md)：全部训练、数据处理、评测与早期探索脚本的分目录索引。
- [**`MODEL_CARD.md`**](../../MODEL_CARD.md)：已发布的 `v6` 的规格、成绩、适用范围与局限。
- [**`CONVENTIONS.md`**](../../CONVENTIONS.md)：模型目录、YAML 配方、Checkpoint 与评测报告命名规范（由 CI 自动校验）。
- [**`reports/README.md`**](../../reports/README.md)：评测原始报告（JSON）的索引。

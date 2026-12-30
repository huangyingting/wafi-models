# 04. 下一步行动计划（P0 → P3 落地路线图）

前面我们已经把“底座”全部打通并迭代到 `v2` 验证落地：
- ✅ **数据底座（`v2.0`）**：公开 `huangyingting/wafi-datasets` `20261230_v2.0`（全新盲测盐 `wafi-split-v2`、盐无关精确 `3:5` 槽位配平实现 `metadata_auc == 0.5000`、修复 CRS 规则误标、新增对称编码良性与引用攻击工单）
- ✅ **模型底座（`v2`）**：公开 `huangyingting/wafi-models` `v2`（`max_len=384` Teacher + `8.02 MiB f16 / 4.14 MiB int8` 2/3/4/5-gram Student、先解码再打分、256B 尾锚滑窗、两级灰区级联与 JEV 三项压力测试全通）
- ✅ **推理底座**：主仓 `crates/wafi-guard` 已实测原生加载 Teacher v2（纯 Rust CPU `int8` `5.2–6.5 ms`）

*(注：原规划中的 P1 数据补强与 `v2` 模型升级已在 `v2.0` 提前完成落地！)*

接下来分 **P0 → P3 四个阶段**，把模型真正装进 WaFi 网关主链路，并沿着 JEV 文章揭示的方向持续拉开代差。

---

## P0（近期核心，1–2 周）：把 6 MiB Student 真正接进 WaFi 网关并冲榜

**目标**：让线上流量真正跑起“三层安检门”，用公平 8 引擎榜单数据说话。

1. **在主网关仓 `wafi` 实现纯 Rust `wafi-attack-student` 微秒级推理内核**
   - 严格复现 `FNV-1a 32-bit` 字节 3/4/5-gram 哈希（与 Python `test_fnv1a_3gram_reference_vector` 逐字节对齐）；
   - 加载 `student_model.safetensors`（6.01 MiB `f16` 权重，沿用 `wafi-guard` 的 `safetensors` 零依赖解析器 + SIMD 向量累加）；
   - 集成**先有界解码（`wafi-semantic::decode`）→ 再重叠滑窗打分（`1024B` 窗 / `256B` 重叠 / 上限 16 窗）**，避免大负载盲区；
   - 验收硬门槛：单字段 CPU 延迟 **`< 150 µs`**，便携路径（`WAFI_SIMD=portable`）与 SIMD 路径输出一致，且通过模糊测试（fuzz）。
2. **接入 `wafi-inspect` / `wafi-modsec` 级联算子**
   - 暴露连续风险分（`0..100`）与 13 门语言子分，支持规则里配置两级联动：
     - 高置信区直接拦截；
     - 灰区（例如 `15..80` 分）按预算异步/同步升级送入 `wafi-guard`（`wafi-attack-teacher-v1`）终审。
3. **跑一轮 8 引擎公平榜单回归（`wafi-datasets`）**
   - 新增级联对比条目：`wafi-semantic + student` 与 `wafi-crs + semantic + student(+guard)`；
   - 预期目标：在 `blazehttp` 上冲击 **`> 94% TPR @ < 2% FPR`**，在 `eval_temporal_cves`（2025–2026 零日 CVE）上冲击 **`> 85% TPR`**，同时端到端网关吞吐保持行业领先。

---

## P1（2–3 周）：数据 `v1.3` + 模型 `v2`（把 JEV 文章的坑全部填平）

**目标**：针对我们在 `v1` 误报分析和 JEV 文章里发现的真实短板，做一次高质量数据与模型升级。

1. **`wafi-datasets v1.3` 四项精准补强**
   - **对称编码良性（Encoded Benign）**：把普通英文、JSON、数字做 URL / Base64 / Hex 编码加入良性集，消除“带编码即攻击”偏见；
   - **引用攻击难良性（`benign_hard_quoted`）**：生成工单、文档、代码评审中引用 SQLi/XSS/Shell 载荷的合法样本，作为 `benign_hard` 第 4 个独立子切片并单独考核 FPR；
   - **8 KB 大负载配对测试集（`eval_large_payload`）**：同一批攻击与良性载荷分别测“裸值” vs “嵌入 8 KB 正常正文末尾”，量化模型的抗稀释能力；
   - **清理 `crs_regression` PL2+ 负样本歧义**：把标为 benign 实为 PL2/PL3 真实攻击的回归用例移出误报统计，让评估指标更纯粹。
2. **训练 `wafi-attack v2`（Teacher + Distilled Student）**
   - 在 `v1.3` 上重跑一轮 H100 训练 + Super-Hard Negative Mining + 知识蒸馏；
   - 同步研究 Student 的 **`int8` 权重压缩**（体积从 `6.0 MiB` 进一步压到 **`~3.0 MiB`**，L2/L3 缓存命中率更高）。

---

## P2（1 个月）：把 `wafi-models` 扩展到 AI Agent 安全（赋能 `wafi-llm`）

**目标**：复用同一套 `wafi-guard` 纯 Rust 推理引擎与训练流水线，让 WaFi 从“最强 Web/API 网关”升级为“**Web + API + AI Agent 一体化安全网关**”。

1. **`src/wafi_models/prompt_guard/`（提示词注入 + 间接注入防护）**
   - 不只依赖 `"ignore previous instructions"` 关键词，覆盖**自然语言隐蔽劫持**与**伪造分隔符（Fake Delimiters）**；
   - 在 `wafi-llm` 中支持 **按输入通道配置独立阈值**（用户输入 / RAG 检索片段 / 工具返回结果分开标定）。
2. **`Intent Deviation` & `Tool-Call Safety` 专用小模型（基于 `DeBERTa-v3-xsmall`）**
   - 输入格式：`USER_INTENT: <用户原始需求> [SEP] TOOL_CALL: <工具名 + 参数 JSON>`；
   - 利用 `wafi-guard` 的 `3–5 ms` CPU 能力，在 `wafi-llm` 转发 Agent 工具调用前拦截越权/偏离意图的动作（结合 Harness 实测：这是 AI 安全里 ROI 最高、准确率可达 99%+ 的控制面）。

---

## P3（持续演进）：自动化闭环与版本化分发

1. **模型版本化托管**：通过 `wafi-ml publish-hf` 把经过门禁验收的 `.safetensors` + 校准参数按版本号（`v1`, `v2`, ...）发布到 HuggingFace Model Hub，配合 SHA-256 校验供 WaFi 网关安全拉取。
2. **线上灰区回流飞轮**：将网关在线运行中触发灰区复检（或运维标记误报/漏报）的样本自动脱敏抽样，定期回灌 `wafi-datasets` 与 Super-Hard Negative 挖掘循环——做到**越用误报越低、新漏洞跟进越快**。
3. **继续严守工程底线**：每一次模型升级都必须过 4 道硬门禁——① 数据防作弊审计（位置/长度 AUC 接近 0.50）、② Track A 零样本不退步、③ 8 KB 大负载不退步、④ `wafi-guard` 纯 Rust 延迟与 `f16`/`int8` 一致性达标。

---

## 阶段速查表

| 阶段 | 核心交付物 | 关键验收指标 |
| --- | --- | --- |
| **P0** | Rust `wafi-attack-student` 内核 + 网关三级联 + 8 引擎新榜单 | Student `< 150 µs`；BlazeHTTP `> 94% TPR @ < 2% FPR`；零日 CVE `> 85%` |
| **P1** | `wafi-datasets v1.3` + `wafi-attack v2`（含编码/引用/8 KB 压测） | 编码良性 & 引用攻击 FPR 显著下降；8 KB 尾藏载荷检出率无明显衰减 |
| **P2** | `prompt_guard` + Agent `Intent Deviation / Tool-Call` 护栏 | `wafi-llm` 支持分通道阈值 + `3–5 ms` 纯 CPU 意图偏离拦截 |
| **P3** | HF Model Hub 版本分发 + 灰区脱敏回流自动化闭环 | 周级数据更新 + 自动化回归门禁零退步 |

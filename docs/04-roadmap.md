# 04. 下一步行动计划（P0 → P3 落地路线图）

前面我们已经把“底座”全部打通并迭代到 **`v2.1` 数据 + `v3` 模型** 验证落地：
- ✅ **数据底座（`v2.1`）**：公开 `huangyingting/wafi-datasets` `20261230_v2.1`（新盲测盐 `wafi-split-v2`、盐无关精确 `3:5` 槽位配平 `metadata_auc == 0.5000`、良性骨架去重防阈值劫持、严格 URL fallback 净化、CRS 误标与宏清理、`3.3×` 扩容 2,790 条 `wafi_hard_benign`）
- ✅ **模型底座（`v3`）**：公开 `huangyingting/wafi-models` `v3`（`wafi-semantic` 20.8 万条残差难例加权 + 8 门长尾语言加权 + `label_smoothing=0.015` + 9,348 条长良性切片 + JSON `\u00XX` 解码；**Teacher v3 全 13 门语言盲测召回达 `91.3%–99.7%`**、`httpparams 99.36% @ 0.00% FPR`、`blazehttp 84.95% @ 0.88% FPR`、8 KiB 尾段 **`97.6% @ 0.4% FPR`**；**Student v3 `4.14 MiB int8` 在 `eval_temporal` 做到 `88.12% @ 0.00%` 难良性误报！**）
- ✅ **推理底座**：主仓 `crates/wafi-guard` 已实测原生加载 Teacher v3（纯 Rust CPU `int8` **`5.1–9.4 ms`**）

*(注：原规划中的 P1 数据补强与 `v2` 模型升级已在 `v2.0` 提前完成落地！)*

接下来分 **P0 → P3 四个阶段**，把模型真正装进 WaFi 网关主链路，并沿着 JEV 文章揭示的方向持续拉开代差。

---

## P0（当前最高优先，1–2 周）：把 4.1 MiB `Student v2` 接进 WaFi 网关并冲榜

**目标**：让线上流量真正跑起“三层安检门”，用公平 8 引擎榜单数据说话。

1. **在主网关仓 `wafi` 实现纯 Rust `wafi-attack-student v2` 微秒级推理内核**
   - 严格复现 `FNV-1a 32-bit` 单趟字节 **2/3/4/5-gram** 哈希 + `L2 Norm` + `LayerNorm` + `64 → 96 → 14` MLP；
   - 支持直接加载 **`student_model_int8.safetensors`（仅 `4.14 MiB`，平均误差 `5e-5`）** 或 `student_model.safetensors`（`8.02 MiB f16`），复用 `wafi-guard` 零依赖解析器 + SIMD 向量累加；
   - 集成**先有界解码 + Base64/Hex 独立子视图取 `max`（对齐 `common/normalize.py` 与 `wafi-semantic::decode`）→ 长字段 `256B` 聚焦重叠滑窗 + 尾部锚定窗**；
   - 验收硬门槛：短字段单值 CPU 延迟 **`< 150 µs`**，便携路径（`WAFI_SIMD=portable`）与 SIMD 路径输出一致，且通过模糊测试（fuzz）。
2. **接入 `wafi-inspect` / `wafi-modsec` 级联算子与按通道阈值**
   - 暴露连续风险分（`0..100`）、13 门语言子分与 `per_surface_thresholds`；
   - 支持两级联动：高置信区直接拦截，仅将 **~1.3% 灰区字段** 按预算升级送入 `wafi-guard`（`wafi-attack-teacher-v2`）终审。
3. **跑一轮 `v2.0` 8 引擎公平榜单回归（`wafi-datasets`）**
   - 新增级联对比条目：`wafi-semantic + student-v2` 与 `wafi-crs + semantic + student-v2(+guard)`；
   - 预期目标：在 `blazehttp` 上冲击 **`> 95% TPR @ < 2% FPR`**，在 `eval_temporal_cves`（2025–2026 零日 CVE）上冲击 **`> 88% TPR`**。

---

## P1（✅ 已在 `v2.0 / v2` 提前落地完成）

以下原规划项已全部实现并通过本地与云端 CI 验证：
- ✅ **`wafi-datasets 20261230_v2.0`（新盲测盐 `wafi-split-v2`）**：精确 `3:5` 二进有理数槽位配平（任意盐 `metadata_auc == 0.5000`）、CRS `no_expect_ids` 规则收窄误标清理、URL/Base64/Hex 对称编码良性、引用攻击工单良性、1–2 KiB 首/中/尾长上下文包裹攻击；
- ✅ **`wafi-attack v2`（Teacher + Student）**：`max_len=384` Teacher + 10 万条全通道难负样本挖掘 + 分通道阈值标定 + `4.14 MiB int8` 2/3/4/5-gram Student + 独立解码子视图 + 256B 尾锚滑窗 + `wafi-ml eval-stress` 压测全通。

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
| **P0** | Rust `wafi-attack-student v2`（`4.14 MiB int8`）+ 网关三级联 + `v2.0` 榜单 | Student `< 150 µs`；BlazeHTTP `> 95% TPR @ < 2% FPR`；零日 CVE `> 88%` |
| **P1** *(✅ 完成)* | `wafi-datasets v2.0`（`wafi-split-v2`）+ `wafi-attack v2` + `eval-stress` | `metadata_auc == 0.5000`；Base64/Hex `96.4% @ 0–0.4% FPR`；8 KiB `79–94% @ 0% FPR`；引用工单 `0/8` FP |
| **P2** | `prompt_guard` + Agent `Intent Deviation / Tool-Call` 护栏 | `wafi-llm` 支持分通道阈值 + `5–6 ms` 纯 CPU 意图偏离拦截 |
| **P3** | HF Model Hub 版本分发 + 灰区脱敏回流自动化闭环 | 周级数据更新 + 自动化回归门禁零退步 |

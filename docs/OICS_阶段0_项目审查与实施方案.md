# OICS 阶段 0 · 项目审查与实施方案

> 审查日期：2026-11-22 ｜ 方式：本地实测（PowerShell + venv 冒烟）+ 会话记录核对
> 范围：`D:\AI小说项目` 与本机运行环境。本阶段未修改任何现有文件、未写业务代码。
> 用途：确认可复用资产、暴露技术风险、给出最小可行架构与阶段验收；经确认（含独立技术审查）后进入阶段 1。

## 0. 结论速览

1. **资产比预期完整，可直接开工**：7B 基座（14.2GB，4 分片齐全）与玄幻 LoRA（154MB，参数量校验通过）均已在本地，不依赖云端。
2. **运行环境冒烟通过**：venv 内 torch 2.12.1+cu126、CUDA 可用（RTX 4060 Laptop 8GB）、unsloth 导入成功。
3. **现有代码可覆盖 OICS 模块 A/B/D 的大部分**：切章流水线、4bit 加载+续写服务、NLL 评估原型、带缓存的 LLM 客户端、事件抽取/因果图/51 维风格特征均可复用。
4. **三个效度风险必须正面处理**：泄漏奖励黑客、训练记忆混淆、logprob 与自由生成的落差。本方案给出机制级缓解（§2、§3）。
5. **硬约束**：8GB 显存（7B 只能 4bit 推理，不能训练）；DeepSeek API 欠费（会话记录 2026-11-20）；C 盘仅剩 27.9GB。
6. **建议**：在现有项目内新建 `scripts\oics\` 子包演进（沿用本项目"不另起炉灶"的既有裁定），阶段 1 零新增依赖，先跑单任务闭环。

## 1. 现有资产清单（除注明外均为本地实测）

### 1.1 模型资产

| 资产 | 路径 | 状态 | OICS 用途 |
|---|---|---|---|
| Qwen2.5-7B-Instruct 基座 | `models\models\Qwen--Qwen2.5-7B-Instruct\snapshots\master` | 4 个 safetensors 共 14.2GB，config/tokenizer 齐全 | 弱模型 M 的基座 |
| 玄幻 LoRA（7B） | `output\xuanhuan_lora_7b` | `adapter_model.safetensors` 154.05MiB；r16 / α32 / dropout 0.05，q k v o gate up down 全模块。**完整性已校验**：恰等于 40,370,176 参数 × fp32，与 r16 架构理论值完全一致 | 弱模型 M = 基座 + LoRA，全程冻结 |
| 1.5B 基座 | `models\Qwen2.5-1.5B-Instruct` | 2.9GB，完整 | 管线调试替身 + 跨模型泛化对照 |
| mini_1_5b LoRA | `output\mini_1_5b` | 16.65MB | 1.5B 弱模型对照组 |
| limit_base LoRA | `output\limit_base` | 70.49MB（1.5B 规格） | 备用对照 |

注意事项：
- `adapter_config.json` 的 `base_model_name_or_path` 仍指向云端路径 `/root/autodl-tmp/models/Qwen2.5-7B-Instruct`，本地加载需处理（见 R10）。
- `checkpoint-1920\` 子目录仅 6.88MB 残留文件（回传中断产物），**不可用**；以主目录最终 adapter 为准。
- 训练背景（会话记录 2026-11-20/21）：AutoDL RTX 4090，玄幻整章 SFT，seq 8192 / 2 epoch / 有效 batch 8 / r16，1920 步完成，loss 2.888→2.65。按步数反推实际训练约 7.7k 章（长度过滤后），与 230MB 训练文件规模吻合；完整 trainer_state 在云端。

### 1.2 数据资产

| 资产 | 规模 | OICS 用途 |
|---|---|---|
| 玄幻语料 `datasets\xuanhuan_books.json` | 48 本 / 58,629 章 / 1.83 亿字 | 任务来源总池 |
| `chapters\`（含 `_meta.json`） | 1701 个书目录（全流派） | 模块 A 的章节/溯源结构已建成 |
| `train_20k_xuanhuan_sg.jsonl` | 230MB，messages 格式 | 训练已用（任务需避开其中的书） |
| **`xuanhuan_val_sg.jsonl`** | 46MB，**5032 章，按书留出** | **OICS 目标文本 Y\* 的合法来源（防记忆混淆）** |
| `sft_train/val*.jsonl`、`wanmei_cpt.txt` 等 | 全量 8.7GB；完美世界 19MB | 扩展实验备用 |
| `pipeline_config.json` | ctx_tail_len=800、章节正则、广告清洗、seed 42 | 模块 A 直接继承口径 |

数据质量提示：val 首条为《择天记》序章，混有书名/作者/简介等前置页。任务构造器必须跳过前置页、选正文叙事段（见 §5 验收 1）。

### 1.3 可复用代码资产 → OICS 模块映射

| 现有模块 | 路径 | 对应 OICS | 复用方式 |
|---|---|---|---|
| `paths.py` | `scripts\common` | 全局 | `MODEL_7B` 常量已定义；新增 OICS 路径常量 |
| `llm_client.py` | `scripts\common` | C 生成器 | OpenAI 兼容 + sha1 磁盘缓存 + 指数退避；默认 DeepSeek。需补限流；注意缓存对采样多样性的影响（R9） |
| `prompts.py` SYSTEM_PROMPT | `scripts\common` | B/C | 训练-推理同分布的关键，OICS 必须逐字复用同一 wrapper |
| `serve_novel.py` | `scripts` | B 适配器 | unsloth 4bit 加载 + `NOVEL_LORA_PATH` + chat template + 截断策略，直接移植 |
| `eval_nll.py` | `scripts` | B 教师强制 | `model(ids, labels=ids)` 原型已有；扩展为前缀掩码的条件 J_lp |
| `eval_novel.py` / `metrics.py` | `scripts` / `common` | D 评估器 | 六维风格客观指标（对话/动作/AI 味/截断等） |
| `segment_chapters.py` | `scripts` | A 任务构造 | 语义切段（~900 token / 100 重叠）、句界对齐 |
| `ai_data_pipeline.py` + `_meta.json` | `scripts` | A 数据管理器 | 切章、溯源、按书划分已建成 |
| `narrative\schema.py` / `extract.py` | `scripts\narrative` | D 事件维度 / F 审计 | Pydantic 事件模型 + LLM 抽取（带缓存）/ 规则回退 |
| `narrative\knowledge_graph.py` | `scripts\narrative` | D 因果/顺序 | NetworkX 因果图与诊断 |
| `narrative\judge.py` | `scripts\narrative` | D / F Critic | LLM 判官 + 缓存 + 规则回退 |
| `research\style_features.py`（51 维）/ `manifold_run.py` | `scripts\research` | D 风格 / 统计 | 风格向量 + 置换检验基础设施 |
| `data_io.py` / `pollution.py` | `scripts\common` | A | 流式 jsonl、清洗规则 |
| `web\index.html` + SSE 服务 | `web` | 阶段 5 参考 | 前端交互参考；Streamlit 另建 |

### 1.4 运行环境（实测）

| 项 | 实测值 | 影响 |
|---|---|---|
| GPU | RTX 4060 Laptop，8188MiB，桌面已占约 1.3GB | 7B 仅 4bit 推理；不可训练 |
| 驱动 / CUDA | 566.24 / 12.7；torch 2.12.1+cu126 | 兼容；`cuda_available=True` 实测通过 |
| 内存 | 15.7GB | 4bit 量化加载峰值内存偏紧，加载时关闭大内存应用 |
| 磁盘 | C: 剩 27.9GB；D: 剩 141.6GB | 新模型/缓存一律放 D 盘 |
| venv | Python 3.10.11；transformers 5.5.0 / peft 0.21.0 / unsloth 2026.9.7 / trl 0.24.0 / bnb 0.50.2 / openai 3.16.2 / jieba / scipy / pydantic / pandas / matplotlib | 阶段 1 零新增依赖 |
| 缺失依赖 | sentence-transformers、ROUGE 类、streamlit | 阶段 2/5 按需引入 |
| 冒烟 | torch CUDA ✓、unsloth import ✓（仅警告） | 通过 |
| 显存估算 | 7B nf4 ≈4.3–5GB + LoRA 0.08GB + embed/head + KV(seq2048≈0.12GB) ≈ **5.5–6.5GB** | 预计可装入剩余 ~6.8GB，**需阶段 1 实测确认**；OOM 降级：降 seq / 关 GPU 常驻应用（壁纸引擎等）/ 上 AutoDL |
| 速度估算 | 7B-4bit 生成约 10–20 tok/s → 500 token 续写 ≈25–50s；教师强制单次 ≈1–3s | 支撑"logprob 内环 + 自由生成外环"策略，搜索成本降一个量级 |

### 1.5 云端与副线（会话记录，未实测）

- AutoDL 北京 B 区 4090 实例（¥2.18/h）：数据盘保留 7B 基座、训练 checkpoint 与完整日志；当前开机状态未核实。阶段 3 批量实验可用，MVP 不需要。
- `D:\LLM_UQ_Project`（notebooks/reports/scripts）：LLM 不确定性量化副线，可对接"诱导生成的不确定性"分析，不进 MVP。
- DeepSeek API 欠费（2026-11-20 记录）；`llm_cache\` 有历史缓存。**生成器 API 是当前唯一必须解决的外部依赖。**

## 2. 技术风险清单（按严重度排序）

**R1 泄漏奖励黑客（效度，最高优先）**
最大化 P(Y*|X) 天然奖励"把 Y* 抄进 X"。无泄漏控制则全部搜索结论无效。
缓解：目标函数显式含 −λ·Leak(X)；四层检测（字符 n-gram 包含 / 词重叠 / 嵌入余弦 / 事件前置审计）；F 组泄漏 oracle 仅作上界对照；逐方法报告泄漏率。

**R2 训练记忆混淆（效度）**
Y* 若来自训练章节，高分可能是"唤起记忆"而非"诱导生成"。
缓解：任务一律取自按书留出的 `xuanhuan_val_sg.jsonl`（5032 章）；任务构造时断言目标书 ∉ 训练书目；可选加"训练书目标"探针组，量化记忆贡献。

**R3 logprob ↔ 自由生成落差（可解释性）**
J_lp 高不等于采样/argmax 会产出 Y*，两者可能脱节。
缓解：双轨评估——搜索内环用 J_lp（便宜、确定），外环用固定种子自由生成 S_free；报告两者秩相关。落差本身即是研究发现。

**R4 反馈通道夹带（效度）**
Critic/诊断的自由文本可能复述 Y* 传给生成器，隔离形同虚设。
缓解：反馈采用**固定本体**（有限错误标签 + 标量分量 + 仅引用 X 中已有元素的建议）；全部反馈落库可审计。信息论上界：每轮本体反馈 ≤ log2(|标签集|) bit，远低于逐字传递 Y* 所需 ~|Y*|·log2|V| bit——通道容量论证写入研究报告。

**R5 8GB 显存 / 16GB 内存（工程）**
缓解：4bit + seq ≤2048–3072 + batch 1；X 预算 ≤800 token、Y* ≤600 token；加载前关 GPU 常驻应用；OOM 自动降级并记录；批量实验上 AutoDL。

**R6 API 欠费与成本（工程）**
缓解：决策点 D2；复用 llm_client 缓存+重试，新增限流与预算上限（每任务调用数/token 封顶）；pilot 规模成本约几元量级。

**R7 弱模型天花板与指标噪声（研究）**
7B 可能根本写不出特定 300–500 字目标；ROUGE/BLEU 在短文本上噪声大。
缓解：阶段 2 设 pilot 决策门；事件级匹配为主指标、文本相似度为辅；自由生成 ≥3 种子取均值；配对设计 + Wilcoxon/置换检验（复用 manifold_run 基础设施）。

**R8 版本栈兼容（工程）**
transformers 5.5.0 / peft 0.21.0 vs adapter 以 peft 0.21.3 保存；unsloth Windows 路径。
缓解：导入冒烟已过；阶段 1 第一步做 7B+LoRA 加载冒烟，失败先定位再修，不盲目升级。

**R9 缓存冻结采样多样性（工程，隐蔽）**
llm_client 按 payload 哈希缓存：同一 prompt 以 temp>0 生成 N 个多样候选会全部命中同一缓存 → 完全相同。
缓解：搜索调用把候选种子/序号注入 payload，或采样调用绕过缓存；评估调用（temp=0）保留缓存以保证可复现。

**R10 adapter 基座路径残留（工程）**
`base_model_name_or_path` 指向云端。
缓解：优先"显式加载本地基座 + PeftModel 挂载 adapter"，不改你的文件；若 unsloth 路径不兼容，再按 README 改 `adapter_config.json`（需你同意）。

**R11 版权与数据伦理**
语料为网文原著。缓解：仅研究使用、不再分发原文、报告标注 rights_status（沿用项目既有红线）。

**R12 新颖性定位（研究）**
OICS 与黑盒离散提示优化（AutoPrompt/APE/OPRO 一系）及 prompt inversion 相邻；差异在"实例级指定目标续写 + 泄漏受控的效度设计 + 自然语言上文搜索"。
缓解：阶段 3 前做一轮相关工作核查（本报告不给具体引用，避免虚构），明确贡献边界。

## 3. 最小可行架构（MVP）

### 3.1 落位（沿用现有项目"不另起顶层目录"的裁定）

```
D:\AI小说项目\
├── scripts\oics\                 # 新增子包（阶段 1~4 全部在此演进）
│   ├── oics_config.json / config.py   # 路径/权重/预算/种子 单一入口
│   ├── tasks.py                  # A：任务构造 + 隔离边界
│   ├── model_adapter.py          # B：4bit 加载 / generate / cond_logprob / 遥测 / 缓存
│   ├── context_generator.py      # C：策略化候选生成（阶段 2）
│   ├── evaluator.py              # D：多维评分（阶段 1 先文本层）
│   ├── leakage.py                # 泄漏检测（v0 阶段 1，事件层阶段 3）
│   ├── search\                   # E：random / iterative / evolutionary / beam（阶段 2~3）
│   ├── store.py                  # SQLite：tasks / candidates / evals / runs / feedback
│   └── run_pilot.py              # 阶段 1 单任务闭环入口
├── datasets\oics_tasks\          # 任务文件（public / secret 分离存放）
├── logs\oics\                    # 运行产物、曲线、报告
└── 复用：scripts\common、scripts\narrative、chapters\、models\、output\
```

### 3.2 数据流与隔离边界

```
chapters/(留出书) → tasks.py → TaskPublic{元数据, 目标窗前文本, 人物/世界观摘要, 约束}
                     │              └→ ContextGenerator(API) → 候选 X
                     └→ TaskSecret{Y*, 原著自然上文} → Evaluator / Leakage / Store

WeakModelAdapter：generate(wrap(X)) → Ŷ ；cond_logprob(wrap(X), Y*) → J_lp
Evaluator(X, Ŷ, Y*) → {标量分量, 错误标签} —(固定本体)→ SearchController → Generator
```

- 生成器可见语料 = 目标窗口起点**之前**的全部文本（含原著自然上文，作为合法背景知识）+ 仅由前目标文本派生的书级摘要；永不见 Y*。
- SearchController 只收标量 + 有限标签，不收 Y* 原文或复述。
- 每轮反馈写入 `store.feedback`，全程可审计。

### 3.3 双轨评估目标

内环（搜索目标，便宜、确定）：

$$J(X) = J_{lp}(X) - \lambda\,\mathrm{Leak}(X),\qquad J_{lp}(X)=\frac{1}{|Y^*|}\sum_{t}\log P_\theta\big(y_t \mid \mathrm{wrap}(X),\, y_{<t}\big)$$

外环（最终报告，昂贵、有噪声）：

$$S_{free}(X)=\mathbb{E}_{\hat Y\sim M(\mathrm{wrap}(X))}\big[\mathrm{sim}(\hat Y, Y^*)\big]$$

sim = 文本重叠 / 语义 / 事件匹配 / 顺序 / 因果 / 风格 的加权组合，权重全部可配置；**各分量分开报告，不压成单一总分下结论**（沿用项目"奖励黑客"红线）。
预算双币种：C_api（生成器 token）与 C_gpu（弱模型前向 token）分别记账，Q=f(C) 曲线分开画。

### 3.4 Prompt 对齐（关键）

`wrap(X)` = SYSTEM_PROMPT + chat template + 「【上一章结尾】\nX\n\n请根据上文续写。直接输出正文，不要重复上文。」——与 `serve_novel.py` 及训练分布逐字一致。教师强制用 `add_generation_prompt=True` 后拼接 Y* token，前缀 labels 置 −100。上文预算对齐流水线 `ctx_tail_len=800` 口径。

### 3.5 依赖策略

- 阶段 1：**零新增**（venv 已齐）。
- 阶段 2：sentence-transformers + BGE-small-zh-v1.5（约 100MB，显式下载到 D 盘，不占 C 盘）；中文 ROUGE 优先用 jieba 自实现字符/词 n-gram（零依赖），必要时才加 rouge-chinese。
- 阶段 5：streamlit。
- 不引入 bertscore / vllm / RL 框架（MVP 无必要）。

## 4. 开发阶段安排

| 阶段 | 内容 | 交付 | 决策门 |
|---|---|---|---|
| 0（本报告） | 环境与资产审查 | 本文档 | 你确认（可转独立技术审查） |
| 1 单任务闭环 | tasks / model_adapter / evaluator v0 / store / run_pilot；A 组原著上文基线 | 一条命令跑通"加载→生成→双轨评估→落库"；单元测试 | §5 验收全过 |
| 2 生成器+基础搜索 | context_generator（7 策略）+ random + iterative；leakage v0；API 限流预算 | 同一任务 A/B/C 组对比 | 泄漏惩罚下搜索组 J 优于随机组（≥1 任务，幅度 ≥0.1 nats/token），否则回修生成器/泄漏检测 |
| 3 完整搜索+对照 | evolutionary + beam；事件层泄漏（复用 narrative）；A~F 六组；≥20 任务 × ≥3 留出书；配对统计；Q=f(C) | 实验库 + 曲线 + 统计报告 | 搜索组在留出书上稳定优于随机与 A 组（配对检验 + 效应量 + CI）；泄漏率低于阈值 |
| 4 多智能体 | Character / Narrative / Critic / LeakageAuditor + 固定本体反馈 + 动态调度 | E 组 vs D 组等预算对比 | 等预算下多智能体优于单智能体搜索；若不优，如实报告"无增益"（也是结论） |
| 5 UI + 报告 | Streamlit 六页 + 盲评 + 论文式报告 | 可复现实验包 | 盲评流程跑通，数据/图表可导出 |

## 5. 阶段 1 验收标准（逐条可检验）

运行命令（开发完成后）：

```bat
cd /d D:\AI小说项目
venv\Scripts\python.exe scripts\oics\run_pilot.py --task pilot_001
```

1. **任务构造**：从留出书自动选 1 个纯叙事情节（跳过前置页），截 300–500 字 Y*（句界对齐），原著上文取 800 字尾窗；任务文件 public/secret 分离；断言目标书不在训练书目。
2. **模型加载**：7B 基座 + xuanhuan_lora_7b，4bit，峰值显存 ≤7.5GB 无 OOM；记录加载耗时/显存/版本。
3. **A 组基线**：原著上文 → 固定种子自由生成（temp/top_p/max_tokens 来自配置）+ J_lp；输出续写全文。
4. **教师强制正确性**：单元测试验证 J_lp 与逐 token 手算一致；前缀掩码不进 loss；sanity：J_lp(X, Y*) > J_lp(X, 同长随机文本)。
5. **评估 v0**：字符 n-gram 重叠 / 词重叠 / 长度 / 风格六维（复用 metrics.py）+ J_lp，分量化输出。
6. **落库**：SQLite tasks/candidates/evals 行完整；JSON + markdown 对比报告写入 `logs\oics\`。
7. **缓存与复现**：二次运行命中生成缓存（秒级）；同种子两次输出一致。
8. **隔离基础设施**：断言生成器输入不含 Y* 子串（阶段 1 生成器未接入，但接口与断言先就位）。
9. **诚实性**：所有输出为真实运行，无模拟数据；未实现项（语义相似度/事件匹配）显式标注"阶段 2/3"。

## 6. 待你确认的决策点

- **D1 落位**：`scripts\oics\` 子包（推荐，复用 common/narrative）vs 独立 `OICS\` 仓库？
- **D2 生成器 API**：DeepSeek 充值（推荐，客户端默认，pilot 成本几元）/ 其他 OpenAI 兼容服务（给 BASE_URL/MODEL/KEY）/ 阶段 1 先不接 API（仅 A 组）？
- **D3 pilot 目标**：从留出书自动选（推荐）vs 你指定书/章？
- **D4 算力**：本地 4060 跑 pilot（推荐，免费）vs AutoDL 4090（¥2.18/h，需开机，阶段 3 批量再上）？
- **D5 依赖审批**：阶段 2 加 sentence-transformers + BGE-small-zh-v1.5（约 100MB，D 盘）；阶段 5 加 streamlit。阶段 1 零新增。

## 7. 未验证项（诚实边界）

- 7B+LoRA 的实际加载/生成/显存占用未实测（阶段 1 第一步）；§1.4 的显存与速度为估算。
- AutoDL 实例当前状态与余额未核实（会话记录截至 2026-11-21）。
- DeepSeek 当前余额未核实（2026-11-20 记录为欠费）。
- 实际训练样本数 ~7.7k 章由 1920 步 × 有效 batch 8 ÷ 2 epoch 反推；本地 checkpoint-1920 缺 trainer_state.json，完整日志在云端。
- transformers 5.5.0 与 adapter（peft 0.21.3 保存）的加载兼容性未验证。
- val/训练书目不相交是流水线声明口径，阶段 1 将用溯源逐书断言。

---

本报告未修改任何现有文件、未写业务代码。确认后按 §5 进入阶段 1。
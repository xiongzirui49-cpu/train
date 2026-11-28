# 从 NovelLab 到 UQ-Lab：逐文件迁移方案

> 审计基准：`D:\AI小说项目` 2026-11-24 底层重构后的代码（git `d1819ac`）。
> 原则：**原项目保持可运行（NovelLab）**，UQ-Lab 是独立新仓库，只吸收工程能力，
> 不带走小说语料、LoRA 权重、续写提示词与个人文档。

## 处置类别

- **迁移**：逻辑通用，几乎原样搬入 UQ-Lab（去小说耦合）。
- **改造**：保留骨架，替换研究对象/口径。
- **拆分**：一个文件里通用与专用部分分离，通用部分入核心。
- **废弃**：UQ 平台不需要，留在 NovelLab。
- **新写**：原项目没有，UQ 研究必需。

## 一、公共库 `scripts/common/`

| 原文件 | 处置 | UQ-Lab 去向 | 说明 |
|---|---|---|---|
| `paths.py` | 改造 | `src/config.py` | 环境变量覆盖路径的思想保留；去掉 `D:\ai`、模型/LoRA 常量，改为 `UQ_DATA_DIR/UQ_OUTPUT_DIR` + 配置驱动 |
| `data_io.py` | 迁移 | `src/data/schema.py` | `iter_jsonl`/蓄水池抽样原样保留；删除 instruction/messages 双格式兼容（UQ 用统一 Sample） |
| `pollution.py` | 拆分 | `src/data/processor.py` | 行级清洗框架保留；小说广告/水印词表移出核心，改为 `drop_patterns` 参数注入 |
| `model_loader.py` | 改造 | `src/models/qwen.py` | 统一加载/chat template/推理模式保留；去掉小说 SYSTEM_PROMPT 与 generate，改分类 verbalizer 读出；4bit 从 unsloth 改为可选 bitsandbytes（跨平台） |
| `llm_client.py` | 迁移(备用) | 暂不入核心 | OpenAI 兼容+缓存+重试可作阶段四 QA 判官；注意 R9 缓存冻结采样多样性问题 |
| `metrics.py` | 废弃 | — | 网文六维质量分是文本统计代理，**不能当预测正确性标签**；留 NovelLab |
| `prompts.py` | 废弃 | — | 小说续写 SYSTEM_PROMPT，与 UQ 无关 |

## 二、评估 `evaluation/`

| 原文件 | 处置 | UQ-Lab 去向 | 说明 |
|---|---|---|---|
| `eval_nll.py` | 改造 | `src/signals/entropy.py::sequence_nll` + `src/evaluation/classification.py` | 教师强制 NLL 按 token 加权口径保留；分类 NLL/Brier 新写 |
| `eval_novel.py` | 改造 | `experiments/run_experiment.py` + `src/visualization/report.py` | 「抽样→推理→对照→CSV+汇总」闭环升级为「预测→UQ→校准→指标→报告」；盲评框架思想保留为统一对照评估 |

## 三、编排与训练

| 原文件 | 处置 | UQ-Lab 去向 | 说明 |
|---|---|---|---|
| `run_all.py` | 改造 | `src/logging_utils.py` + `experiments/run_experiment.py` | 全程落日志/预检思想保留；阶段表改为六层流水线 |
| `training/train.py` | 拆分 | `src/uncertainty/evidence.py`、`src/models/classifier.py` | 「冻结 backbone + 轻量头 + 续训/checkpoint」工程经验保留；QLoRA 续写训练留 NovelLab，UQ 只训练证据头/softmax 对照头 |
| `training/train_*_cloud.py` 等薄包装 | 废弃 | — | 云端续写训练专用 |
| `data/` 流水线（pipeline/、filter/sample/to_sharegpt 等） | 废弃 | — | 小说切章/转格式专用；UQ 数据层用注册表 + 标准任务集 |
| `narrative/`（schema/extract/judge/knowledge_graph/rhythm…） | 废弃(核心外) | 阶段四可选 | 事件抽取/因果图/判官可作 QA 评估扩展，不进 MVP |
| `research/base_features.py`、`style_features.py` | 废弃(核心外) | — | 51 维风格特征是小说风格分析，非预测正确性标签 |
| `research/manifold_run.py` | 改造(备用) | 统计检验基础设施参考 | 置换检验/配对设计思想可用于阶段三显著性；代码暂不搬入 |
| `serving/`（serve_novel.py、web/） | 废弃 | `app/dashboard.py` 另建 | 续写服务留 NovelLab；UQ 看板只读 outputs |
| `test/` | 改造 | `tests/` | 冒烟/回归测试习惯保留，重写为 UQ 指标与流水线单测 |

## 四、数据 / 模型 / 产物 / 文档

| 原资产 | 处置 | 说明 |
|---|---|---|
| `chapters/ extracted/ cleaned/ datasets/ raw/`（约 40GB 小说语料） | **不入库** | 版权受限，绝不随 UQ-Lab 发布；只开源数据接口与公开数据集配置 |
| `models/`（Qwen 权重 17GB）、`output/`（LoRA） | **不入库** | 权重不随仓库分发；README 给来源与许可证，本地路径用 `--model-path` |
| `cloud/`、`cloud_bundle.zip`、`venv/`、`logs/`、`llm_cache/`、`_archive/`、`.idea/` | **不入库** | 环境/缓存/归档/个人配置 |
| `_user_knowledge_doc.md`、`学习讲义*.md`、`重构报告*.md`、`Python代码汇总.md`、`OICS_阶段0*.md` | **不入库** | 个人/项目内部文档；OICS 方案作为研究路线参考留在 NovelLab |

## 五、UQ-Lab 新写模块（原项目没有）

| 模块 | 文件 | 职责 |
|---|---|---|
| 信号 | `signals/logits.py`、`entropy.py`、`features.py` | softmax/能量、预测熵/max-p、特征标准化 |
| UQ 方法 | `uncertainty/dirichlet.py`、`evidence.py`、`ensemble.py`、`entropy.py` | Dirichlet 证据数学+EDL 头、集成认知/数据分解、熵基线 |
| 校准 | `calibration/temperature.py`、`metrics.py` | Temperature Scaling、ECE/MCE |
| 评估 | `evaluation/classification.py`、`ood.py`、`reliability.py` | Acc/NLL/Brier、AUROC/AUPR/FPR95、风险覆盖 |
| 可视化 | `visualization/*` | 可靠性图、不确定性分布、风险覆盖、ID/OOD、报告 |

## 六、保留旧项目可运行性的保证

1. UQ-Lab 位于 `D:\AI小说项目\uq-lab`，**独立目录、独立 git**，不修改 NovelLab 任何文件。
2. 复用原项目 `venv` 解释器运行（依赖已满足），不改动其环境。
3. 本地 Qwen 权重通过 `--model-path` 只读引用，不复制、不移动。
4. NovelLab 的 `run_all.py`、续写服务、训练入口全部原样可用。
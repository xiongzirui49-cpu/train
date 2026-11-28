# 数据准备与许可证

UQ-Lab **只开源数据接口与配置，不开放数据本体**。请按下列说明自行获取公开数据集，
放入 `data/processed/<name>/<split>.jsonl`（统一 Sample 格式），或用 HF 来源自动拉取。

## 统一格式（每行一个 JSON）

```json
{"sample_id":"sst2-test-0","task":"classification","input":"a stirring , funny and finally transporting re-imagining of beauty and the beast","label":1,"split":"test","distribution":"ID"}
```

## 内置 demo（无需下载，仅验证流程）

- `demo_sentiment`：36 条英文情感句（二分类），train/cal/test = 16/8/12。
- `demo_news`：12 条新闻体句子，作 OOD 对照。
- ⚠️ demo 只验证工程正确性，**不代表任何真实基准结论**。

## 公开数据集

| 数据集 | 任务 | 来源 | 许可证 / 使用条款 |
|---|---|---|---|
| SST-2 | 二分类情感 | HF `glue/sst2`（Stanford Sentiment Treebank） | 研究用途；遵循 GLUE / Socher et al. 2013 条款 |
| AG News | 4 类新闻 | HF `ag_news`（ComeToMyHead 学术新闻语料） | 学术研究免费使用；见 Zhang et al. 2015 |
| SQuAD 2.0 | 问答（阶段四） | HF `rajpurkar/squad_v2` | CC BY-SA 4.0 |

### 方式 A：HF 自动拉取（需联网）

```bat
pip install datasets
python run.py --dataset sst2 --model qwen --method temperature --experiment sst2_ts
```

国内可设镜像：`set HF_ENDPOINT=https://hf-mirror.com`。

### 方式 B：本地 jsonl（离线 / 内网推荐）

把数据转成统一格式后放到 `data/processed/sst2/{train,cal,test}.jsonl`，
并把 `configs/datasets/sst2.json` 的 `"source"` 改为 `"local"`（去掉 hf 字段）。

## OOD 设计示例

- 分类 ID 用 AG News，OOD 用 SST-2 / 情感文本（领域漂移）。
- `--ood-dataset <name>` 指定后自动计算 AUROC / AUPR / FPR@95TPR。
- 真正的 ID/OOD 关系由训练/校准/测试分布设计决定，不能仅靠字段名。

## 模型来源与许可证

| 模型 | 来源 | 许可证 |
|---|---|---|
| Qwen2.5-1.5B-Instruct | HF `Qwen/Qwen2.5-1.5B-Instruct` | Apache-2.0 |
| Qwen2.5-7B-Instruct | HF `Qwen/Qwen2.5-7B-Instruct` | Apache-2.0 |

权重不随仓库分发；本地已有目录用 `--model-path` 只读引用。
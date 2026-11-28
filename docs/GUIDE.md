# UQ-Lab 上手指南

## 1. 这是什么

UQ-Lab 是一个**轻量级大语言模型不确定性量化（UQ）实验平台**，回答一个问题：
> 模型给出一个预测时，它「有多确定」？这个确定程度可信吗？遇到没见过的分布会怎样？

它**不是**小说续写工具。研究对象是「任务数据 → 模型预测 → 不确定性估计 → 校准 → 可靠性评估」，
服务李春老师课题组的不确定性量化研究（Dirichlet / 证据深度学习 / 信息几何）。

六层流水线，每层职责单一、可独立替换：

```
数据 Data → 模型 Model → 信号 Signals → 不确定性 UQ → 校准 Calibration → 评估 Evaluation → 可视化
```

- **数据层**：统一 `Sample` 结构，注册表按名字加载数据集（换数据集不改代码）。
- **模型层**：`ModelAdapter` 统一接口（load/predict/get_features），目前 Qwen + mock。
- **信号层**：logits→softmax、预测熵、max-p、能量、隐藏层特征。
- **UQ 方法层**：熵基线 / Temperature Scaling / Dirichlet 证据头 / 多种子集成（认知/数据分解）。
- **评估层**：Accuracy / NLL / Brier / ECE / OOD-AUROC / FPR95 / 风险–覆盖率。
- **可视化层**：可靠性图、不确定性分布、ID/OOD 分离图、Markdown 报告。

与 NovelLab（原小说项目）的关系：UQ-Lab 只吸收其工程能力（数据读写/模型加载/日志/评估闭环），
**不带走**小说语料、LoRA、续写提示词。NovelLab 保持独立可运行。

## 2. 环境

```bat
cd D:\AI小说项目\uq-lab
rem 复用原项目 venv（依赖已满足），或新建：
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt   rem torch 先按官网装对应 CUDA 版
```

核心指标/数学/画图只需 `numpy scipy matplotlib`；跑真实模型需 `torch transformers`。
无 GPU 也能用 `--model mock` 跑通全流程。

## 3. 导入数据（三种方式）

统一格式（每行一个 JSON）：
```json
{"sample_id":"x-test-0","task":"classification","input":"a great movie","label":1,"split":"test","distribution":"ID"}
```

### 方式 A：内置 demo（零导入，先跑通）
`demo_sentiment`（情感二分类）+ `demo_news`（OOD 对照），直接 `--dataset demo_sentiment`。
⚠️ 只验证流程，不代表真实结论。

### 方式 B：公开数据集自动拉取（需联网）
```bat
pip install datasets
set HF_ENDPOINT=https://hf-mirror.com   rem 国内镜像（可选）
python run.py --dataset sst2 --model qwen --method temperature --experiment sst2_ts
```
已配好 `sst2` / `agnews`（见 `configs/datasets/`）。新增 HF 数据集 = 复制一份配置改字段映射。

### 方式 C：自有数据（CSV / JSONL，离线推荐）
```bat
python tools\import_data.py --input mydata.csv --name mytask --text-col text --label-col label --ratios 0.8 0.1 0.1
```
- 自动切 train/cal/test，标签为字符串时自动映射成 0..K-1。
- 产出 `data/processed/mytask/{train,cal,test}.jsonl`。
- 复制 `configs/datasets/_template_local.json` 为 `mytask.json`，改 `name/num_classes/labels`，`source` 保持 `local`。
- 然后 `python run.py --dataset mytask --model qwen --method dirichlet --experiment mytask_dir`。

### 切分与 ID/OOD 设计（重要）
- **train**：拟合证据头/分类头；**cal**：拟合温度、早停；**test**：只用来出指标，绝不参与训练。
- `distribution` 字段只是标记；真正的 ID/OOD 由你选的数据决定。
  例：ID 用 AG News，`--ood-dataset sst2` 作跨域 OOD，自动算 AUROC/FPR95。

## 4. 训练

**关键概念：UQ-Lab 冻结 LLM backbone，只训练轻量「头」**，普通显卡即可：

| 方法 | 训练什么 | 命令 |
|---|---|---|
| `temperature` | 单参数 T（cal 集 NLL 最小化，秒级） | `--method temperature` |
| `dirichlet` | Softplus 证据头（EDL 损失+退火 KL） | `--method dirichlet` |
| `ensemble` | 多个证据头（不同种子） | `--method ensemble` |
| `softmax`/`entropy`/`energy` | 不训练，直接读 logits | `--method softmax` |

```bat
rem 真实 Qwen + Dirichlet 证据头（本地权重只读引用）
python run.py --dataset demo_sentiment --model qwen ^
  --model-path D:\AI小说项目\models\Qwen2.5-1.5B-Instruct ^
  --method dirichlet --ood-dataset demo_news --experiment qwen_dir --device cuda

rem 调证据头超参
python run.py ... --method dirichlet --epochs 100
```
超参在 `configs/experiments/*.json` 的 `evidence`（hidden_dim/epochs/lr/kl_anneal_steps/n_heads）或 CLI `--epochs`。

产物在 `outputs/<实验>_<时间戳>/`：`evidence_head_0.pt`（头权重+标准化器）、
`logits_*.npy`、`features_*.npy`、`predictions.jsonl`、`metrics.json`、`report.md`、图。

**复用预测换方法（不重跑 backbone）**：
```bat
python run.py --method ensemble --reuse-dir outputs\qwen_dir_20261128_225309 --experiment ens_reuse
```

> 想微调整个 LLM（QLoRA 续写）？那是 NovelLab 的 `scripts/training/train.py`，不在 UQ-Lab。
> UQ-Lab 的定位是「冻结 backbone + 不确定性头/校准」，两者分工不同。

## 5. 看懂结果

`metrics.json` / `report.md` 里：
- **accuracy**：分类正确率。
- **nll / brier**：概率与真实标签的匹配（越小越好）。
- **ece / mce**：置信度与实际正确率的校准差距（越小越校准）。
- **ood.auroc / fpr_at_95tpr**：不确定性区分 ID/OOD 的能力（AUROC 越大、FPR95 越小越好）。
- **aurc**：风险–覆盖率曲线下面积（只接受高置信样本时的错误率，越小越好）。
- **error_detection_auroc**：不确定性能否挑出预测错误的样本。

三个研究陷阱（详见 `docs/ROADMAP.md`）：熵≠不确定性全部；S=Σα 不是真实证据量；信息几何≠性能保证。

## 6. 云端协同开发（AutoDL 云 GPU + 本地）

分工原则：**重活（backbone 前向提特征）放云端 GPU，轻活（换 UQ 方法/校准/画图）放本地 CPU**。
靠 `--reuse-dir` 衔接，大文件不进 git。

### 云端（AutoDL Linux，4090）
```bash
git clone https://github.com/xiongzirui49-cpu/train.git uq-lab && cd uq-lab
pip install -r requirements.txt        # torch 按云端 CUDA 装
# 提特征 + 跑方法（模型在云端数据盘）
python run.py --dataset sst2 --model qwen --model-path /root/autodl-tmp/models/Qwen2.5-7B-Instruct \
  --method dirichlet --ood-dataset agnews --experiment cloud_sst2 --device cuda
```
产出 `outputs/cloud_sst2_*/`（含 `features_*.npy`、`logits_*.npy`）。

### 把预测结果带回本地（不走 git）
- AutoDL 控制台「文件下载」，或 `scp`/网盘，把 `outputs/cloud_sst2_*/` 拷到本地同名目录。
- 这些 `.npy/.pt` 已被 `.gitignore` 排除，**不要 commit**。

### 本地重算（无需 GPU）
```bat
python run.py --method ensemble --reuse-dir outputs\cloud_sst2_20261128_xxxx --experiment local_ens
python run.py --method temperature --reuse-dir outputs\cloud_sst2_20261128_xxxx --experiment local_ts
```
同一批云端特征，本地秒级换方法、出统一报告——这就是云地协同的核心。

### 环境同步
- 依赖以 `requirements.txt` 为准；torch/CUDA 各端按官网装。
- 代码/配置/文档走 git；数据/权重/预测产物走云盘或 HF，**永不进 git**。

## 7. 命令速查

```bat
python -m unittest discover -s tests -v          rem 跑全部单测
python run.py --model mock --method softmax --experiment smoke
python run.py --model mock --method dirichlet --ood-dataset demo_news --experiment dir
python run.py --dataset sst2 --model qwen --method temperature --experiment sst2
python run.py --method ensemble --reuse-dir outputs\<dir> --experiment reuse
streamlit run app\dashboard.py                   rem 可选看板（pip install streamlit）
```
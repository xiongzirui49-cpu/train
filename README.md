# UQ-Lab

面向开源大语言模型的**轻量级不确定性量化（UQ）、校准与分布外（OOD）可靠性评估平台**。

由小说续写项目（NovelLab）的成熟工程能力抽象而来：数据接口、模型加载、批量实验、
NLL 评估、日志与可复现落盘被保留并通用化；研究对象换成「任务数据 → 模型预测 →
不确定性估计 → 校准 → 可靠性评估」。服务李春老师课题组与小组统一实验。

> 定位红线：小说质量分 / 51 维风格特征 / 盲评结果**不是**预测正确性标签。
> UQ 实验必须有可验证的任务标签（分类 gold label）。详见 [docs/ROADMAP.md](docs/ROADMAP.md)。

**新手必读**：[docs/GUIDE.md](docs/GUIDE.md)（是什么/导入数据/训练/云端协同）·
[CONTRIBUTING.md](CONTRIBUTING.md)（GitHub 多人协作规范）。

## 六层架构

```
数据 Data → 模型 Model → 信号 Signals → 不确定性 UQ → 评估 Evaluation → 可视化 Visualization
```

每层只负责一种职责，通过统一 `Sample` 结构与预测字典传递结果：
换模型不改评估代码，加 UQ 方法不改数据代码。

```
uq-lab/
├── run.py                  命令行入口
├── configs/                models / datasets / experiments（JSON，改配置不改代码）
├── data/                   raw / processed / splits（数据本体不入库，见 data/README.md）
├── src/
│   ├── data/               schema(Sample) / loader / processor / registry
│   ├── models/             base(ModelAdapter) / qwen / mock / classifier
│   ├── signals/            logits / entropy / features
│   ├── uncertainty/        entropy(基线) / dirichlet / evidence / ensemble
│   ├── calibration/        temperature / metrics(ECE)
│   ├── evaluation/         classification / ood / reliability
│   └── visualization/      reliability_diagram / uncertainty_plot / report
├── experiments/            run_experiment.py（六层编排）
├── outputs/                每次实验：config / 预测 / 指标 / 图表 / 报告 / 权重
├── tests/                  unittest（指标数学 / Dirichlet / 校准 / 端到端）
├── app/                    dashboard.py（可选 Streamlit 只读看板）
└── docs/                   MIGRATION.md（逐文件迁移）/ ROADMAP.md（路线与陷阱）
```

## 安装

```bat
python -m venv venv
venv\Scripts\activate
rem 先按官网装对应 CUDA 的 torch：https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

核心指标 / Dirichlet 数学 / 可视化只需 `numpy scipy matplotlib`；模型层需 `torch transformers`。
本仓库已用 NovelLab 的 venv（torch 2.12+cu126 / transformers 5.5）验证通过。

## 快速开始

```bat
rem 1) 无 GPU 冒烟（mock 模型 + 内置 demo，含 OOD 与温度缩放对比）
python run.py --dataset demo_sentiment --model mock --method softmax --ood-dataset demo_news --experiment smoke

rem 2) Dirichlet 证据头（冻结 backbone，只训轻量头）
python run.py --dataset demo_sentiment --model mock --method dirichlet --ood-dataset demo_news --experiment dir_demo

rem 3) 真实 Qwen（本地权重只读引用）
python run.py --dataset demo_sentiment --model qwen --model-path D:\AI小说项目\models\Qwen2.5-1.5B-Instruct --method dirichlet --ood-dataset demo_news --experiment qwen_dir --device cuda

rem 4) 公开基准（需 pip install datasets）
python run.py --dataset sst2 --model qwen --method temperature --experiment sst2_ts

rem 5) 复用历史 logits 换方法，不重跑 backbone
python run.py --method ensemble --reuse-dir outputs\qwen_dir_20261128_225309 --experiment ens_reuse
```

## 方法与方法论

| 方法 | 不确定性信号 | 说明 |
|---|---|---|
| `softmax`/`maxprob` | 1 − max p | 最基线 |
| `entropy` | H(p) | 预测分布分散度 |
| `energy` | T·logsumexp(z/T) | 自由能（Liu 2020） |
| `temperature` | 1 − max p（缩放后） | 单参数 T 在 cal 集拟合，argmax 不变 |
| `dirichlet` | u = K/S | Softplus 证据头 + EDL 损失（Sensoy 2018） |
| `ensemble` | 认知 = H(mean) − mean(H) | 多种子证据头 BALD 分解认知/数据 |

指标：Accuracy / NLL / Brier / ECE / MCE / OOD-AUROC / AUPR / FPR@95TPR /
风险–覆盖率（AURC）/ 错误检测 AUROC。

**三个研究陷阱**（务必阅读 [docs/ROADMAP.md](docs/ROADMAP.md)）：
熵≠不确定性全部；S=Σα 不是真实证据量；信息几何≠性能保证。

## 可复现产物

每次实验在 `outputs/<name>_<时间戳>/` 保存：
`config.json`、`data_{train,cal,test}.jsonl`、`logits_*.npy`、`features_*.npy`、
`predictions.jsonl`（逐样本 probs/置信度/不确定性/正误）、`metrics.json`、
`report.md`、可靠性图/不确定性分布/风险覆盖/ID-OOD 图、证据头权重。

## 测试

```bat
python -m unittest discover -s tests -v
```

27 项：指标数学、Dirichlet/EDL（numpy↔torch 一致）、温度缩放、数据层、端到端 mock 全方法。

## 开源合规

- 代码 MIT（见 [LICENSE](LICENSE)）。
- **不含**小说语料、模型权重、个人文档、密钥；数据/模型来源与许可证见 [data/README.md](data/README.md)。
- 逐文件迁移审计见 [docs/MIGRATION.md](docs/MIGRATION.md)；原 NovelLab 保持可运行。

## 局限

- verbalizer 多 token 仅用首 token（近似读出）；开放式生成不能照搬分类读出。
- 内置 demo 仅验证流程，真实结论须在 SST-2/AG News + 跨域 OOD 上取得。
- 阶段四（QA / 信息几何）尚未实现。
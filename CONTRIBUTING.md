# 贡献与多人协作规范（GitHub）

本仓库面向研究小组多人协作。核心原则：**代码/配置/文档进 git，数据/权重/实验产物不进 git**。

## 1. 分支模型

- `main`：受保护，始终可运行、单测通过。只接受 Pull Request 合入。
- `feat/<主题>`：新功能（如 `feat/squad-qa`、`feat/fisher-rao`）。
- `fix/<主题>`：修复。
- `exp/<主题>`：实验性探索，合入前需整理。

外部贡献者用 Fork + PR；小组成员可直接在本仓库建分支。

## 2. 标准流程

```bash
# 1) 克隆（首次）
git clone https://github.com/xiongzirui49-cpu/train.git uq-lab
cd uq-lab
pip install -r requirements.txt

# 2) 同步主干并建分支
git checkout main && git pull
git checkout -b feat/my-feature

# 3) 开发 + 自测（必须通过）
python -m unittest discover -s tests

# 4) 提交（小步、信息清晰）
git add src/uncertainty/new_method.py tests/test_new_method.py
git commit -m "feat(uncertainty): 添加 XXX 不确定性方法 + 单测"

# 5) 推送并开 PR
git push -u origin feat/my-feature
# 在 GitHub 网页点 "Compare & pull request"，填写动机/做法/验证，指定 reviewer
```

PR 合入后删除分支；`main` 更新后各分支 `git rebase main` 保持同步。

## 3. 提交信息规范

`<type>(<scope>): <说明>`，type ∈ feat / fix / docs / test / refactor / exp / chore。
例：`fix(calibration): ECE 空箱处理`、`docs(guide): 补充云端协同`。

## 4. 质量门槛（PR 合入前必须满足）

- `python -m unittest discover -s tests` 全过；新方法须附单测。
- 不破坏六层接口：换数据集不改模型代码，加方法不改数据代码。
- 指标实现注明口径与参考（如 Brier 是否除 K、AUROC 正类约定）。
- 研究效度：不得用小说质量分/风格特征当正确性标签（见 `docs/ROADMAP.md`）。

## 5. 什么进 git，什么不进

| 进 git | 不进 git（.gitignore 已排除） |
|---|---|
| `src/`、`configs/`、`tests/`、`docs/`、`tools/`、`run.py` | `data/raw|processed|splits/` 数据本体 |
| `requirements.txt`、`README`、`LICENSE` | `models/`、`*.safetensors/*.pt/*.npy` 权重与特征 |
| 实验**配置**与随机种子 | `outputs/` 实验产物、`venv/`、缓存、密钥 |

- 数据共享：放 HF / 网盘 / AutoDL 数据盘，仓库里只留**配置与下载说明**（`data/README.md`）。
- 实验复现：把 `configs/experiments/<name>.json` + seed 入库；产物用 `--reuse-dir` 在组内传递。
- **严禁**提交 API key、个人文档、版权小说语料。

## 6. GitHub 仓库设置建议（维护者在网页操作）

- Settings → Branches → Add branch protection rule（`main`）：
  - Require a pull request before merging（至少 1 人 review）。
  - Require status checks to pass（可接 CI 跑单测）。
  - Restrict pushes（禁止直推 main）。
- Issues：用标签 `bug / enhancement / experiment / question` 分派任务。
- 可选 CI：`.github/workflows/tests.yml` 在 PR 上跑 `python -m unittest`（CPU 即可，mock 不依赖 GPU）。

## 7. 云端与本地分工（详见 docs/GUIDE.md §6）

- 云端 GPU：backbone 前向提特征/跑大模型 → 产出 `features_*.npy`。
- 本地 CPU：`--reuse-dir` 换 UQ 方法/校准/画图。
- 代码走 git，预测产物走云盘，互不污染。

## 8. 角色

- **Maintainer**：review/合入 PR、维护 main 与发布、管理仓库设置。
- **Member**：建分支开发、提 PR、补单测与文档、跑实验并分享配置。
- 新成员入门：读 `README.md` → `docs/GUIDE.md` → 跑 mock 冒烟 → 领一个 `good first issue`。
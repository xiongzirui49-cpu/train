# -*- coding: utf-8 -*-
"""实验配置：JSON 文件 + CLI 覆盖 + 默认值，三级合并（CLI > 配置 > 默认）。

设计迁移自原小说项目 pipeline_config.json 的「改配置不改代码」原则，
以及 train.py 的「CLI 参数 > 环境变量 > profile 默认值」优先级。
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = Path(os.getenv("UQ_OUTPUT_DIR") or PROJECT_ROOT / "outputs")
DATA_DIR = Path(os.getenv("UQ_DATA_DIR") or PROJECT_ROOT / "data")

DEFAULTS = {
    "task": "classification",
    "dataset": "demo_sentiment",
    "model": "mock",
    "method": "softmax",          # softmax|maxprob|entropy|energy|temperature|dirichlet|ensemble
    "experiment": "exp",
    "seed": 42,
    "limit": None,                # 每个 split 最多取 N 条（调试用）
    "device": "auto",             # auto|cuda|cpu
    "batch_size": 8,
    "model_path": None,           # 本地模型目录；None 时用模型配置里的 hf_id
    "ood_dataset": None,          # 指定后计算 OOD AUROC 等
    "calibration": True,          # 是否报告温度缩放前后对比
    "evidence": {                 # Dirichlet 证据头超参
        "hidden_dim": 128,
        "epochs": 60,
        "lr": 1e-3,
        "batch_size": 64,
        "kl_anneal_steps": 10,
        "n_heads": 3,             # method=ensemble 时的头数
    },
    "ece_bins": 15,
    "plots": True,
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_config(cli_args: dict, config_file: str | None = None) -> dict:
    """合并默认值、实验配置文件、CLI 参数。cli_args 中 None 视为未指定。"""
    cfg = dict(DEFAULTS)
    if config_file:
        cfg = _deep_merge(cfg, load_json(config_file))
    cfg = _deep_merge(cfg, {k: v for k, v in cli_args.items() if v is not None})

    # 数据集 / 模型配置：configs/datasets/<name>.json、configs/models/<name>.json
    cfg["dataset_cfg"] = load_json(CONFIG_DIR / "datasets" / f"{cfg['dataset']}.json")
    cfg["model_cfg"] = load_json(CONFIG_DIR / "models" / f"{cfg['model']}.json")
    if cfg.get("model_path"):
        cfg["model_cfg"]["model_path"] = cfg["model_path"]
    if cfg.get("ood_dataset"):
        cfg["ood_cfg"] = load_json(CONFIG_DIR / "datasets" / f"{cfg['ood_dataset']}.json")
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(pref: str = "auto") -> str:
    if pref in ("cuda", "cpu"):
        return pref
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
# -*- coding: utf-8 -*-
"""风险–覆盖率曲线与正确/错误样本的不确定性对比。

风险–覆盖：按置信度降序接受样本，coverage = 接受比例，
risk = 被接受样本中的错误率；AURC 为曲线下面积（越小越好）。
这比单看准确率更接近实际可靠性问题。
"""
from __future__ import annotations

import numpy as np

from .ood import auroc


def risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> dict:
    conf = np.asarray(confidence, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    order = np.argsort(-conf, kind="stable")
    corr_sorted = corr[order]
    n = len(conf)
    errors = np.cumsum(~corr_sorted)
    coverage = np.arange(1, n + 1) / n
    risk = errors / np.arange(1, n + 1)
    aurc = float(risk.mean())
    return {"coverage": coverage.tolist(), "risk": risk.tolist(), "aurc": aurc}


def uncertainty_by_correctness(uncertainty: np.ndarray, correct: np.ndarray) -> dict:
    u = np.asarray(uncertainty, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    out = {
        "mean_uncertainty_correct": float(u[corr].mean()) if corr.any() else None,
        "mean_uncertainty_incorrect": float(u[~corr].mean()) if (~corr).any() else None,
    }
    if corr.any() and (~corr).any():
        # 正类 = 预测错误：不确定性能否把错误样本挑出来
        out["error_detection_auroc"] = auroc(u[~corr], u[corr])
    else:
        out["error_detection_auroc"] = None
    return out
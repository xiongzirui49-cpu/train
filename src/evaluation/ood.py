# -*- coding: utf-8 -*-
"""OOD / 错误检测指标：AUROC、AUPR、FPR@95TPR。

约定：正类 = OOD（或「预测错误」），分数 = 不确定性（越大越像正类）。
AUROC 用 Mann–Whitney U 与平均秩处理并列，避免 sklearn 依赖。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_s = np.concatenate([pos, neg])
    ranks = rankdata(all_s, method="average")
    r_pos = ranks[:len(pos)].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def aupr(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Average Precision（正类 = OOD），按分数降序扫描。"""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    order = np.argsort(-s, kind="stable")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / len(pos))


def fpr_at_tpr(pos_scores: np.ndarray, neg_scores: np.ndarray,
               tpr: float = 0.95) -> float:
    pos = np.sort(np.asarray(pos_scores, dtype=np.float64))
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = pos[int(np.floor((1 - tpr) * len(pos)))]  # 达到 tpr 的最低阈值
    return float((neg >= thr).mean())


def detection_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict:
    return {"auroc": auroc(ood_scores, id_scores),
            "aupr_ood": aupr(ood_scores, id_scores),
            "fpr_at_95tpr": fpr_at_tpr(ood_scores, id_scores, 0.95)}
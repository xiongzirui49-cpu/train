# -*- coding: utf-8 -*-
"""分类可靠性指标：Accuracy / NLL / Brier。

约定：多分类 Brier = mean_i sum_k (p_ik - y_ik)^2（不除以 K）；
NLL 用自然对数，概率 clip 到 1e-12 防 log(0)。
"""
from __future__ import annotations

import numpy as np


def accuracy(probs: np.ndarray, labels: np.ndarray) -> float:
    return float((np.asarray(probs).argmax(axis=-1) == np.asarray(labels)).mean())


def nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    y = np.asarray(labels, dtype=int)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return float(((p - oh) ** 2).sum(axis=-1).mean())


def classification_metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    return {"accuracy": accuracy(probs, labels),
            "nll": nll(probs, labels),
            "brier": brier(probs, labels)}
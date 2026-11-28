# -*- coding: utf-8 -*-
"""传统 UQ 基线：从 logits/probs 直接产出不确定性分数（越大越不确定）。

softmax / maxprob：1 - max p
entropy：预测熵 H(p)
energy：T·logsumexp(z/T)（自由能的相反数）
"""
from __future__ import annotations

import numpy as np

from ..signals.logits import softmax, energy_score
from ..signals.entropy import predictive_entropy, max_prob


def baseline_confidence(method: str, logits: np.ndarray,
                        probs: np.ndarray | None = None) -> np.ndarray:
    if probs is None:
        probs = softmax(logits)
    if method in ("softmax", "maxprob"):
        return max_prob(probs)
    if method == "entropy":
        H = predictive_entropy(probs)
        return np.exp(-H)            #  perplexity 的倒数，单调于 -H
    if method == "energy":
        return -energy_score(logits)
    raise KeyError(f"未知基线方法：{method}")


def baseline_uncertainty(method: str, logits: np.ndarray,
                         probs: np.ndarray | None = None) -> np.ndarray:
    if probs is None:
        probs = softmax(logits)
    if method in ("softmax", "maxprob"):
        return 1.0 - max_prob(probs)
    if method == "entropy":
        return predictive_entropy(probs)
    if method == "energy":
        return -energy_score(logits)
    raise KeyError(f"未知基线方法：{method}")


BASELINE_METHODS = ("softmax", "maxprob", "entropy", "energy")
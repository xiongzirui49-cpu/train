# -*- coding: utf-8 -*-
"""Temperature Scaling（Guo et al. 2017）：单参数 T，在校准集上最小化 NLL。

只缩放 logits，不改变 argmax，因此准确率不变、校准改善。
用 scipy 有界标量优化，无需 torch，CPU 秒级。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from ..signals.logits import softmax, log_softmax


def fit_temperature(logits: np.ndarray, labels: np.ndarray,
                    bounds: tuple[float, float] = (0.05, 10.0)) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=int)

    def nll(T: float) -> float:
        lp = log_softmax(z, temperature=T)
        return float(-lp[np.arange(len(y)), y].mean())

    res = minimize_scalar(nll, bounds=bounds, method="bounded",
                          options={"xatol": 1e-4})
    return float(res.x)


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    return softmax(logits, temperature=T)
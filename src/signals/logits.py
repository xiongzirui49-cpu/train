# -*- coding: utf-8 -*-
"""数值稳定的 logits → 概率 / 能量分数。"""
from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def log_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """自由能 -T·logsumexp(z/T)；越小越「确定」（Liu et al. 2020）。"""
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    m = z.max(axis=-1)
    lse = m + np.log(np.exp(z - m[..., None]).sum(axis=-1))
    return -temperature * lse
# -*- coding: utf-8 -*-
"""基础不确定性信号：预测熵、最大类别概率、token 级 NLL。

注意（研究陷阱一）：熵只描述预测分布的分散程度，不自动区分
认知不确定性与数据不确定性；低熵不代表正确，高熵不代表错误。
"""
from __future__ import annotations

import numpy as np


def predictive_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def max_prob(probs: np.ndarray) -> np.ndarray:
    return np.asarray(probs, dtype=np.float64).max(axis=-1)


def sequence_nll(token_logprobs: np.ndarray, mask: np.ndarray | None = None) -> float:
    """教师强制 NLL（迁移自 eval_nll.py 的口径：按 token 数加权平均）。

    token_logprobs: [n_tokens] 每个目标 token 的 log p；mask 可选。
    """
    lp = np.asarray(token_logprobs, dtype=np.float64)
    if mask is not None:
        lp = lp[np.asarray(mask, dtype=bool)]
    return float(-lp.mean()) if lp.size else float("nan")
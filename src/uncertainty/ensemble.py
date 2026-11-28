# -*- coding: utf-8 -*-
"""集成不确定性分解（回应研究陷阱一：熵 ≠ 单一不确定性）。

给定 M 个概率预测（多种子证据头 / MC dropout / 多模型）：
  总不确定性   = H( mean_m p_m )
  数据不确定性 ≈ mean_m H(p_m)      （各成员自身的分散）
  认知不确定性 ≈ 总 - 数据          （成员间分歧，BALD / 互信息）
认知部分才随「模型知识不足 / 分布外」增大，是 OOD 检测更合理的信号。
"""
from __future__ import annotations

import numpy as np

from ..signals.entropy import predictive_entropy


def ensemble_decompose(probs_list: np.ndarray) -> dict:
    """probs_list: [M, n, K] → 均值概率与三类熵。"""
    P = np.asarray(probs_list, dtype=np.float64)
    if P.ndim != 3:
        raise ValueError("probs_list 形状应为 [M, n, K]")
    mean_probs = P.mean(axis=0)
    total = predictive_entropy(mean_probs)
    aleatoric = predictive_entropy(P).mean(axis=0)
    epistemic = np.clip(total - aleatoric, 0.0, None)
    return {"probs": mean_probs, "total_entropy": total,
            "aleatoric": aleatoric, "epistemic": epistemic}


def dirichlet_ensemble(alphas: np.ndarray) -> dict:
    """多个 Dirichlet 头：概率期望取均值，u 取均值（混合矩近似）。"""
    A = np.asarray(alphas, dtype=np.float64)
    S = A.sum(axis=-1, keepdims=True)
    probs = (A / S).mean(axis=0)
    u = (A.shape[-1] / S).mean(axis=0).ravel()
    return {"probs": probs, "u": u}
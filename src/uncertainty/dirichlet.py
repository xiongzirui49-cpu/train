# -*- coding: utf-8 -*-
"""Dirichlet 分布数学（numpy/scipy 实现，推理与单测用；训练版见 evidence.py）。

参数化（Sensoy et al. 2018, Evidential Deep Learning）：
  证据 e_i >= 0，alpha_i = e_i + 1，S = sum_i alpha_i
  预测概率期望 p_hat_i = alpha_i / S
  总体不确定性量 u = K / S

研究陷阱二：S 只是该参数化下的证据强度相关量，依赖训练目标；
模型可能输出大证据却仍预测错误。必须检验 u 与正确率 / OOD 的关系，
不能把 S 直接当作「真实证据量」。
"""
from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln


def evidence_to_alpha(evidence: np.ndarray) -> np.ndarray:
    e = np.asarray(evidence, dtype=np.float64)
    if np.any(e < 0):
        raise ValueError("证据必须非负（应来自 Softplus 等输出层）")
    return e + 1.0


def dirichlet_mean(alpha: np.ndarray) -> np.ndarray:
    a = np.asarray(alpha, dtype=np.float64)
    return a / a.sum(axis=-1, keepdims=True)


def uncertainty_mass(alpha: np.ndarray) -> np.ndarray:
    a = np.asarray(alpha, dtype=np.float64)
    return a.shape[-1] / a.sum(axis=-1)


def kl_to_uniform(alpha: np.ndarray) -> np.ndarray:
    """KL( Dir(alpha) || Dir(1) )，逐样本。beta 全 1 时解析化简。"""
    a = np.asarray(alpha, dtype=np.float64)
    K = a.shape[-1]
    S = a.sum(axis=-1)
    return (gammaln(S) - gammaln(K) - gammaln(a).sum(axis=-1)
            + ((a - 1.0) * (digamma(a) - digamma(S)[..., None])).sum(axis=-1))


def edl_loss(alpha: np.ndarray, y_onehot: np.ndarray,
             kl_weight: float = 1.0) -> np.ndarray:
    """EDL 损失（逐样本）：Dirichlet 期望交叉熵 + 退火 KL 正则。

    CE 项用原始 alpha；KL 项用 alpha_tilde = y + (1-y)*alpha
    （把真实类的证据置 1，避免惩罚正确证据）——这是原论文的关键细节。
    """
    a = np.asarray(alpha, dtype=np.float64)
    y = np.asarray(y_onehot, dtype=np.float64)
    S = a.sum(axis=-1)
    ce = (y * (digamma(S)[..., None] - digamma(a))).sum(axis=-1)
    alpha_tilde = y + (1.0 - y) * a
    return ce + kl_weight * kl_to_uniform(alpha_tilde)
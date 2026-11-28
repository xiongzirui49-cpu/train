# -*- coding: utf-8 -*-
"""Dirichlet 证据头：冻结 backbone 特征 → Softplus MLP → 证据 → Dirichlet。

e = Softplus(f_theta(h))，alpha = e + 1。只训练轻量头，backbone 不动，
普通显卡即可实验。损失为 EDL（期望 CE + 退火 KL），与 dirichlet.py 同口径。
"""
from __future__ import annotations

import numpy as np


def build_evidence_head(in_dim: int, hidden: int, num_classes: int):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, num_classes), nn.Softplus())


def edl_loss_torch(evidence, y_onehot, kl_weight: float):
    import torch
    from torch.special import digamma, gammaln
    alpha = evidence + 1.0
    S = alpha.sum(dim=-1, keepdim=True)
    ce = (y_onehot * (digamma(S) - digamma(alpha))).sum(dim=-1)
    alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
    K = alpha.shape[-1]
    S_t = alpha_tilde.sum(dim=-1)
    kl = (gammaln(S_t) - gammaln(torch.tensor(float(K), device=alpha.device))
          - gammaln(alpha_tilde).sum(dim=-1)
          + ((alpha_tilde - 1.0) * (digamma(alpha_tilde)
                                    - digamma(S_t.unsqueeze(-1)))).sum(dim=-1))
    return (ce + kl_weight * kl).mean()


def train_evidence_head(Xtr, ytr, Xcal, ycal, num_classes: int,
                        hidden: int = 128, epochs: int = 60, lr: float = 1e-3,
                        batch_size: int = 64, kl_anneal_steps: int = 10,
                        device: str = "cpu", seed: int = 42):
    """返回 (head, scaler, history)。KL 权重按 epoch 线性退火到 1。"""
    import torch
    from ..signals.features import StandardScaler

    torch.manual_seed(seed)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = torch.tensor(scaler.transform(Xtr), dtype=torch.float32, device=device)
    Xcal_s = torch.tensor(scaler.transform(Xcal), dtype=torch.float32, device=device)
    ytr_oh = torch.nn.functional.one_hot(
        torch.tensor(np.asarray(ytr), dtype=torch.long, device=device),
        num_classes).float()
    ycal_oh = torch.nn.functional.one_hot(
        torch.tensor(np.asarray(ycal), dtype=torch.long, device=device),
        num_classes).float()

    head = build_evidence_head(Xtr_s.shape[1], hidden, num_classes).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    history, best_state, best_cal = [], None, float("inf")
    n = len(Xtr_s)
    for ep in range(epochs):
        w = min(1.0, (ep + 1) / max(kl_anneal_steps, 1))
        head.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = edl_loss_torch(head(Xtr_s[idx]), ytr_oh[idx], w)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            cal_loss = edl_loss_torch(head(Xcal_s), ycal_oh, 1.0).item()
        history.append({"epoch": ep, "kl_weight": w, "cal_edl": cal_loss})
        if cal_loss < best_cal:
            best_cal = cal_loss
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head, scaler, history


def evidence_predict(head, scaler, X, device: str = "cpu") -> dict:
    """返回 evidence / alpha / probs(Dirichlet 期望) / u(=K/S)。"""
    import torch
    with torch.no_grad():
        xs = torch.tensor(scaler.transform(X), dtype=torch.float32, device=device)
        e = head(xs).cpu().numpy().astype(np.float64)
    alpha = e + 1.0
    S = alpha.sum(axis=-1, keepdims=True)
    return {"evidence": e, "alpha": alpha,
            "probs": alpha / S, "u": (alpha.shape[-1] / S).ravel()}
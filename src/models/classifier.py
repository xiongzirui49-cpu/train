# -*- coding: utf-8 -*-
"""轻量 softmax 对照头：与 Dirichlet 证据头同特征、同预算的公平基线。

冻结 backbone，只训练小 MLP（普通 softmax + 交叉熵）。
阶段三用它回答「证据建模相对普通分类头到底带来了什么」。
"""
from __future__ import annotations

import numpy as np


def build_mlp(in_dim: int, hidden: int, out_dim: int):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim))


def train_softmax_head(Xtr, ytr, Xcal, ycal, num_classes: int,
                       hidden: int = 128, epochs: int = 60, lr: float = 1e-3,
                       batch_size: int = 64, device: str = "cpu", seed: int = 42):
    """返回 (head, scaler, history)。特征标准化只在 train 上 fit。"""
    import torch
    from ..signals.features import StandardScaler

    torch.manual_seed(seed)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = torch.tensor(scaler.transform(Xtr), dtype=torch.float32, device=device)
    ytr_t = torch.tensor(np.asarray(ytr), dtype=torch.long, device=device)
    Xcal_s = torch.tensor(scaler.transform(Xcal), dtype=torch.float32, device=device)
    ycal_t = torch.tensor(np.asarray(ycal), dtype=torch.long, device=device)

    head = build_mlp(Xtr_s.shape[1], hidden, num_classes).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    history, best_state, best_cal = [], None, float("inf")
    n = len(Xtr_s)
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(head(Xtr_s[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            cal_loss = loss_fn(head(Xcal_s), ycal_t).item()
        history.append({"epoch": ep, "cal_nll": cal_loss})
        if cal_loss < best_cal:
            best_cal = cal_loss
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head, scaler, history


def head_probs(head, scaler, X, device: str = "cpu") -> np.ndarray:
    import torch
    with torch.no_grad():
        xs = torch.tensor(scaler.transform(X), dtype=torch.float32, device=device)
        return torch.softmax(head(xs), dim=-1).cpu().numpy()
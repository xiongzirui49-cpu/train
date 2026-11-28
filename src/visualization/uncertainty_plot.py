# -*- coding: utf-8 -*-
"""不确定性分布（正确 vs 错误）、风险–覆盖率曲线、ID/OOD 分数分布。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_uncertainty_hist(uncertainty: np.ndarray, correct: np.ndarray,
                          out_path: str | Path, xlabel: str = "Uncertainty") -> Path:
    u = np.asarray(uncertainty)
    corr = np.asarray(correct, dtype=bool)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    bins = np.linspace(u.min(), u.max() + 1e-9, 25)
    if corr.any():
        ax.hist(u[corr], bins=bins, alpha=0.6, label="correct", color="#55A868")
    if (~corr).any():
        ax.hist(u[~corr], bins=bins, alpha=0.6, label="incorrect", color="#C44E52")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.set_title("Uncertainty by correctness")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_risk_coverage(rc: dict, out_path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.plot(rc["coverage"], rc["risk"], color="#4C72B0", lw=2)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Risk (error rate)")
    ax.set_title(f"Risk–Coverage (AURC={rc['aurc']:.4f})")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_ood_scores(id_scores: np.ndarray, ood_scores: np.ndarray,
                    out_path: str | Path, xlabel: str = "Uncertainty") -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    all_s = np.concatenate([id_scores, ood_scores])
    bins = np.linspace(all_s.min(), all_s.max() + 1e-9, 25)
    ax.hist(id_scores, bins=bins, alpha=0.6, label="ID", color="#4C72B0")
    ax.hist(ood_scores, bins=bins, alpha=0.6, label="OOD", color="#DD8452")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.set_title("ID vs OOD uncertainty")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
# -*- coding: utf-8 -*-
"""可靠性图（reliability diagram）：分箱置信度 vs 实际正确率 + 对角线。"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_reliability(bins: list[dict], out_path: str | Path,
                     title: str = "Reliability Diagram") -> Path:
    out_path = Path(out_path)
    centers, accs, confs, counts = [], [], [], []
    for b in bins:
        if b["count"] > 0:
            centers.append((b["lo"] + b["hi"]) / 2)
            accs.append(b["accuracy"])
            confs.append(b["confidence"])
            counts.append(b["count"])
    width = 1.0 / max(len(bins), 1)
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.bar(centers, accs, width=width * 0.9, alpha=0.75,
           color="#4C72B0", edgecolor="white", label="accuracy")
    ax.bar(centers, [c - a for c, a in zip(confs, accs)],
           bottom=accs, width=width * 0.9, alpha=0.45,
           color="#DD8452", edgecolor="white", label="gap")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
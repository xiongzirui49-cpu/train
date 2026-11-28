# -*- coding: utf-8 -*-
"""校准指标：ECE / MCE（等宽分箱）与分箱明细。"""
from __future__ import annotations

import numpy as np


def calibration_bins(probs: np.ndarray, labels: np.ndarray,
                     n_bins: int = 15) -> list[dict]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    conf = p.max(axis=-1)
    correct = (p.argmax(axis=-1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        n = int(mask.sum())
        bins.append({
            "lo": float(lo), "hi": float(hi), "count": n,
            "confidence": float(conf[mask].mean()) if n else None,
            "accuracy": float(correct[mask].mean()) if n else None,
        })
    return bins


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    bins = calibration_bins(probs, labels, n_bins)
    n = len(labels)
    return float(sum(b["count"] / n * abs(b["accuracy"] - b["confidence"])
                     for b in bins if b["count"] > 0))


def mce(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    bins = calibration_bins(probs, labels, n_bins)
    gaps = [abs(b["accuracy"] - b["confidence"]) for b in bins if b["count"] > 0]
    return float(max(gaps)) if gaps else 0.0
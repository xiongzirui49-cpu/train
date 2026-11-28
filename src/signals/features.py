# -*- coding: utf-8 -*-
"""特征工具：标准化器 + 哈希词袋（mock 模型与离线特征基线用）。"""
from __future__ import annotations

import hashlib
import re

import numpy as np


class StandardScaler:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.std

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    def load_state(self, d: dict) -> None:
        self.mean = np.asarray(d["mean"])
        self.std = np.asarray(d["std"])


def hashing_features(texts: list[str], dim: int = 128) -> np.ndarray:
    """确定性哈希词袋（无外部依赖）：词 → 桶计数，L2 归一化。"""
    X = np.zeros((len(texts), dim), dtype=np.float64)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z\u4e00-\u9fff]+", t.lower()):
            h = int(hashlib.sha1(w.encode("utf-8")).hexdigest(), 16)
            X[i, h % dim] += 1.0
        norm = np.linalg.norm(X[i])
        if norm > 0:
            X[i] /= norm
    return X
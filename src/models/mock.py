# -*- coding: utf-8 -*-
"""确定性 mock 分类器：无 GPU / 无网络时跑通全流程（冒烟与单测用）。

logits 来自情感词典计分 + 文本哈希噪声，特征为哈希词袋 + 词典计数。
它不是语言模型，结论只用于验证工程流程，不具备研究效度。
"""
from __future__ import annotations

import hashlib

import numpy as np

from .base import ModelAdapter
from ..signals.features import hashing_features

POS = {"excellent", "great", "love", "loved", "wonderful", "amazing", "good",
       "fantastic", "enjoyed", "enjoyable", "brilliant", "superb", "happy",
       "best", "perfect", "beautiful", "lovely", "outstanding", "moving",
       "friendly", "useful", "warm", "funny"}
NEG = {"bad", "terrible", "awful", "hate", "hated", "boring", "worst",
       "disappointing", "disliked", "poor", "dull", "horrible", "waste",
       "annoying", "broken", "dirty", "noisy", "rude", "cheap", "fails",
       "slow", "buggy", "useless", "ugly", "unhappy", "late", "weak",
       "unfriendly", "failure", "cold", "problems"}


def _lexicon(text: str) -> tuple[int, int]:
    words = text.lower().replace(",", " ").replace(";", " ").split()
    p = sum(w.strip(".!?") in POS for w in words)
    n = sum(w.strip(".!?") in NEG for w in words)
    return p, n


def _noise(text: str) -> float:
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF - 0.5) * 2.0  # [-1, 1]


class MockClassifier(ModelAdapter):
    name = "mock"
    num_classes = 2

    def load(self, model_cfg: dict, dataset_cfg: dict, device: str) -> None:
        self.noise_scale = float(model_cfg.get("noise_scale", 1.0))
        self.signal_scale = float(model_cfg.get("signal_scale", 1.6))

    def predict(self, texts: list[str], batch_size: int = 8) -> dict:
        logits = np.zeros((len(texts), 2), dtype=np.float64)
        for i, t in enumerate(texts):
            p, n = _lexicon(t)
            s = (p - n) * self.signal_scale + _noise(t) * self.noise_scale
            logits[i] = [-s, s]
        return self._pack(logits)

    def get_features(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        base = hashing_features(texts, dim=128)
        extra = np.zeros((len(texts), 3), dtype=np.float64)
        for i, t in enumerate(texts):
            p, n = _lexicon(t)
            extra[i] = [p, n, p - n]
        return np.concatenate([base, extra], axis=1)
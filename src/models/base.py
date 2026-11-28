# -*- coding: utf-8 -*-
"""模型层统一接口。

任何模型只要实现 load / predict（get_features 可选），就能接入全部
UQ 方法与评估流程；换模型不改数据、信号、评估代码。

predict 返回统一字典：
  logits: np.ndarray [n, K]   类别 logits（分类任务）
  probs:  np.ndarray [n, K]   softmax 概率
  pred:   np.ndarray [n]      argmax 类别
get_features 返回 [n, d] 隐藏层表示（证据头 / 信息几何实验用）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ModelAdapter(ABC):
    name: str = "base"
    num_classes: int = 2

    @abstractmethod
    def load(self, model_cfg: dict, dataset_cfg: dict, device: str) -> None:
        ...

    @abstractmethod
    def predict(self, texts: list[str], batch_size: int = 8) -> dict:
        ...

    def get_features(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        raise NotImplementedError(f"{self.name} 不提供隐藏层特征")

    @staticmethod
    def _pack(logits: np.ndarray) -> dict:
        from ..signals.logits import softmax
        probs = softmax(logits)
        return {"logits": logits, "probs": probs,
                "pred": probs.argmax(axis=1)}
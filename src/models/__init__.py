# -*- coding: utf-8 -*-
from .base import ModelAdapter
from .mock import MockClassifier
from .qwen import QwenClassifier

REGISTRY = {"mock": MockClassifier, "qwen": QwenClassifier}


def build_model(cfg: dict, device: str) -> ModelAdapter:
    name = cfg["model_cfg"].get("adapter", cfg["model"])
    if name not in REGISTRY:
        raise KeyError(f"未注册模型适配器：{name}（可选 {list(REGISTRY)}）")
    model = REGISTRY[name]()
    model.load(cfg["model_cfg"], cfg["dataset_cfg"], device)
    return model
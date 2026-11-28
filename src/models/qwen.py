# -*- coding: utf-8 -*-
"""Qwen（及兼容 causal LM）分类适配器：prompt + verbalizer 读取类别 logits。

工程能力迁移自原项目 common/model_loader.py（统一加载 / chat template /
推理模式），但去掉小说 SYSTEM_PROMPT 与生成逻辑，改为分类读出：

  1. 构造分类 prompt（dataset_cfg.prompt 可覆盖）；
  2. 左 padding 批量前向，取最后位置 logits；
  3. 在每个类别的 verbalizer 词（含前导空格变体）上取 max 作为类别 logit；
  4. get_features 返回最后 token 的末层隐藏态（证据头 / 信息几何用）。

局限（写入 README）：verbalizer 多 token 时只用首 token，是近似；
开放式生成任务不能照搬此读出，token 概率 ≠ 答案正确概率（阶段四处理）。
"""
from __future__ import annotations

import logging

import numpy as np

from .base import ModelAdapter

logger = logging.getLogger("uq-lab")

DEFAULT_SYSTEM = ("You are a text classifier. Classify the text into exactly "
                  "one of the labels: {labels}. Answer with one label word only.")
DEFAULT_USER = "Text: {text}\nLabel:"


class QwenClassifier(ModelAdapter):
    name = "qwen"

    def load(self, model_cfg: dict, dataset_cfg: dict, device: str) -> None:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.device = device
        self.torch = torch
        path = model_cfg.get("model_path") or model_cfg["hf_id"]
        self.max_seq = int(model_cfg.get("max_seq_length", 512))

        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        labels = dataset_cfg.get("labels", ["negative", "positive"])
        self.num_classes = len(labels)
        prompt = dataset_cfg.get("prompt", {})
        self.system_prompt = prompt.get("system", DEFAULT_SYSTEM.format(labels=", ".join(labels)))
        self.user_template = prompt.get("user_template", DEFAULT_USER)

        # verbalizer：每类一组候选词，取首 token id（含前导空格变体）
        words = dataset_cfg.get("label_words") or [[w] for w in labels]
        self.candidate_ids: list[list[int]] = []
        for cls_words in words:
            ids = set()
            for w in cls_words:
                for variant in (w, " " + w):
                    enc = self.tokenizer.encode(variant, add_special_tokens=False)
                    if enc:
                        ids.add(enc[0])
                    if len(enc) > 1:
                        logger.warning("verbalizer「%s」为多 token，仅用首 token（近似读出）", w)
            self.candidate_ids.append(sorted(ids))

        dtype = torch.float16 if device == "cuda" else torch.float32
        kwargs = {}
        if model_cfg.get("load_in_4bit"):
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kwargs)
        except TypeError:  # 旧版 transformers 用 torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **kwargs)
        if not model_cfg.get("load_in_4bit"):
            self.model = self.model.to(device)
        self.model.eval()
        logger.info("Qwen 适配器就绪：%s（%s，%d 类）", path, device, self.num_classes)

    def _prompts(self, texts: list[str]) -> list[str]:
        out = []
        for t in texts:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.user_template.format(text=t)},
            ]
            out.append(self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True))
        return out

    def _forward(self, texts: list[str], batch_size: int, want_features: bool):
        torch = self.torch
        all_logits, all_feats = [], []
        for i in range(0, len(texts), batch_size):
            batch = self._prompts(texts[i:i + batch_size])
            enc = self.tokenizer(batch, return_tensors="pt", padding=True,
                                 truncation=True, max_length=self.max_seq)
            enc = {k: v.to(self.model.device) for k, v in enc.items()}
            with torch.no_grad():
                out = self.model(**enc, output_hidden_states=want_features)
            last = out.logits[:, -1, :].float().cpu().numpy()
            logits = np.stack([last[:, ids].max(axis=1) for ids in self.candidate_ids], axis=1)
            all_logits.append(logits)
            if want_features:
                all_feats.append(out.hidden_states[-1][:, -1, :].float().cpu().numpy())
        logits = np.concatenate(all_logits, axis=0)
        feats = np.concatenate(all_feats, axis=0) if want_features else None
        return logits, feats

    def predict(self, texts: list[str], batch_size: int = 8) -> dict:
        logits, _ = self._forward(texts, batch_size, want_features=False)
        return self._pack(logits)

    def predict_with_features(self, texts: list[str], batch_size: int = 8) -> dict:
        logits, feats = self._forward(texts, batch_size, want_features=True)
        packed = self._pack(logits)
        packed["features"] = feats
        return packed

    def get_features(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        _, feats = self._forward(texts, batch_size, want_features=True)
        return feats
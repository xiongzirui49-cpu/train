# -*- coding: utf-8 -*-
"""通用文本清洗（抽象自原项目 common/pollution.py 的行级清洗框架）。

小说专用词表（广告/水印/站点名）已移出核心；这里只保留任务无关的
规范化操作，领域规则通过 drop_patterns 参数注入，避免污染通用框架。
"""
from __future__ import annotations

import re
import unicodedata


def normalize_text(text: str, nfkc: bool = False) -> str:
    text = text.replace("\u00a0", " ").strip()
    if nfkc:
        text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_batch(texts: list[str], min_chars: int = 1,
                drop_patterns: list[str] | None = None,
                nfkc: bool = False) -> tuple[list[str], list[int]]:
    """返回 (清洗后文本, 被丢弃样本的下标)。"""
    regs = [re.compile(p, re.I) for p in (drop_patterns or [])]
    out, dropped = [], []
    for i, t in enumerate(texts):
        t = normalize_text(t, nfkc=nfkc)
        if len(t) < min_chars or any(r.search(t) for r in regs):
            dropped.append(i)
            continue
        out.append(t)
    return out, dropped


def dedup_samples(samples: list) -> list:
    """按 input 文本哈希去重，保持顺序。"""
    seen, out = set(), []
    for s in samples:
        key = hash(s.input)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out
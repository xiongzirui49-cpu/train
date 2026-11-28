# -*- coding: utf-8 -*-
"""数据集注册表：名字 → 加载函数。新增数据集 = 加一个配置 + （可选）一个加载器。

builtin 的 demo 数据用于无 GPU / 无网络冒烟：
  demo_sentiment —— 36 条英文情感句（二分类，标签明确可验证）
  demo_news      —— 12 条新闻体句子，作为 demo_sentiment 的 OOD 对照
注意：demo 只验证流程正确性，不代表任何真实基准结论。
"""
from __future__ import annotations

from .schema import Sample
from .loader import load_local, load_hf

_DEMO_POS = [
    "This movie is excellent and I loved every minute of it.",
    "A wonderful story with brilliant acting and a great soundtrack.",
    "The food was amazing and the service was fantastic.",
    "I really enjoyed this book; the characters are superb.",
    "What a great experience, everything was perfect and happy.",
    "An excellent album, the best songs I have heard this year.",
    "The hotel was wonderful, clean rooms and friendly staff.",
    "A fantastic game with amazing graphics and great gameplay.",
    "I love this product, it works perfectly and feels brilliant.",
    "The concert was superb, the band played wonderful music.",
    "A truly enjoyable film, funny, warm and full of heart.",
    "Great value and excellent quality, I am very happy.",
    "The show was brilliant and the actors were amazing.",
    "This app is fantastic, simple, fast and really useful.",
    "A beautiful and moving story, one of the best this year.",
    "Wonderful service, quick delivery and excellent packaging.",
    "The trip was amazing, great views and lovely people.",
    "An outstanding performance, powerful and deeply moving.",
]
_DEMO_NEG = [
    "This movie is terrible and I hated every minute of it.",
    "A boring story with awful acting and a bad soundtrack.",
    "The food was horrible and the service was terrible.",
    "I really disliked this book; the characters are dull.",
    "What a bad experience, everything was broken and annoying.",
    "An awful album, the worst songs I have heard this year.",
    "The hotel was dirty, noisy rooms and rude staff.",
    "A disappointing game with poor graphics and boring gameplay.",
    "I hate this product, it fails constantly and feels cheap.",
    "The concert was horrible, the band played terrible music.",
    "A truly dull film, slow, cold and full of problems.",
    "Poor value and bad quality, I am very unhappy.",
    "The show was awful and the actors were disappointing.",
    "This app is terrible, slow, buggy and really useless.",
    "A ugly and boring story, one of the worst this year.",
    "Horrible service, late delivery and broken packaging.",
    "The trip was awful, bad weather and unfriendly people.",
    "An outstanding failure, weak and deeply disappointing.",
]
_DEMO_NEWS = [
    "The central bank raised interest rates by twenty five basis points.",
    "Parliament approved the new infrastructure budget on Tuesday.",
    "The committee published its quarterly report on employment.",
    "Scientists reported a new measurement of the particle mass.",
    "The ministry announced changes to the export regulations.",
    "Shares of the manufacturer fell after the earnings call.",
    "The court issued a ruling on the patent dispute yesterday.",
    "A new bridge across the river will open next month.",
    "The agency updated its guidelines for clinical trials.",
    "Election officials certified the results of the local vote.",
    "The observatory recorded an unusual solar flare this week.",
    "Negotiators reached a preliminary agreement on trade tariffs.",
]


def _builtin_demo_sentiment(limit=None) -> dict[str, list[Sample]]:
    rows = []
    for i, t in enumerate(_DEMO_POS):
        rows.append(Sample(f"demo-pos-{i}", "classification", t, 1, "train"))
    for i, t in enumerate(_DEMO_NEG):
        rows.append(Sample(f"demo-neg-{i}", "classification", t, 0, "train"))
    # 固定划分：每类前 8 条 train、第 9-12 条 cal、第 13-18 条 test
    splits: dict[str, list[Sample]] = {"train": [], "cal": [], "test": []}
    for r in rows:
        idx = int(r.sample_id.rsplit("-", 1)[1])
        r.split = "train" if idx < 8 else ("cal" if idx < 12 else "test")
        splits[r.split].append(r)
    if limit:
        splits = {k: v[:limit] for k, v in splits.items()}
    return splits


def _builtin_demo_news(limit=None) -> dict[str, list[Sample]]:
    rows = [Sample(f"news-{i}", "classification", t, 0, "test", "OOD")
            for i, t in enumerate(_DEMO_NEWS)]
    if limit:
        rows = rows[:limit]
    return {"test": rows}


BUILTIN = {
    "demo_sentiment": _builtin_demo_sentiment,
    "demo_news": _builtin_demo_news,
}


def load_dataset(cfg: dict, splits: list[str] | None = None,
                 limit: int | None = None) -> dict[str, list[Sample]]:
    name, source = cfg["name"], cfg.get("source", "builtin")
    if source == "builtin":
        if name not in BUILTIN:
            raise KeyError(f"未注册的 builtin 数据集：{name}")
        data = BUILTIN[name](limit)
        return {k: v for k, v in data.items() if splits is None or k in splits}
    if source == "local":
        return load_local(name, splits or ["train", "cal", "test"], limit)
    if source == "hf":
        return load_hf(cfg, limit)
    raise ValueError(f"未知数据来源：{source}")
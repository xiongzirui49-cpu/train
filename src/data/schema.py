# -*- coding: utf-8 -*-
"""统一数据结构与 jsonl 读写。

Sample 是全平台唯一的数据交换格式：数据层产出它，模型层消费它，
评估层把它和预测结果一起落盘。更换数据集不需要改任何下游代码。

jsonl 流式读写 / 蓄水池抽样迁移自原项目 scripts/common/data_io.py，
去掉了小说专用的 instruction/messages 双格式兼容（UQ 任务不需要）。
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator, Callable


@dataclass
class Sample:
    sample_id: str
    task: str                 # classification | qa（阶段四）
    input: str
    label: int | str | None   # 分类为类别 id；QA 阶段为参考答案
    split: str                # train | cal | test
    distribution: str = "ID"  # 仅是数据集划分标记；真正的 ID/OOD 由实验设计决定

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Sample":
        return Sample(
            sample_id=str(d["sample_id"]),
            task=d.get("task", "classification"),
            input=d["input"],
            label=d.get("label"),
            split=d.get("split", "test"),
            distribution=d.get("distribution", "ID"),
        )


def iter_jsonl(path: str | Path, skip_bad: bool = True) -> Iterator[dict]:
    """逐行 json.loads 生成器（流式，坏行跳过）。"""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                if skip_bad:
                    continue
                raise


def write_jsonl(path: str | Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_samples(path: str | Path) -> list[Sample]:
    return [Sample.from_dict(d) for d in iter_jsonl(path)]


def reservoir_sample(items: list, k: int, seed: int = 42,
                     filter_fn: Callable | None = None) -> list:
    """均匀抽 k 条（内存 O(k) 的蓄水池抽样，口径同原项目）。"""
    rng = random.Random(seed)
    kept, n_seen = [], 0
    for it in items:
        if filter_fn is not None and not filter_fn(it):
            continue
        n_seen += 1
        if len(kept) < k:
            kept.append(it)
        else:
            j = rng.randrange(n_seen)
            if j < k:
                kept[j] = it
    return kept
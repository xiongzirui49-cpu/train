# -*- coding: utf-8 -*-
"""数据集加载器：本地 jsonl（统一 Sample 格式）与 HuggingFace 两种来源。

本地优先：小组内网/离线环境把数据放 data/processed/<name>/<split>.jsonl 即可；
HF 来源按需 pip install datasets，字段映射与切分全部由配置驱动。
"""
from __future__ import annotations

from pathlib import Path

from ..config import DATA_DIR
from .schema import Sample, load_samples
from .processor import normalize_text, dedup_samples


def load_local(name: str, splits: list[str], limit: int | None = None) -> dict[str, list[Sample]]:
    out = {}
    for sp in splits:
        path = DATA_DIR / "processed" / name / f"{sp}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"缺少本地数据 {path}。请按 data/README.md 准备，或改用 builtin/HF 来源。")
        rows = load_samples(path)
        if limit:
            rows = rows[:limit]
        out[sp] = rows
    return out


def load_hf(cfg: dict, limit: int | None = None) -> dict[str, list[Sample]]:
    """cfg 示例见 configs/datasets/sst2.json。

    split_spec: {"train": {"hf_split": "train", "start": 0, "end": 60000}, ...}
    """
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError(
            "HF 来源需要 `pip install datasets`；离线环境请改用本地 jsonl（data/README.md）。") from e

    ds = load_dataset(cfg["hf_path"], cfg.get("hf_name"))
    text_f, label_f = cfg["text_field"], cfg["label_field"]
    out: dict[str, list[Sample]] = {}
    for sp, spec in cfg["split_spec"].items():
        raw = ds[spec["hf_split"]]
        start, end = spec.get("start", 0), spec.get("end")
        raw = raw.select(range(start, min(end, len(raw)) if end else len(raw)))
        rows = []
        for i, r in enumerate(raw):
            rows.append(Sample(
                sample_id=f"{cfg['name']}-{sp}-{start + i}",
                task=cfg.get("task", "classification"),
                input=normalize_text(str(r[text_f])),
                label=int(r[label_f]),
                split=sp,
                distribution=cfg.get("distribution", "ID"),
            ))
        if limit:
            rows = rows[:limit]
        out[sp] = dedup_samples(rows)
    return out
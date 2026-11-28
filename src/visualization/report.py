# -*- coding: utf-8 -*-
"""实验落盘：predictions.jsonl / metrics.json / report.md。

每次实验保存完整配置、随机种子、环境版本与逐样本预测，保证可复现。
迁移自原项目「全程落日志 + CSV 明细」的评估习惯，升级为结构化产物。
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from ..data.schema import write_jsonl


def save_predictions(out_dir: Path, samples, probs, confidence, uncertainty,
                     extra: dict | None = None) -> Path:
    probs = np.asarray(probs)
    pred = probs.argmax(axis=-1)
    rows = []
    for i, s in enumerate(samples):
        row = s.to_dict()
        row.update({
            "pred": int(pred[i]),
            "probs": [round(float(x), 6) for x in probs[i]],
            "confidence": float(confidence[i]),
            "uncertainty": float(uncertainty[i]),
            "correct": bool(pred[i] == s.label),
        })
        if extra:
            for k, v in extra.items():
                row[k] = float(v[i]) if np.ndim(v) else v
        rows.append(row)
    path = out_dir / "predictions.jsonl"
    write_jsonl(path, rows)
    return path


def save_metrics(out_dir: Path, metrics: dict) -> Path:
    path = out_dir / "metrics.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


def _env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "scipy", "torch", "transformers"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "?")
        except ImportError:
            pass
    return info


def write_report(out_dir: Path, cfg: dict, metrics: dict,
                 plots: list[str], notes: list[str] | None = None) -> Path:
    lines = [
        f"# UQ-Lab 实验报告：{cfg['experiment']}",
        "",
        f"- 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 任务/数据集：{cfg['task']} / {cfg['dataset']}"
        + (f"（OOD 对照：{cfg['ood_dataset']}）" if cfg.get("ood_dataset") else ""),
        f"- 模型：{cfg['model']}"
        + (f"（{cfg['model_cfg'].get('model_path') or cfg['model_cfg'].get('hf_id')}）"),
        f"- 方法：{cfg['method']}　种子：{cfg['seed']}　设备：{cfg.get('device_resolved', '?')}",
        "",
        "## 指标",
        "",
        "| 指标 | 值 |",
        "|---|---|",
    ]

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    def walk(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, prefix + k + ".")
            elif isinstance(v, (int, float, str)) or v is None:
                lines.append(f"| {prefix}{k} | {fmt(v)} |")
    walk(metrics)
    if plots:
        lines += ["", "## 图表", ""]
        lines += [f"![{Path(p).stem}]({Path(p).name})" for p in plots]
    if notes:
        lines += ["", "## 备注", ""] + [f"- {n}" for n in notes]
    lines += ["", "## 环境", "", "```json",
              json.dumps(_env_info(), ensure_ascii=False, indent=2), "```", ""]
    path = out_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
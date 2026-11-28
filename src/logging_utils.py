# -*- coding: utf-8 -*-
"""日志：控制台 + 实验目录 run.log 双写（改造自原项目 run_all.py 的全程落日志）。"""
from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logger(log_dir: Path, name: str = "uq-lab") -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_dir / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger
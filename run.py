# -*- coding: utf-8 -*-
"""UQ-Lab 命令行入口。

示例：
  python run.py --dataset demo_sentiment --model mock --method softmax --experiment smoke
  python run.py --dataset demo_sentiment --model mock --method dirichlet --ood-dataset demo_news --experiment dir_demo
  python run.py --dataset sst2 --model qwen --method temperature --model-path D:\models\Qwen2.5-1.5B-Instruct --experiment sst2_ts
  python run.py --method ensemble --reuse-dir outputs/dir_demo_20261128_120000 --experiment ens_reuse
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import build_config
from experiments.run_experiment import run_experiment


def main():
    ap = argparse.ArgumentParser(description="UQ-Lab：轻量 LLM 不确定性量化实验平台")
    ap.add_argument("--task", default=None, choices=["classification"])
    ap.add_argument("--dataset", default=None, help="configs/datasets/<name>.json")
    ap.add_argument("--model", default=None, help="configs/models/<name>.json")
    ap.add_argument("--method", default=None,
                    choices=["softmax", "maxprob", "entropy", "energy",
                             "temperature", "dirichlet", "ensemble"])
    ap.add_argument("--experiment", default=None, help="实验名（输出目录前缀）")
    ap.add_argument("--config", default=None, help="实验配置 JSON（CLI 参数优先）")
    ap.add_argument("--ood-dataset", default=None)
    ap.add_argument("--model-path", default=None, help="本地模型目录（覆盖 hf_id）")
    ap.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="每 split 最多 N 条（调试）")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="证据头训练轮数")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-calibration", action="store_true")
    ap.add_argument("--reuse-dir", default=None, help="复用历史实验的 logits/features")
    args = ap.parse_args()

    cli = {
        "task": args.task, "dataset": args.dataset, "model": args.model,
        "method": args.method, "experiment": args.experiment,
        "ood_dataset": args.ood_dataset, "model_path": args.model_path,
        "device": args.device, "seed": args.seed, "limit": args.limit,
        "batch_size": args.batch_size, "reuse_dir": args.reuse_dir,
        "plots": False if args.no_plots else None,
        "calibration": False if args.no_calibration else None,
    }
    if args.epochs is not None:
        cli["evidence"] = {"epochs": args.epochs}
    cfg = build_config(cli, args.config)
    result = run_experiment(cfg)
    print(f"\n结果目录：{result['out_dir']}")


if __name__ == "__main__":
    main()
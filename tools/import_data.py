# -*- coding: utf-8 -*-
"""把自有数据（CSV / JSONL）转成 UQ-Lab 统一 Sample 格式并切分。

用法：
  python tools/import_data.py --input mydata.csv --name mytask \
      --text-col text --label-col label --ratios 0.8 0.1 0.1 --seed 42

输入支持：
  CSV：含表头，文本列/标签列由 --text-col/--label-col 指定（默认 text/label）
  JSONL：每行 {"text":..., "label":...}（键名同样可配）
标签：整数类别 id；若为字符串，按首次出现顺序映射为 0..K-1（映射表打印）。

输出：data/processed/<name>/{train,cal,test}.jsonl（统一 Sample 格式）
之后把 configs/datasets/<name>.json 的 source 设为 local 即可被 run.py 加载。
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.schema import Sample, write_jsonl


def read_rows(path: Path, text_col: str, label_col: str):
    rows = []
    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rows.append((r[text_col], r[label_col]))
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    rows.append((r[text_col], r[label_col]))
    return rows


def main():
    ap = argparse.ArgumentParser(description="导入自有数据到 UQ-Lab")
    ap.add_argument("--input", required=True)
    ap.add_argument("--name", required=True, help="数据集名（=configs/datasets/<name>.json）")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1],
                    metavar=("TRAIN", "CAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--task", default="classification")
    args = ap.parse_args()

    rows = read_rows(Path(args.input), args.text_col, args.label_col)
    if not rows:
        raise SystemExit("输入为空")

    # 标签映射
    label_map: dict = {}
    def to_id(v):
        try:
            return int(v)
        except (ValueError, TypeError):
            if v not in label_map:
                label_map[v] = len(label_map)
            return label_map[v]
    pairs = [(str(t), to_id(l)) for t, l in rows if str(t).strip()]
    if label_map:
        print("标签映射：", label_map)

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n = len(pairs)
    r_tr, r_ca, _ = args.ratios
    n_tr, n_ca = int(n * r_tr), int(n * r_ca)
    parts = {"train": pairs[:n_tr], "cal": pairs[n_tr:n_tr + n_ca],
             "test": pairs[n_tr + n_ca:]}

    out_root = Path(__file__).resolve().parents[1] / "data" / "processed" / args.name
    for sp, items in parts.items():
        samples = [Sample(f"{args.name}-{sp}-{i}", args.task, t, l, sp, "ID")
                   for i, (t, l) in enumerate(items)]
        write_jsonl(out_root / f"{sp}.jsonl", [s.to_dict() for s in samples])
        print(f"{sp}: {len(samples)} 条 → {out_root / (sp + '.jsonl')}")
    print(f"\n完成。新建 configs/datasets/{args.name}.json（source=local）后即可：")
    print(f"  python run.py --dataset {args.name} --model mock --method softmax --experiment {args.name}_smoke")


if __name__ == "__main__":
    main()
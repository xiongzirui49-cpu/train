# -*- coding: utf-8 -*-
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.schema import Sample, write_jsonl, load_samples, reservoir_sample
from src.data.processor import clean_batch, dedup_samples
from src.data.registry import load_dataset


class TestDataLayer(unittest.TestCase):
    def test_sample_jsonl_roundtrip(self):
        rows = [Sample("a", "classification", "hello", 1, "test"),
                Sample("b", "classification", "world", 0, "cal", "OOD")]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            write_jsonl(p, [r.to_dict() for r in rows])
            back = load_samples(p)
        self.assertEqual(back[0].input, "hello")
        self.assertEqual(back[1].distribution, "OOD")
        self.assertEqual(back[1].label, 0)

    def test_reservoir_deterministic(self):
        items = list(range(100))
        a = reservoir_sample(items, 10, seed=42)
        b = reservoir_sample(items, 10, seed=42)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 10)

    def test_clean_batch(self):
        texts = ["  good   movie  ", "spam http://x.com", "ok"]
        out, dropped = clean_batch(texts, drop_patterns=[r"https?://"])
        self.assertEqual(dropped, [1])
        self.assertEqual(out[0], "good movie")

    def test_dedup(self):
        rows = [Sample("a", "classification", "same", 1, "test"),
                Sample("b", "classification", "same", 0, "test")]
        self.assertEqual(len(dedup_samples(rows)), 1)

    def test_demo_registry(self):
        cfg = {"name": "demo_sentiment", "source": "builtin"}
        data = load_dataset(cfg)
        self.assertEqual(len(data["train"]), 16)
        self.assertEqual(len(data["cal"]), 8)
        self.assertEqual(len(data["test"]), 12)
        self.assertTrue(all(s.label in (0, 1) for s in data["test"]))


if __name__ == "__main__":
    unittest.main()
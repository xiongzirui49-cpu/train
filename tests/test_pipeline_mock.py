# -*- coding: utf-8 -*-
"""端到端冒烟：mock 模型 + demo 数据，全方法跑通并检查产物。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import build_config
import experiments.run_experiment as rx


def _cfg(method, **over):
    cli = {"dataset": "demo_sentiment", "model": "mock", "method": method,
           "experiment": f"test_{method}", "ood_dataset": "demo_news",
           "device": "cpu", "evidence": {"epochs": 12, "n_heads": 2}}
    cli.update(over)
    return build_config(cli)


class TestPipelineMock(unittest.TestCase):
    def _run(self, cfg, tmp):
        with patch.object(rx, "OUTPUT_DIR", Path(tmp)):
            return rx.run_experiment(cfg)

    def test_softmax_baseline_with_ood_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(_cfg("softmax"), tmp)
            out = Path(res["out_dir"])
            for f in ("metrics.json", "report.md", "predictions.jsonl",
                      "reliability.png", "uncertainty_hist.png",
                      "risk_coverage.png", "ood_scores.png", "config.json"):
                self.assertTrue((out / f).exists(), f"缺少 {f}")
            m = res["metrics"]
            self.assertIn("accuracy", m["test"])
            self.assertIn("auroc", m["ood"])
            self.assertIn("temperature_scaled", m)  # 基线附带温度缩放对比
            self.assertGreater(m["test"]["accuracy"], 0.5)

    def test_dirichlet(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(_cfg("dirichlet"), tmp)
            m = res["metrics"]
            self.assertIn("auroc", m["ood"])
            self.assertTrue((Path(res["out_dir"]) / "evidence_head_0.pt").exists())

    def test_ensemble_decomposition(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(_cfg("ensemble"), tmp)
            out = Path(res["out_dir"])
            self.assertTrue((out / "evidence_head_1.pt").exists())
            import json
            rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertIn("epistemic", rows[0])
            self.assertIn("aleatoric", rows[0])

    def test_reuse_logits_switch_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            res1 = self._run(_cfg("softmax"), tmp)
            cfg2 = _cfg("entropy", reuse_dir=res1["out_dir"], experiment="test_reuse")
            res2 = self._run(cfg2, tmp)
            self.assertIn("accuracy", res2["metrics"]["test"])


if __name__ == "__main__":
    unittest.main()
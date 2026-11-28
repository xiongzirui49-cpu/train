# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.evaluation.classification import accuracy, nll, brier
from src.evaluation.ood import auroc, aupr, fpr_at_tpr
from src.evaluation.reliability import risk_coverage, uncertainty_by_correctness
from src.calibration.metrics import ece, mce


class TestClassificationMetrics(unittest.TestCase):
    def test_accuracy(self):
        p = np.array([[0.9, 0.1], [0.2, 0.8]])
        self.assertEqual(accuracy(p, np.array([0, 1])), 1.0)
        self.assertEqual(accuracy(p, np.array([1, 0])), 0.0)

    def test_nll(self):
        p = np.array([[0.5, 0.5]])
        self.assertAlmostEqual(nll(p, np.array([0])), np.log(2), places=6)

    def test_brier(self):
        p = np.array([[0.8, 0.2]])
        self.assertAlmostEqual(brier(p, np.array([0])), 0.08, places=6)

    def test_ece_perfect_calibration(self):
        # 10 个样本置信度都是 0.7，恰好 7 个正确 → ECE=0
        p = np.tile([0.7, 0.3], (10, 1))
        y = np.array([0] * 7 + [1] * 3)
        self.assertAlmostEqual(ece(p, y, n_bins=10), 0.0, places=6)
        self.assertAlmostEqual(mce(p, y, n_bins=10), 0.0, places=6)

    def test_ece_overconfident(self):
        p = np.tile([0.99, 0.01], (10, 1))
        y = np.array([0] * 5 + [1] * 5)  # 实际正确率 0.5
        self.assertGreater(ece(p, y, n_bins=10), 0.4)


class TestOODMetrics(unittest.TestCase):
    def test_auroc_perfect(self):
        self.assertEqual(auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])), 1.0)
        self.assertEqual(auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])), 0.0)

    def test_auroc_ties(self):
        self.assertAlmostEqual(auroc(np.array([0.0, 1.0]), np.array([0.0, 1.0])), 0.5)

    def test_aupr_and_fpr(self):
        pos, neg = np.array([3.0, 4.0]), np.array([0.0, 1.0])
        self.assertAlmostEqual(aupr(pos, neg), 1.0)
        self.assertAlmostEqual(fpr_at_tpr(pos, neg), 0.0)


class TestReliability(unittest.TestCase):
    def test_risk_coverage(self):
        rc = risk_coverage(np.array([0.9, 0.8, 0.7]),
                           np.array([True, True, False]))
        self.assertAlmostEqual(rc["risk"][-1], 1 / 3)
        self.assertAlmostEqual(rc["aurc"], 1 / 9)

    def test_error_detection(self):
        u = np.array([0.1, 0.2, 0.8, 0.9])
        corr = np.array([True, True, False, False])
        out = uncertainty_by_correctness(u, corr)
        self.assertEqual(out["error_detection_auroc"], 1.0)


if __name__ == "__main__":
    unittest.main()
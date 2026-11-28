# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.uncertainty.dirichlet import (evidence_to_alpha, dirichlet_mean,
                                       uncertainty_mass, kl_to_uniform, edl_loss)


class TestDirichlet(unittest.TestCase):
    def test_alpha(self):
        np.testing.assert_allclose(evidence_to_alpha(np.array([0.0, 2.0])), [1.0, 3.0])
        with self.assertRaises(ValueError):
            evidence_to_alpha(np.array([-0.1, 1.0]))

    def test_mean_sums_to_one(self):
        a = np.array([[1.0, 2.0, 3.0], [5.0, 1.0, 1.0]])
        np.testing.assert_allclose(dirichlet_mean(a).sum(axis=1), 1.0)

    def test_uncertainty_mass(self):
        self.assertAlmostEqual(uncertainty_mass(np.array([1.0, 1.0])), 1.0)
        self.assertAlmostEqual(uncertainty_mass(np.array([10.0, 1.0])), 2 / 11)

    def test_kl_uniform_zero(self):
        self.assertAlmostEqual(kl_to_uniform(np.array([1.0, 1.0, 1.0])), 0.0, places=8)
        self.assertGreater(kl_to_uniform(np.array([10.0, 1.0])), 0.0)

    def test_edl_loss_prefers_correct_evidence(self):
        y = np.array([1.0, 0.0])
        loss_correct = edl_loss(np.array([10.0, 1.0]), y)
        loss_wrong = edl_loss(np.array([1.0, 10.0]), y)
        self.assertLess(loss_correct, loss_wrong)
        self.assertGreaterEqual(loss_correct, 0.0)

    def test_torch_numpy_consistency(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch 未安装")
        from src.uncertainty.evidence import edl_loss_torch
        rng = np.random.default_rng(0)
        e = rng.uniform(0, 5, size=(4, 3))
        y = np.eye(3)[rng.integers(0, 3, size=4)]
        alpha = e + 1.0
        np_loss = edl_loss(alpha, y, kl_weight=0.7).mean()
        th_loss = edl_loss_torch(
            torch.tensor(e, dtype=torch.float64),
            torch.tensor(y, dtype=torch.float64), 0.7).item()
        self.assertAlmostEqual(float(np_loss), th_loss, places=6)


if __name__ == "__main__":
    unittest.main()
# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.calibration.temperature import fit_temperature, apply_temperature
from src.evaluation.classification import nll, accuracy


class TestTemperature(unittest.TestCase):
    def test_overconfident_gets_T_gt_1(self):
        z = np.array([[6.0, -6.0], [-6.0, 6.0], [6.0, -6.0]])
        y = np.array([0, 1, 1])  # 2/3 正确但置信度≈1 → 过自信
        T = fit_temperature(z, y)
        self.assertGreater(T, 1.0)
        self.assertLess(nll(apply_temperature(z, T), y), nll(apply_temperature(z, 1.0), y))
        # argmax 不变
        self.assertEqual(accuracy(apply_temperature(z, T), y), accuracy(apply_temperature(z, 1.0), y))

    def test_bounds(self):
        z = np.array([[2.0, -2.0], [-2.0, 2.0]])
        y = np.array([0, 1])
        T = fit_temperature(z, y)
        self.assertTrue(0.05 <= T <= 10.0)


if __name__ == "__main__":
    unittest.main()
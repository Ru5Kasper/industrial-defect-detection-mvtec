import unittest
import numpy as np
from src.metrics import aupro
from src.patchcore_metrics import compute_aupro


class AuproTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((2, 8, 8), dtype=np.uint8)
        self.mask[1, 2:6, 2:6] = 1

    def test_perfect_and_inverted(self):
        self.assertAlmostEqual(aupro(self.mask, self.mask.astype(float)), 1.0)
        self.assertAlmostEqual(aupro(self.mask, 1.0-self.mask), 0.0)

    def test_constant_scores_have_diagonal_area(self):
        self.assertAlmostEqual(aupro(self.mask, np.ones_like(self.mask), max_fpr=0.3), 0.15)

    def test_both_models_use_same_evaluator(self):
        scores = np.random.default_rng(42).random(self.mask.shape)
        self.assertAlmostEqual(aupro(self.mask, scores, steps=31), compute_aupro(self.mask, scores, thresholds=31))

    def test_no_defect_or_no_background_is_undefined(self):
        self.assertTrue(np.isnan(aupro(np.zeros_like(self.mask), np.ones_like(self.mask))))
        self.assertTrue(np.isnan(aupro(np.ones_like(self.mask), np.ones_like(self.mask))))

    def test_invalid_fpr_rejected(self):
        with self.assertRaises(ValueError):
            aupro(self.mask, self.mask, max_fpr=0)


if __name__ == '__main__':
    unittest.main()

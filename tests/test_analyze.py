"""Statistics sanity checks on tiny synthetic data (no corpus needed): python -m unittest discover -s tests"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import analyze as A  # noqa: E402


class Stats(unittest.TestCase):
    def test_halo_perfect_and_independent(self):
        rng = np.random.RandomState(0)
        g = rng.normal(size=(400, 1))
        self.assertAlmostEqual(A.halo_stat(np.tile(g, (1, 6))), 1.0, places=6)
        self.assertLess(abs(A.halo_stat(rng.normal(size=(400, 6)))), 0.05)

    def test_bootstrap_matches_point_estimate(self):
        X = np.random.RandomState(1).normal(size=(200, 6)) + np.random.RandomState(2).normal(size=(200, 1))
        b = A.halo_stat(X, A.get_idx(200, 400))
        lo, hi = A.ci(b)
        self.assertTrue(lo < A.halo_stat(X) < hi)

    def test_qwk_matches_sklearn(self):
        from sklearn.metrics import cohen_kappa_score
        rng = np.random.RandomState(3)
        a = rng.randint(2, 11, 300) / 2
        b = np.clip(a + rng.randint(-1, 2, 300) / 2, 1, 5)
        ours = A.qwk_stat(a, b, np.arange(300)[None])[0]
        ref = cohen_kappa_score(np.rint(a * 2).astype(int), np.rint(b * 2).astype(int), weights="quadratic", labels=list(range(2, 11)))
        self.assertAlmostEqual(ours, ref, places=9)

    def test_spearman_and_mae(self):
        a = np.arange(50, dtype=float)
        self.assertAlmostEqual(A.spearman_stat(a, a ** 3, np.arange(50)[None])[0], 1.0)
        self.assertAlmostEqual(A.mae_stat(a, a + 0.5, np.arange(50)[None])[0], 0.5)

    def test_residual_corr_is_near_zero_for_pure_halo(self):
        g = np.random.RandomState(4).normal(size=(500, 1))
        e1, e2 = np.random.RandomState(5).normal(size=(500, 6)), np.random.RandomState(6).normal(size=(500, 6))
        self.assertLess(abs(A.resid_corr_stat(g + 0.5 * e1, g + 0.5 * e2)), 0.1)     # only halo shared -> no residual signal

    def test_holm(self):
        self.assertTrue(np.allclose(A.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06]))


if __name__ == "__main__":
    unittest.main()

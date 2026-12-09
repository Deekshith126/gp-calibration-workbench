import unittest

import numpy as np
from numpy.testing import assert_allclose
from threadpoolctl import threadpool_limits

from benchcal.design import latin_hypercube, next_simulations
from benchcal.domain import Box
from benchcal.surrogate import ResidualGP
from benchcal.thermal_joint import CONTROLS, INPUTS, engineering_trend, reference_solver


class SmoothCovariance:
    domain = Box(("x",), [0], [1])
    training_inputs = np.array([[0.0]])

    def joint(self, x):
        # Unit prior variance and one noiseless observation at zero.
        raw = np.exp(-((x - x.T) / 0.18)**2)
        cross = np.exp(-(x / 0.18)**2)
        return np.zeros(len(x)), raw - cross @ cross.T


class TestDesignAndGP(unittest.TestCase):
    def test_latin_hypercube_has_one_point_per_stratum_in_each_dimension(self):
        x = latin_hypercube(INPUTS, 23, 10)
        unit = INPUTS.unit(x)
        bins = np.sort((23 * unit).astype(int), axis=0)
        assert_allclose(bins, np.tile(np.arange(23)[:, None], (1, len(INPUTS))))
        assert_allclose(latin_hypercube(INPUTS, 23, 10), x)
        assert_allclose(INPUTS.physical(unit), x)

    def test_batch_design_conditions_on_pending_runs_and_skips_duplicates(self):
        gp = SmoothCovariance()
        candidates = np.array([[0], [0.31], [0.32], [0.75], [0.75], [0.95]])
        points, sd = next_simulations(gp, candidates, 3)
        self.assertEqual(len(np.unique(points)), 3)
        self.assertNotIn(0, points)
        self.assertTrue(np.all(np.diff(sd) <= 1e-12))
        for j, point in enumerate(points):
            x = np.vstack([points[:j], point])
            _, cov = gp.joint(x)
            expected = cov[-1, -1]
            if j:
                expected -= cov[-1, :-1] @ np.linalg.solve(cov[:-1, :-1], cov[:-1, -1])
            self.assertAlmostEqual(sd[j]**2, expected, places=10)
        with self.assertRaisesRegex(ValueError, "too few"):
            next_simulations(gp, np.array([[0.0], [0.55], [0.55]]), 2)

    def test_residual_gp_marginals_agree_with_joint_and_training_response(self):
        x = latin_hypercube(INPUTS, 55, 501)
        y = reference_solver(x)
        with threadpool_limits(limits=1, user_api="blas"):
            gp = ResidualGP.fit(INPUTS, x, y, trend=engineering_trend, restarts=0)
            new = latin_hypercube(INPUTS, 8, 304)
            mean, cov = gp.joint(new)
            marginal_mean, sd = gp.marginals(new)
            train_mean, _ = gp.marginals(x)
        assert_allclose(mean, marginal_mean)
        assert_allclose(np.diag(cov), sd**2, atol=1e-12)
        assert_allclose(cov, cov.T, atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(), -1e-12)
        assert_allclose(train_mean, y, atol=3e-6)

    def test_reference_life_decreases_with_loading(self):
        baseline = np.array([[120, 4, 7, 0.7, 1.8]])
        for j, increase in enumerate([10, 1, 1, 0.04, 0.1]):
            stronger = baseline.copy()
            stronger[0, j] += increase
            self.assertLess(reference_solver(stronger)[0], reference_solver(baseline)[0])

    def test_domain_and_gp_reject_malformed_inputs(self):
        with self.assertRaises(ValueError):
            Box(("x", "x"), [0, 0], [1, 2])
        with self.assertRaises(ValueError):
            CONTROLS.check([[100, np.nan, 5]])
        x = latin_hypercube(INPUTS, 4, 88)
        with self.assertRaisesRegex(ValueError, "nonduplicated"):
            ResidualGP.fit(INPUTS, np.vstack([x, x[0]]), np.arange(5.0))

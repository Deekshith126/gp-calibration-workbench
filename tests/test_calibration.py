import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import multivariate_normal, norm, truncnorm

from benchcal.calibration import Calibrator, Discrepancy, Observations
from benchcal.domain import Box
from benchcal.inference import BetaPrior, grid_posterior
from benchcal.prediction import PredictiveMixture


class LinearModel:
    def __init__(self, sd=0.0):
        self.sd = sd

    def joint(self, inputs):
        x, theta = inputs.T
        cov = self.sd**2 * np.exp(-np.abs(x[:, None] - x))
        return x + theta, cov


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.controls = Box(("load",), [0], [1])
        self.parameters = Box(("offset",), [-3], [3])
        self.x = np.array([[0.1], [0.4], [0.4], [0.8]])
        self.data = Observations(self.x, [0.4, 0.6, 0.8, 1.0], [0.10, 0.12, 0.08, 0.16])
        self.discrepancy = Discrepancy(0.2, (0.35,))
        self.cal = Calibrator(LinearModel(0.15), self.controls, self.parameters,
                              self.data, self.discrepancy)

    @staticmethod
    def expected_latent(left, right):
        distance = np.abs(left - right.T)
        return 0.15**2 * np.exp(-distance) + 0.2**2 * np.exp(-0.5 * (distance / 0.35)**2)

    def test_correlated_likelihood_matches_multivariate_normal(self):
        cov = self.expected_latent(self.x, self.x) + np.diag(self.data.sd**2)
        expected = multivariate_normal.logpdf(self.data.y, self.x[:, 0] + 0.21, cov)
        self.assertAlmostEqual(self.cal.log_likelihood([0.21]), expected, places=11)
        independent = norm.logpdf(self.data.y, self.x[:, 0] + 0.21, np.sqrt(np.diag(cov))).sum()
        self.assertGreater(abs(expected - independent), 0.1)

    def test_joint_conditioning_matches_block_formula(self):
        x_new = np.array([[0.4], [0.7]])
        old = self.expected_latent(self.x, self.x) + np.diag(self.data.sd**2)
        cross = self.expected_latent(x_new, self.x)
        prior_new = self.expected_latent(x_new, x_new)
        expected_mean = x_new[:, 0] + 0.1 + cross @ np.linalg.solve(old, self.data.y - self.x[:, 0] - 0.1)
        expected_cov = prior_new - cross @ np.linalg.solve(old, cross.T)
        mean, cov = self.cal.conditional([0.1], x_new)
        assert_allclose(mean, expected_mean)
        assert_allclose(cov, expected_cov)
        future_mean, future_cov = self.cal.conditional([0.1], x_new, observation_sd=[0.3, 0.1])
        assert_allclose(future_mean, mean)
        assert_allclose(future_cov - cov, np.diag([0.09, 0.01]), atol=1e-14)

    def test_grid_matches_known_truncated_normal_posterior(self):
        data = Observations([[0.0]], [0.4], [0.3])
        cal = Calibrator(LinearModel(), self.controls, self.parameters, data, Discrepancy(0, (1,)))
        grid = grid_posterior(cal.log_likelihood, BetaPrior(self.parameters, [1], [1]), 201)
        analytic = truncnorm((-3 - 0.4) / 0.3, (3 - 0.4) / 0.3, loc=0.4, scale=0.3)
        stats = grid.summary()["offset"]
        assert_allclose([stats["q05"], stats["median"], stats["q95"]],
                        analytic.ppf([0.05, 0.50, 0.95]), atol=0.001)
        self.assertAlmostEqual(stats["mean"], analytic.mean(), places=7)
        self.assertAlmostEqual(grid.mass.sum(), 1.0, places=12)

    def test_replicates_leave_shared_bias_uncertainty(self):
        # At a single control setting, averaging n tests leaves variance d² + s²/n.
        n, d, s = 24, 0.2, 0.1
        data = Observations(np.zeros((n, 1)), np.zeros(n), np.full(n, s))
        cal = Calibrator(LinearModel(), self.controls, self.parameters, data, Discrepancy(d, (1,)))
        expected_drop = -0.5 * 0.3**2 / (d**2 + s**2 / n)
        self.assertAlmostEqual(cal.log_likelihood([0.3]) - cal.log_likelihood([0]), expected_drop)

    def test_predictive_mixture_cdf_quantile_and_point_mass(self):
        mixture = PredictiveMixture(np.array([0.3, 0.7]), np.array([[0.0], [2.0]]),
                                    np.array([[0.4], [0.8]]))
        threshold = 1.2
        expected = 0.3 * norm.cdf(threshold / 0.4) + 0.7 * norm.cdf((threshold - 2) / 0.8)
        self.assertAlmostEqual(mixture.cdf(threshold)[0], expected)
        assert_allclose(mixture.cdf(mixture.quantile(0.05)), 0.05)
        assert_allclose(mixture.cdf(mixture.quantile(0.95)), 0.95)
        point = PredictiveMixture(np.array([1.0]), np.array([[3.0]]), np.array([[0.0]]))
        self.assertEqual(point.cdf(3.0)[0], 1)
        self.assertEqual(point.quantile(0.5)[0], 3)

    def test_invalid_noise_and_bounds_rejected(self):
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            Observations([[0.5]], [0.1], [0])
        with self.assertRaisesRegex(ValueError, "bounds"):
            self.cal.log_likelihood([3.1])
        with self.assertRaisesRegex(ValueError, "bounds"):
            self.cal.conditional([0.1], [[-0.1]])
        with self.assertRaises(ValueError):
            self.cal.conditional([0.1], [[0.2]], observation_sd=[-0.3])

    def test_adapter_must_supply_joint_covariance(self):
        class MarginalsOnly:
            def joint(self, inputs):
                return np.zeros(len(inputs)), np.ones(len(inputs))

        cal = Calibrator(MarginalsOnly(), self.controls, self.parameters, self.data, self.discrepancy)
        with self.assertRaisesRegex(ValueError, "joint covariance"):
            cal.log_likelihood([0.1])

    def test_posterior_draws_and_equivalent_weighted_points_predict_the_same_cdf(self):
        new = [[0.3], [0.7]]
        draws = PredictiveMixture.from_parameters([[0.1], [0.1], [0.3]], self.cal, new)
        weighted = PredictiveMixture.from_parameters([[0.1], [0.3]], self.cal, new, weights=[2, 1])
        assert_allclose(draws.cdf(0.55), weighted.cdf(0.55))
        with self.assertRaisesRegex(ValueError, "weights"):
            PredictiveMixture.from_parameters([[0.1]], self.cal, new, weights=[0])

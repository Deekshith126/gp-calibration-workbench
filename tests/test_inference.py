import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import beta

from benchcal.domain import Box
from benchcal.inference import BetaPrior, grid_posterior
from benchcal.sampling import diagnostics, metropolis


class TestInference(unittest.TestCase):
    def test_bounded_beta_prior_and_flat_likelihood(self):
        box = Box(("x",), [12.0], [20.0])
        prior = BetaPrior(box, [2.0], [4.0])
        self.assertAlmostEqual(prior.logpdf([14]), beta.logpdf(0.25, 2, 4) - np.log(8))
        self.assertEqual(prior.logpdf([20]), -np.inf)
        self.assertEqual(prior.logpdf([11]), -np.inf)
        grid = grid_posterior(lambda x: 0, prior, 200)
        s = grid.summary()["x"]
        assert_allclose([s["q05"], s["median"], s["q95"]],
                        12 + 8 * beta.ppf([0.05, 0.5, 0.95], 2, 4), atol=0.002)

    def test_mcmc_recovers_analytic_target_and_records_rejections(self):
        box = Box(("x",), [-2], [2])
        prior = BetaPrior(box, [1], [1])
        result = metropolis(lambda p: -0.5 * ((p[0] - 0.25) / 0.26)**2,
                            prior, seed=405, warmup=450, draws=1250)
        values = result.values
        self.assertEqual(values.shape, (4, 1250, 1))
        self.assertTrue(np.all((values > -2) & (values < 2)))
        self.assertTrue(np.any(np.diff(values[0, :, 0]) == 0))
        self.assertTrue(np.all((result.acceptance > 0.1) & (result.acceptance < 0.85)))
        s = diagnostics(values, box.names)["x"]
        self.assertAlmostEqual(s["mean"], 0.25, delta=0.035)
        self.assertAlmostEqual(values.std(), 0.26, delta=0.03)
        self.assertLess(s["rhat"], 1.05)
        self.assertGreater(s["mcse_mean"], 0)

    def test_diagnostics_flag_separated_and_stuck_chains(self):
        rng = np.random.default_rng(48)
        samples = rng.normal(0, 0.1, size=(4, 200, 1))
        samples[0] += 2
        self.assertGreater(diagnostics(samples, ["x"])["x"]["rhat"], 1.1)
        self.assertIsNone(diagnostics(np.zeros((4, 200, 1)), ["x"])["x"]["rhat"])

    def test_grid_rejects_invalid_density_and_unbounded_size(self):
        prior = BetaPrior(Box(("a", "b"), [0, 0], [1, 1]), [2, 2], [2, 2])
        with self.assertRaisesRegex(ValueError, "normalization"):
            grid_posterior(lambda _: -np.inf, prior, 4)
        with self.assertRaisesRegex(ValueError, "total cells"):
            grid_posterior(lambda _: 0, prior, 400)

    def test_grid_mass_is_stable_for_small_physical_units(self):
        tiny_domain = Box(("a", "b"), [0, 0], [1e-200, 1e-200])
        prior = BetaPrior(tiny_domain, [1, 1], [1, 1])
        grid = grid_posterior(lambda _: 0, prior, 5)
        assert_allclose(grid.mass, np.full(25, 1 / 25))

"""Compare NLC fits with an independent optimization formulation."""

import unittest

import cvxpy as cp
import numpy as np

from nlcden import NLCDensity


INSTALLED_SOLVERS = set(cp.installed_solvers())
SOLVER = next(
    (name for name in (cp.CLARABEL, cp.SCS) if name in INSTALLED_SOLVERS), None
)
OBJECTIVE_TOL = 5e-5 if SOLVER == cp.SCS else 2e-6


@unittest.skipIf(SOLVER is None, "CLARABEL or SCS is required")
class NearlyLogConcaveReferenceTests(unittest.TestCase):
    def test_weighted_free_knot_objective_matches_absolute_value_form(self):
        samples = np.array([-2.0, -0.7, 0.1, 1.4, 3.0])
        counts = np.array([9, 2, 13, 1, 5])
        frequencies = counts / counts.sum()
        training_samples = np.repeat(samples, counts)

        for panels, V in ((2, 0.65), (3, 2.5), (4, 0.65)):
            with self.subTest(panels=panels, V=V):
                nodes = np.linspace(
                    samples[:-1], samples[1:], panels + 1, axis=1
                ).ravel()
                weights = np.ones(panels + 1)
                weights[[0, -1]] = 0.5
                widths = np.diff(samples) / panels
                log_weights = np.log(np.outer(widths, weights).ravel())

                # Direct absolute-value formulation in the original
                # coordinates. The intercept cancels when the likelihood
                # is profiled over the trapezoidal mass.
                slope = cp.Variable()
                downward = cp.Variable(samples.size - 2, nonneg=True)
                upward = cp.Variable(samples.size - 1, nonneg=True)
                moments = cp.Variable(samples.size - 1)

                def base(x):
                    return slope * x - np.abs(x - samples[1:-1]) @ downward

                node_heights = cp.hstack([
                    base(x) + cp.sum(cp.abs(x * upward - moments))
                    for x in nodes
                ])
                # The knot in gap j lies in [samples[j], samples[j+1]],
                # so each absolute value has a known sign at a sample.
                indices = np.arange(samples.size - 1)
                sample_heights = cp.hstack([
                    base(x) + np.where(indices < i, 1, -1)
                    @ (x * upward - moments)
                    for i, x in enumerate(samples)
                ])
                reference = cp.Problem(
                    cp.Minimize(
                        cp.log_sum_exp(node_heights + log_weights)
                        - frequencies @ sample_heights
                    ),
                    [
                        cp.sum(upward) <= V / 2,
                        moments >= cp.multiply(samples[:-1], upward),
                        moments <= cp.multiply(samples[1:], upward)
                    ]
                )
                reference.solve(solver=SOLVER)
                self.assertEqual(reference.status, cp.OPTIMAL)

                fit = NLCDensity(
                    V=V, solver=SOLVER, round_digits=None,
                    subintervals_per_gap=panels
                ).fit(training_samples)
                fitted_objective = (
                    np.logaddexp.reduce(fit.score_samples(nodes) + log_weights)
                    - frequencies @ fit.score_samples(samples)
                )
                self.assertAlmostEqual(
                    fitted_objective, reference.value, delta=OBJECTIVE_TOL
                )


if __name__ == "__main__":
    unittest.main()

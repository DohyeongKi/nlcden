"""Regression tests for estimator validation, recovery, and fitting."""

import contextlib
import io
import unittest
import warnings
from unittest.mock import Mock, patch

import cvxpy as cp
import numpy as np

from nlcden import NLCDensity, ParameterSearchCV, cross_validate
from nlcden.cross_validation import _fit_and_evaluate_split
from nlcden.optimization_solver import (
    _build_nlc_problem, _compute_half_upward_slope_variation, _recover_nlc_knots
)


INSTALLED_SOLVERS = set(cp.installed_solvers())
SOLVER = next(
    (name for name in (cp.CLARABEL, cp.SCS) if name in INSTALLED_SOLVERS), None
)
SOLVE_TOL = 1e-3 if SOLVER == cp.SCS else 2e-4


class ParameterTests(unittest.TestCase):
    def test_only_method_and_budget_can_be_positional(self):
        estimator = NLCDensity("tv", 1.5, round_digits=2, subintervals_per_gap=4)
        self.assertEqual(estimator.method, "tv")
        self.assertEqual(estimator.V, 1.5)
        self.assertEqual(estimator.round_digits, 2)
        self.assertEqual(estimator.subintervals_per_gap, 4)
        with self.assertRaises(TypeError):
            NLCDensity("tv", 1.5, 2)

    def test_subintervals_per_gap_validation_and_round_trip(self):
        estimator = NLCDensity()
        self.assertEqual(estimator.get_params()["subintervals_per_gap"], 2)
        estimator.set_params(subintervals_per_gap=np.int64(3))
        self.assertEqual(estimator.get_params()["subintervals_per_gap"], 3)
        estimator.set_params(subintervals_per_gap=np.int64(1))
        self.assertEqual(estimator.get_params()["subintervals_per_gap"], 1)
        for invalid in (0, -1, 1.0, 2.5, False, True, np.bool_(True)):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError) as exc:
                    NLCDensity(subintervals_per_gap=invalid)
                self.assertIn(
                    f"Invalid subintervals_per_gap: {invalid!r}",
                    str(exc.exception),
                )

    def test_set_params_preserves_fitted_estimator_after_rejected_update(self):
        knots = np.array([0.0, 1.0])
        raw_heights = np.array([0.0, 2.0])
        points = [-0.1, 0.5, 1.1, 2.0]
        for updates, message in (
            (dict(round_digits=0, unknown_option=True), "Invalid parameter"),
            (dict(round_digits=0, support_tol=-0.2), "Invalid support_tol"),
        ):
            with self.subTest(updates=updates):
                estimator = NLCDensity(method="lc", support_tol=0.125)
                with patch(
                    "nlcden.nlcden.solve_cvx_problem",
                    return_value=([(knots, raw_heights)], None),
                ):
                    estimator.fit(knots)
                original_params = estimator.get_params()
                original_scores = estimator.score_samples(points)

                with self.assertRaisesRegex(ValueError, message):
                    estimator.set_params(**updates)

                self.assertEqual(estimator.get_params(), original_params)
                np.testing.assert_array_equal(
                    estimator.score_samples(points), original_scores,
                )

    def test_requires_two_distinct_sample_values_after_rounding(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            NLCDensity().fit([0.1001, 0.1002, 0.1003])

    def test_fit_revalidates_current_parameters_before_solving(self):
        for name, value in (
            ("method", "invalid"),
            ("method", np.array(["lc"])),
            ("V", -1.0),
        ):
            with self.subTest(parameter=name, value=value):
                estimator = NLCDensity()
                setattr(estimator, name, value)
                with patch("nlcden.nlcden.solve_cvx_problem") as solve:
                    with self.assertRaisesRegex(ValueError, f"Invalid {name}"):
                        estimator.fit([0.0, 1.0])
                solve.assert_not_called()

    def test_rejects_solver_iterator_without_consuming_it(self):
        estimator = NLCDensity()
        solver = iter([cp.CLARABEL])
        with self.assertRaisesRegex(TypeError, "solver.*iterator"):
            NLCDensity(solver=solver)
        with self.assertRaisesRegex(TypeError, "solver.*iterator"):
            estimator.set_params(solver=solver)
        self.assertIsNone(estimator.solver)

        estimator.solver = solver
        with self.assertRaisesRegex(TypeError, "solver.*iterator"):
            estimator.fit([0.0, 1.0])
        self.assertEqual(next(solver), cp.CLARABEL)

    def test_nlc_still_requires_positive_budget(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            NLCDensity(method="nlc", V=0)

    def test_reports_an_unrepresentable_panel_width(self):
        samples = [0.0, np.nextafter(0.0, 1.0), 1.0]
        for method in ("lc", "nlc"):
            with self.subTest(method=method):
                estimator = NLCDensity(method=method, round_digits=None)
                with self.assertRaisesRegex(
                    ValueError, "panel width cannot be represented"
                ):
                    estimator.fit(samples)

    def test_tv_rejects_a_grid_with_collapsed_panels(self):
        estimator = NLCDensity(
            method="tv", V=1.0, round_digits=None, subintervals_per_gap=3
        )
        with self.assertRaisesRegex(
            ValueError, "TV grid is not strictly increasing"
        ):
            estimator.fit([1e16, 1e16 + 4])


class FitRecoveryTests(unittest.TestCase):
    def test_scores_fits_saved_before_rounding_aware_normalization(self):
        estimator = NLCDensity(method="lc", round_digits=1, support_tol=0.01)
        # Older saved fits have only the training knot grid for scoring.
        estimator.knots_ = np.array([0.0, 1.0])
        estimator.log_density_ = np.array([[-2.0, -1.0]])
        estimator.is_fitted_ = True

        left = 0.0 - 0.05 - estimator.support_tol
        right = 1.0 + 0.05 + estimator.support_tol
        points = [
            np.nextafter(left, -np.inf), left, 0.5, right,
            np.nextafter(right, np.inf)
        ]
        np.testing.assert_array_equal(
            estimator.score_samples(points), [-np.inf, -2.0, -1.5, -1.0, -np.inf]
        )

    def test_normalization_with_a_large_log_height_difference(self):
        knots = np.array([0.0, 1.0])
        raw_heights = np.array([-1500.0, 0.0])
        with patch(
            "nlcden.nlcden.solve_cvx_problem",
            return_value=([(knots, raw_heights)], None),
        ):
            estimator = NLCDensity(method="lc", round_digits=None).fit(knots)

        # The exact unnormalized mass is (1 - exp(-1500)) / 1500,
        # which is 1 / 1500 at floating-point precision.
        np.testing.assert_allclose(
            estimator.log_density_[0], raw_heights + np.log(1500),
            rtol=0, atol=1e-12,
        )

    def test_rounding_extends_and_normalizes_each_nlc_fit(self):
        budgets = [3.0, 4.0]
        fits = [
            (np.array([0.0, 0.5, 2.0]), np.array([0.0, -1.0, -0.25])),
            (np.array([0.0, 1.5, 2.0]), np.array([0.0, -0.75, 0.75])),
        ]
        with patch("nlcden.nlcden.solve_cvx_problem", return_value=(fits, budgets)):
            estimator = NLCDensity(V=budgets, round_digits=0, support_tol=0.125)
            estimator.fit([0, 2])

        # The native affine branches meet at 0.5 and 1.5, respectively.
        # Integrate each exponential branch over its portion of [-0.5, 2.5].
        mass = np.array([
            (np.e - np.exp(-1)) / 2 + 2 * (1 - np.exp(-1)),
            2 * (np.exp(0.25) - np.exp(-0.75))
            + (np.exp(2.25) - np.exp(-0.75)) / 3,
        ])
        locations = np.array([-0.5, -0.25, 0.0, 0.5, 1.5, 2.0, 2.25, 2.5])
        raw = np.stack([
            np.maximum(-2 * locations, 0.5 * locations - 1.25),
            np.maximum(-0.5 * locations, 3 * locations - 5.25),
        ])
        expected = raw - np.log(mass[:, None])

        np.testing.assert_array_equal(estimator.knots_, [0, 0.5, 1.5, 2])
        np.testing.assert_allclose(
            estimator.log_density_, expected[:, 2:6], rtol=0, atol=1e-13,
        )
        np.testing.assert_allclose(
            estimator.score_samples(locations), expected, rtol=0, atol=1e-13,
        )

        left, right = -0.625, 2.625
        np.testing.assert_allclose(
            estimator.score_samples([left, right]), expected[:, [0, -1]],
            rtol=0, atol=1e-13,
        )
        outside = [np.nextafter(left, -np.inf), np.nextafter(right, np.inf)]
        self.assertTrue(np.all(np.isneginf(estimator.score_samples(outside))))

    def test_no_rounding_clamps_only_at_sample_boundaries(self):
        knots = np.array([0.0, 1.0])
        raw_heights = np.array([0.0, 2.0])
        with patch(
            "nlcden.nlcden.solve_cvx_problem",
            return_value=([(knots, raw_heights)], None),
        ):
            estimator = NLCDensity(method="lc", round_digits=None, support_tol=0.125)
            estimator.fit(knots)

        expected = raw_heights - np.log(np.expm1(2.0) / 2.0)
        np.testing.assert_allclose(
            estimator.log_density_[0], expected, rtol=0, atol=1e-13,
        )
        np.testing.assert_allclose(
            estimator.score_samples([-0.125, 1.125]), expected, rtol=0, atol=1e-13,
        )

    def test_final_variation_warning_keeps_the_fit(self):
        tiny_gap = 2.0**-55
        knots = np.array([0.0, tiny_gap, 0.125, 1.0])
        heights = np.array([0.0, tiny_gap, 0.125, -6.0])
        # Before normalization the slopes are 1, 1 and -7. The tiny
        # height difference rounds to zero during normalization.
        for method, V, expected_message in (
            ("lc", None, "fitted LC density violates log-concavity"),
            ("nlc", 0.25, "fitted NLC density.*exceeds its variation budget"),
            ("tv", 8.0, "fitted TV density.*exceeds its variation budget"),
        ):
            with self.subTest(method=method):
                budgets = None if V is None else [V]
                with patch(
                    "nlcden.nlcden.solve_cvx_problem",
                    return_value=([(knots, heights)], budgets),
                ), self.assertWarnsRegex(RuntimeWarning, expected_message):
                    estimator = NLCDensity(method, V, round_digits=None)
                    estimator.fit(knots)

                self.assertTrue(estimator.is_fitted_)
                np.testing.assert_array_equal(estimator.knots_, knots)
                self.assertTrue(np.all(np.isfinite(estimator.score_samples(knots))))

    def test_final_variation_warning_identifies_the_affected_fit(self):
        first_knots = np.array([0.0, 0.125, 1.0])
        other_knots = np.array([0.0, 2.0**-55, 0.125, 1.0])
        fits = [
            (first_knots, np.array([0.0, 0.125, -6.0])),
            (other_knots, np.array([0.0, 0.0, 0.125, 1.0]))
        ]
        budgets = [0.25, 2.0]
        # Only the first fit exceeds its budget when evaluated on a
        # shared grid that includes the second fit's very small gap.
        with patch(
            "nlcden.nlcden.solve_cvx_problem", return_value=(fits, budgets)
        ), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator = NLCDensity(V=budgets, round_digits=None).fit(first_knots)

        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, RuntimeWarning)
        self.assertIn("V = 0.25", str(caught[0].message))
        self.assertEqual(estimator.V_, budgets)
        self.assertTrue(np.all(np.isfinite(estimator.score_samples(other_knots))))

    def test_one_rounding_extension_can_collapse_in_floating_point(self):
        knots = np.array([1.0, float(2**53)])
        with patch(
            "nlcden.nlcden.solve_cvx_problem",
            return_value=([(knots, np.zeros(2))], None),
        ):
            estimator = NLCDensity(method="lc", round_digits=1).fit(knots)

        # The left padding is representable, while adding 0.05 to the
        # right endpoint rounds back to that endpoint.
        expected = -np.log(knots[-1] - 0.95)
        points = [0.95, knots[-1], np.nextafter(knots[-1], np.inf)]
        np.testing.assert_allclose(
            estimator.score_samples(points), [expected, expected, -np.inf],
        )

    def test_rounding_extension_when_slope_overflows_but_heights_are_finite(self):
        knots = np.array([0.0, 2e-160])
        raw_heights = np.array([0.0, 1e150])
        with patch(
            "nlcden.nlcden.solve_cvx_problem",
            return_value=([(knots, raw_heights)], None),
        ), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator = NLCDensity(method="lc", round_digits=160).fit(knots)

        self.assertEqual(len(caught), 0)
        # The exponential falls sharply from the right support endpoint.
        # Its normalized right height is log(slope) to floating precision.
        right = knots[-1] + 0.5 * 10.0**(-160)
        expected = np.log(raw_heights[-1]) - np.log(knots[-1])
        np.testing.assert_allclose(
            estimator.score_samples([right]), [expected], rtol=0, atol=1e-12,
        )

    def test_free_knot_recovery_reports_coarse_float_spacing(self):
        X = np.array([1e16, 1e16 + 4])
        args = (X, np.diff(X), 4.0, 0.0, np.array([-0.8]), np.ones(1))

        # The ideal location at 60% of the gap rounds to the midpoint.
        # Evaluate the actual numerical hinge at that midpoint.
        with self.assertWarnsRegex(RuntimeWarning, "fractional displacement"):
            knots, log_heights = _recover_nlc_knots(*args, np.array([0.6]))
        np.testing.assert_array_equal(knots, [X[0], X[0] + 2, X[1]])
        np.testing.assert_allclose(log_heights, [0.0, -0.4, 0.0])

        # At 10% of the gap there is no representable interior root.
        with self.assertRaisesRegex(ValueError, "cannot be represented"):
            _recover_nlc_knots(*args, np.array([0.1]))

    def test_nlc_endpoint_atoms_contribute_at_the_shared_sample(self):
        samples = np.array([2.0, 4.0, 6.0])
        left_slopes = np.array([-1.0, -0.75])
        masses = np.array([0.25, 0.5])
        moments = np.array([0.25, 0.0])
        # Both atoms land on the middle sample. The actual slopes
        # are -1 and 0.25 in the scaled coordinate, so there is one
        # upward jump of 1.25 and no extra interior knot.
        knots, heights = _recover_nlc_knots(
            samples, np.diff(samples), 4.0, 0.0, left_slopes, masses, moments
        )
        np.testing.assert_array_equal(knots, samples)
        np.testing.assert_array_equal(heights, [0.0, -0.5, -0.375])
        self.assertAlmostEqual(
            _compute_half_upward_slope_variation(left_slopes, masses, moments),
            0.625,
        )


class SolverOutcomeTests(unittest.TestCase):
    def test_rejects_finite_solution_with_optimal_inaccurate_status(self):
        # Simulate a solver path that returns an inaccurate result.
        problem = Mock(status=cp.OPTIMAL_INACCURATE, value=1.0)
        solution = problem, cp.Constant([0.0, 0.0]), None
        with patch(
            "nlcden.optimization_solver._build_fixed_grid_problem",
            return_value=solution,
        ), contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaisesRegex(
                RuntimeError, "Optimization failed"
            ) as error:
                NLCDensity(method="lc").fit([0.0, 1.0])

        cause = error.exception.__cause__
        self.assertIsInstance(cause, ValueError)
        self.assertEqual(str(cause), "Solver status is 'optimal_inaccurate'")
        self.assertIn(
            f"Optimization failed with error: {cause}", output.getvalue()
        )

    def test_tries_next_solver_after_backend_error_and_failed_knot_recovery(self):
        knots = np.array([1e16, 1e16 + 2])
        solvers = ["BACKEND_ERROR", "UNREPRESENTABLE", "USABLE", "UNUSED"]
        problem = Mock(status=cp.OPTIMAL, value=1.0)
        left_slopes, masses, moments = (
            cp.Parameter(1, value=[0.0]) for _ in range(3)
        )

        def solve(*, solver, **kwargs):
            if solver == "BACKEND_ERROR":
                raise RuntimeError("Backend failed")
            if solver == "UNREPRESENTABLE":
                # The fitted midpoint rounds to the left endpoint.
                left_slopes.value = [-0.5]
                masses.value = [0.5]
                moments.value = [0.25]
            else:
                left_slopes.value = [0.0]
                masses.value = [0.0]
                moments.value = [0.0]

        problem.solve.side_effect = solve
        solution = (
            problem, cp.Constant([0.0, 0.0]), left_slopes, masses, moments,
            cp.Parameter(nonneg=True)
        )
        with patch.object(cp, "installed_solvers", return_value=solvers), patch(
            "nlcden.optimization_solver._build_nlc_problem", return_value=solution
        ):
            estimator = NLCDensity(
                V=1.0, solver=solvers, round_digits=None, subintervals_per_gap=1
            ).fit(knots)

        self.assertEqual(
            [call.kwargs["solver"] for call in problem.solve.call_args_list],
            solvers[:3],
        )
        self.assertEqual(estimator.V_, [1.0])
        np.testing.assert_array_equal(estimator.knots_, knots)
        np.testing.assert_allclose(estimator.score_samples(knots), -np.log(2.0))

    def test_nlc_scales_budget_at_float_limits(self):
        float_info = np.finfo(np.float64)
        smallest = float_info.smallest_subnormal
        largest = float_info.max
        # The first two budgets both round to the smallest positive
        # float. The last would overflow if multiplied before halving.
        for V, sample_range, expected_budget in (
            (0.6, 2 * smallest, smallest),
            (2 * smallest, 0.6, smallest),
            (largest, 2.0, largest),
        ):
            with self.subTest(V=V, sample_range=sample_range):
                # Use a constant fit to isolate the budget calculation
                # from the backend's feasibility tolerance.
                V_param = cp.Parameter(nonneg=True)
                problem = Mock(status=cp.OPTIMAL, value=1.0)
                zero = cp.Constant([0.0])
                solution = (
                    problem, cp.Constant([0.0, 0.0]), zero, zero, zero, V_param
                )
                with patch(
                    "nlcden.optimization_solver._build_nlc_problem",
                    return_value=solution,
                ):
                    NLCDensity(V=V, round_digits=None).fit([0.0, sample_range])

                problem.solve.assert_called_once()
                self.assertEqual(V_param.value, expected_budget)

    def test_nlc_rejects_excess_variation_at_a_sample_boundary(self):
        X = [0.0, 0.5e-12, 1e-12]
        # The solver reports a small positive slope jump in scaled
        # coordinates, corresponding to 2 in the original coordinates.
        # Zero atom masses alone would pass the budget check.
        solution = (
            Mock(status=cp.OPTIMAL, value=1.0), cp.Constant([0.0, 0.0, 0.0]),
            cp.Constant([0.0, 2e-12]), cp.Constant([0.0, 0.0]),
            cp.Constant([0.0, 0.0]), cp.Parameter(nonneg=True)
        )
        with patch(
            "nlcden.optimization_solver._build_nlc_problem",
            return_value=solution,
        ), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(
                RuntimeError, "Optimization failed for the smallest value"
            ) as error:
                NLCDensity(V=0.25, round_digits=None).fit(X)

        self.assertIn(
            "exceeds the variation budget", str(error.exception.__cause__)
        )

    def test_tv_rejects_excess_variation_on_a_short_interval(self):
        X = [0.0, 0.0, 0.0, 1e-8]
        # A scaled jump of 4e-8 on this interval corresponds to a
        # jump of 4 in the original coordinates.
        solution = (
            Mock(status=cp.OPTIMAL, value=1.0), cp.Constant([0.0, 0.0, 0.0]),
            cp.Constant(4e-8)
        )
        with patch(
            "nlcden.optimization_solver._build_fixed_grid_problem",
            return_value=solution,
        ), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(
                RuntimeError, "Optimization failed for the smallest value"
            ) as error:
                NLCDensity(method="tv", V=1.0, round_digits=None).fit(X)

        self.assertIn(
            "exceeds the variation budget", str(error.exception.__cause__)
        )

    def test_nlc_recovery_preserves_slope_jumps_across_a_tiny_gap(self):
        gap = 2.0**-30
        X = np.array([0.0, 0.25, 0.25 + gap, 1.0])
        V = 0.25
        knot = 0.5 * (X[-2] + X[-1])
        sample_heights = -X + V * np.maximum(X - knot, 0.0)
        # Simulate a small solver residual in the height equation for
        # the tiny gap. Using both solved heights would shift its slope
        # by -0.5 and create a spurious upward jump at its right end.
        sample_heights[2:] -= 0.5 * gap
        solution = (
            Mock(status=cp.OPTIMAL, value=0.0), cp.Constant(sample_heights),
            cp.Constant([-1.0, -1.0, -1.0]), cp.Constant([0.0, 0.0, V / 2]),
            cp.Constant([0.0, 0.0, V / 4]), cp.Parameter(nonneg=True)
        )
        with patch(
            "nlcden.optimization_solver._build_nlc_problem", return_value=solution
        ):
            estimator = NLCDensity(V=V, round_digits=None).fit(X)

        np.testing.assert_array_equal(estimator.knots_, np.insert(X, 3, knot))
        slopes = np.diff(estimator.log_density_[0]) / np.diff(estimator.knots_)
        np.testing.assert_allclose(
            slopes, [-1.0, -1.0, -1.0, -0.75], rtol=0, atol=1e-7
        )

    def test_stops_after_all_solvers_fail_for_a_budget(self):
        solvers = ["first_solver", "second_solver"]
        budget = cp.Parameter(nonneg=True)
        attempts = []

        def solve(*, solver, warm_start, verbose):
            attempts.append((float(budget.value), solver, warm_start))
            if budget.value >= 0.5:
                raise cp.SolverError(f"Failure from {solver}")

        problem = Mock(status=cp.OPTIMAL, value=1.0, solve=Mock(side_effect=solve))
        solution = (
            problem, cp.Constant([0.0, 0.0]), cp.Constant([0.0]),
            cp.Constant([0.0]), cp.Constant([0.0]), budget
        )
        output = io.StringIO()
        with (
            patch.object(cp, "installed_solvers", return_value=solvers),
            patch(
                "nlcden.optimization_solver._build_nlc_problem",
                return_value=solution
            ),
            contextlib.redirect_stdout(output)
        ):
            estimator = NLCDensity(V=[2.0, 0.25, 1.0], solver=solvers).fit([0, 1])

        self.assertEqual(estimator.V_, [0.25])
        self.assertEqual(attempts, [
            (0.125, solvers[0], False),
            (0.5, solvers[0], True),
            (0.5, solvers[1], True),
        ])
        self.assertIn("Failure from second_solver", output.getvalue())


@unittest.skipIf(SOLVER is None, "CLARABEL or SCS is required")
class DensityEstimationTests(unittest.TestCase):
    def assert_unit_mass(self, estimator):
        # Independent Gauss–Legendre integration of the publicly scored
        # function over the knot intervals and the rounding extensions.
        knots = estimator.knots_
        if estimator.round_digits is not None:
            half_unit = 0.5 * 10.0**(-int(estimator.round_digits))
            knots = np.unique(np.r_[knots[0] - half_unit, knots, knots[-1] + half_unit])
        nodes, weights = np.polynomial.legendre.leggauss(24)
        half_widths = 0.5 * np.diff(knots)
        locations = knots[:-1, None] + half_widths[:, None] * (1.0 + nodes)
        log_density = estimator.score_samples(locations.ravel())
        density = np.exp(np.atleast_2d(log_density))
        mass = density @ (half_widths[:, None] * weights).ravel()
        np.testing.assert_allclose(mass, 1.0, rtol=0, atol=1e-10)

    def test_nlc_free_knot_asymmetric_two_point_reference(self):
        X = np.repeat([0, 1], [46, 54])
        estimator = NLCDensity(V=2, solver=SOLVER, subintervals_per_gap=3).fit(X)

        # Let D be the difference in log-density between the sample values.
        # The upward jump binds at 2. For a root between 1/3 and 2/3,
        # optimizing its location equalizes the two interior heights,
        # making them both D/2 - 1/3 relative to the first sample value.
        # Writing r = exp(D/2) makes the profiled trapezoidal mass
        # proportional to 1 + r**2 + 4*r*exp(-1/3). The stationary
        # point solves (1-p)*r**2 + 2*b*r - p = 0, where p is the
        # right sample frequency and b = (1-2*p)*exp(-1/3).
        p = np.mean(X == 1)
        b = (1 - 2 * p) * np.exp(-1 / 3)
        r = (np.sqrt(b**2 + p * (1 - p)) - b) / (1 - p)
        expected_difference = 2 * np.log(r)
        np.testing.assert_allclose(
            estimator.knots_, [0, 0.5 + expected_difference / 4, 1],
            rtol=0, atol=SOLVE_TOL,
        )
        heights = estimator.log_density_[0]
        self.assertAlmostEqual(
            heights[-1] - heights[0], expected_difference, delta=SOLVE_TOL,
        )
        slopes = np.diff(heights) / np.diff(estimator.knots_)
        self.assertAlmostEqual(slopes[1] - slopes[0], 2, delta=SOLVE_TOL)
        self.assert_unit_mass(estimator)

        coarse = NLCDensity(V=2, solver=SOLVER).fit(X)
        np.testing.assert_allclose(
            coarse.knots_, [0, 0.5, 1], rtol=0, atol=SOLVE_TOL,
        )

    def test_nlc_union_of_knots_preserves_each_budget_fit(self):
        X = np.repeat([0, 1], [46, 54])
        options = dict(solver=SOLVER, subintervals_per_gap=3)
        joint = NLCDensity(V=[2, 1], **options).fit(X)
        self.assertEqual(joint.V_, [1, 2])
        self.assertEqual(len(joint.knots_), 4)
        locations = np.linspace(0, 1, 101)
        for idx, V in enumerate(joint.V_):
            individual = NLCDensity(V=V, **options).fit(X)
            np.testing.assert_allclose(
                joint.score_samples(locations)[idx],
                individual.score_samples(locations), rtol=0, atol=2 * SOLVE_TOL,
            )
        self.assert_unit_mass(joint)

    def test_nlc_one_panel_per_gap_uses_sample_heights(self):
        estimator = NLCDensity(
            V=2, solver=SOLVER, subintervals_per_gap=1,
        ).fit([0, 1, 1, 1])

        # The trapezoid uses only the endpoint heights, whose exponentials
        # are proportional to the empirical frequencies at the optimum.
        # The interior knot and jump can vary without changing this objective.
        np.testing.assert_array_equal(estimator.knots_[[0, -1]], [0, 1])
        heights = estimator.log_density_[0]
        self.assertAlmostEqual(heights[-1] - heights[0], np.log(3), delta=SOLVE_TOL)
        slopes = np.diff(heights) / np.diff(estimator.knots_)
        self.assertLessEqual(np.maximum(np.diff(slopes), 0).sum(), 2 + SOLVE_TOL)
        self.assert_unit_mass(estimator)

    def test_midpoint_restricted_q2_objective_matches_fixed_grid(self):
        samples = np.array([0.0, 0.18, 0.57, 1.0])
        frequencies = np.array([7, 3, 1, 4]) / 15
        V = 2.5
        (
            free_knot_problem, sample_heights, _, masses, moments, mass_budget
        ) = _build_nlc_problem(np.diff(samples), frequencies, 1.0, 2)
        mass_budget.value = V / 2
        restricted = cp.Problem(
            free_knot_problem.objective,
            [*free_knot_problem.constraints, moments == 0.5 * masses],
        )

        # Independent fixed-midpoint objective in knot heights. The jumps
        # are upward and their direct slope-variation budget is V.
        knots = np.sort(np.r_[samples, (samples[:-1] + samples[1:]) / 2])
        widths = np.diff(knots)
        heights = cp.Variable(knots.size)
        slopes = cp.multiply(1.0 / widths, heights[1:] - heights[:-1])
        jumps = slopes[1:] - slopes[:-1]
        density = cp.exp(heights)
        objective = (
            -(frequencies @ heights[::2])
            + 0.5 * (widths @ (density[:-1] + density[1:]))
        )
        reference = cp.Problem(cp.Minimize(objective), [
            jumps[::2] >= 0, jumps[1::2] <= 0, cp.sum(jumps[::2]) <= V,
        ])
        restricted.solve(solver=SOLVER)
        reference.solve(solver=SOLVER)
        self.assertIn(restricted.status, (cp.OPTIMAL, cp.OPTIMAL_INACCURATE))
        self.assertIn(reference.status, (cp.OPTIMAL, cp.OPTIMAL_INACCURATE))
        self.assertAlmostEqual(restricted.value, reference.value, delta=SOLVE_TOL)
        np.testing.assert_allclose(
            sample_heights.value, heights.value[::2], rtol=0, atol=2 * SOLVE_TOL,
        )

    def test_nlc_scaling_with_variation_budget(self):
        X = np.repeat([0, 1], [46, 54])
        options = dict(round_digits=None, solver=SOLVER, subintervals_per_gap=3)
        base = NLCDensity(V=2, **options).fit(X)
        scaled = NLCDensity(V=0.5, **options).fit(-3.0 + 4.0 * X)
        locations = np.linspace(0, 1, 101)
        np.testing.assert_allclose(
            scaled.score_samples(-3.0 + 4.0 * locations) + np.log(4.0),
            base.score_samples(locations), rtol=0, atol=2 * SOLVE_TOL,
        )

    def test_lc_and_tv_fit_short_training_intervals(self):
        width = 1e-8
        # Keep the scaled TV budget at 1 so this test isolates the
        # effect of the short interval from the budget check.
        V = 1.0 / width
        X = [0.0, 0.0, 0.0, width]
        # With two panels, the midpoint contributes only to the mass.
        # For TV, the budget can lower its density to k times the
        # geometric mean of the two endpoint densities. For LC, k is 1.
        # The profiled objective gives 3*r**2 + 2*k*r - 1 = 0, where
        # r is the square root of the right-to-left density ratio.
        for method, k in (("lc", 1.0), ("tv", np.exp(-width * V / 4))):
            with self.subTest(method=method):
                estimator = NLCDensity(
                    method, V, solver=SOLVER, round_digits=None
                ).fit(X)
                r = (np.sqrt(k**2 + 3.0) - k) / 3.0
                scores = estimator.score_samples([0.0, width])
                self.assertAlmostEqual(
                    scores[1] - scores[0], 2 * np.log(r), delta=SOLVE_TOL
                )
                self.assert_unit_mass(estimator)

    def test_lc_and_tv_are_invariant_to_change_of_units(self):
        X = np.array([0, .2, .2, .22, .22, .22, .23, .6, .95, 1])
        locations = np.linspace(0, 1, 101)
        scale = 1e6
        shift = -3 * scale
        V = 0.25
        for method in ("lc", "tv"):
            with self.subTest(method=method):
                options = dict(solver=SOLVER, round_digits=None)
                base = NLCDensity(method, V, **options).fit(X)
                scaled = NLCDensity(method, V / scale, **options).fit(
                    shift + scale * X
                )
                np.testing.assert_allclose(
                    scaled.score_samples(shift + scale * locations)
                    + np.log(scale),
                    base.score_samples(locations), rtol=0, atol=2 * SOLVE_TOL
                )

    def test_tv_can_put_upward_jump_at_a_sample_value(self):
        X = np.repeat([0, 1, 2], [50, 1, 50])
        estimator = NLCDensity(method="tv", V=2, solver=SOLVER).fit(X)
        np.testing.assert_array_equal(estimator.knots_, np.linspace(0, 2, 5))

        # Symmetry and the TV budget bound the magnitude of every slope
        # by 1. From equal endpoint heights, this gives minimum relative
        # heights of -1/2 at the midpoints and -1 at the middle sample.
        # At that profile the profiled objective has positive derivatives
        # in both relative heights, so the minimum is the centered cusp.
        heights = estimator.log_density_[0]
        np.testing.assert_allclose(
            heights - heights[0], [0, -0.5, -1, -0.5, 0],
            rtol=0, atol=SOLVE_TOL,
        )
        slope_jumps = np.diff(np.diff(heights) / np.diff(estimator.knots_))
        self.assertAlmostEqual(np.sum(np.abs(slope_jumps)), 2, delta=SOLVE_TOL)
        self.assert_unit_mass(estimator)

    def test_tv_uses_all_subdivision_nodes_as_knots(self):
        estimator = NLCDensity(
            method="tv", V=1, solver=SOLVER, subintervals_per_gap=3,
        ).fit([0, 1, 4])
        np.testing.assert_allclose(
            estimator.knots_, [0, 1 / 3, 2 / 3, 1, 2, 3, 4], rtol=0, atol=1e-14,
        )

    def test_tv_grid_size_with_numpy_integer_panel_count(self):
        for panel_count, n_samples in ((np.int8(2), 65), (np.uint8(2), 129)):
            with self.subTest(panel_count_type=type(panel_count)):
                samples = np.linspace(0, 1, n_samples)
                estimator = NLCDensity(
                    method="tv", V=1, solver=SOLVER, round_digits=None,
                    subintervals_per_gap=panel_count,
                ).fit(samples)
                expected_knots = np.linspace(0, 1, 2 * n_samples - 1)
                np.testing.assert_array_equal(
                    estimator.knots_, expected_knots
                )

    def test_tv_warns_and_fits_when_panel_boundaries_shift(self):
        X = np.array([1e16, 1e16 + 8])
        estimator = NLCDensity(
            method="tv", V=0.25, solver=SOLVER, round_digits=None,
            subintervals_per_gap=3
        )
        with self.assertWarnsRegex(
            RuntimeWarning, r"TV grid.*maximum fractional displacement 0\.0833"
        ):
            estimator.fit(X)

        np.testing.assert_array_equal(np.diff(estimator.knots_), [2, 4, 2])
        self.assertTrue(np.all(np.isfinite(estimator.score_samples(X))))

    def test_tv_one_panel_per_gap_uses_only_sample_knots(self):
        samples = [0, 1, 2]
        estimator = NLCDensity(
            method="tv", V=2, solver=SOLVER, subintervals_per_gap=1,
        ).fit(np.repeat(samples, [50, 1, 50]))

        # Symmetry gives equal endpoint heights. The TV budget allows the
        # middle height to be lowered by at most one. The profiled objective
        # decreases as that height is lowered throughout this interval.
        np.testing.assert_array_equal(estimator.knots_, samples)
        heights = estimator.log_density_[0]
        np.testing.assert_allclose(heights - heights[0], [0, -1, 0], atol=SOLVE_TOL)
        self.assert_unit_mass(estimator)

    def test_tv_with_two_knots_has_the_same_fit_for_all_budgets(self):
        estimator = NLCDensity(
            method="tv", V=[2, 0.001, 2, 0.25], solver=SOLVER,
            round_digits=None, subintervals_per_gap=1,
        ).fit([0, 1, 1, 1])

        self.assertEqual(estimator.V_, [0.001, 0.25, 2.0])
        np.testing.assert_array_equal(estimator.knots_, [0, 1])
        heights = estimator.log_density_
        self.assertEqual(heights.shape, (3, 2))
        np.testing.assert_allclose(
            heights - heights[0], 0, rtol=0, atol=SOLVE_TOL
        )
        # One trapezoid makes the endpoint density ratio equal the
        # empirical frequency ratio. Normalizing preserves that ratio.
        np.testing.assert_allclose(
            np.diff(heights, axis=1), np.log(3), rtol=0, atol=SOLVE_TOL,
        )
        self.assert_unit_mass(estimator)

    def test_lc_one_panel_per_gap_matches_the_original_objective(self):
        estimator = NLCDensity(
            method="lc", solver=SOLVER, subintervals_per_gap=np.int64(1),
        ).fit([0, 1, 1, 1])

        # With one panel, the endpoint exponentials are proportional to
        # the empirical frequencies. Normalization preserves their ratio.
        np.testing.assert_array_equal(estimator.knots_, [0, 1])
        self.assertAlmostEqual(
            np.diff(estimator.log_density_[0])[0], np.log(3), delta=SOLVE_TOL,
        )
        self.assert_unit_mass(estimator)

    def test_lc_uses_two_panels_per_gap_by_default(self):
        estimator = NLCDensity(method="lc", solver=SOLVER).fit([0, 1, 1, 1])
        np.testing.assert_array_equal(estimator.knots_, [0, 1])
        self.assertIsNone(estimator.V_)
        # With endpoint log-height difference D, the two-panel mass at
        # zero initial height is (1 + exp(D/2))**2 / 4. Its log derivative
        # matches the right sample frequency 3/4 at D = 2*log(3).
        self.assertAlmostEqual(
            np.diff(estimator.log_density_[0])[0], 2 * np.log(3), delta=SOLVE_TOL,
        )
        self.assert_unit_mass(estimator)

    def test_lc_custom_panels_with_unequal_gaps(self):
        samples = [0, 1, 3]
        X = np.repeat(samples, [19, 132, 38])
        estimator = NLCDensity(
            method="lc", solver=SOLVER, subintervals_per_gap=3,
        ).fit(X)

        # For trial heights log([1, 8, 1]), the three-panel mass in the
        # first gap has derivative w.r.t. its endpoint heights [19, 44]/18.
        # The second gap reverses these derivatives and doubles them
        # because it is twice as wide. After division by the total mass,
        # the gradient equals the sample frequencies. The profiled convex
        # objective is stationary at these heights, which have decreasing
        # slopes.
        np.testing.assert_array_equal(estimator.knots_, samples)
        np.testing.assert_allclose(
            np.diff(estimator.log_density_[0]), 3 * np.log(2) * np.array([1, -1]),
            rtol=0, atol=2 * SOLVE_TOL,
        )
        self.assert_unit_mass(estimator)

    def test_rounding_and_support_tolerance_at_both_boundaries(self):
        X = [-0.0002, 0.0002, 0.9998, 1.0002]
        estimator = NLCDensity(V=[1.5, 0.4, 1.5], solver=SOLVER).fit(X)
        self.assertEqual(estimator.V_, [0.4, 1.5])
        np.testing.assert_array_equal(estimator.knots_[[0, -1]], [0, 1])
        half_unit = 0.5 * 10**(-3)
        left = -half_unit - estimator.support_tol
        right = 1.0 + half_unit + estimator.support_tol
        outside = [np.nextafter(left, -np.inf), np.nextafter(right, np.inf)]

        endpoints = estimator.score_samples([-half_unit, 1 + half_unit])
        np.testing.assert_array_equal(
            estimator.score_samples([left, right]), endpoints,
        )
        out_scores = estimator.score_samples(outside)
        self.assertEqual(out_scores.shape, (2, 2))
        self.assertTrue(np.all(np.isneginf(out_scores)))
        self.assert_unit_mass(estimator)

        single = NLCDensity(method="lc", solver=SOLVER).fit(X)
        single_scores = single.score_samples(outside)
        self.assertEqual(single_scores.shape, (2,))
        self.assertTrue(np.all(np.isneginf(single_scores)))

    def test_cross_validation_copies_subintervals_per_gap(self):
        X = np.tile([0.0, 0.5, 1.0], 8)
        options = dict(V=[0.5, 2.0], solver=SOLVER, subintervals_per_gap=3)
        results = cross_validate(NLCDensity(**options), X, cv=3, random_state=9)
        np.testing.assert_array_equal(results["V"], [0.5, 2.0])
        for fold, (train, test) in enumerate(zip(
            results["indices"]["train"], results["indices"]["test"],
        )):
            manual = NLCDensity(**options).fit(X[train])
            mean_scores = np.mean(manual.score_samples(X[test]), axis=1)
            np.testing.assert_allclose(results["test_score"][:, fold], mean_scores)

    def test_parameter_search_refits_are_independent(self):
        template = NLCDensity(V=1.0, round_digits=None, solver=SOLVER)
        template_params = template.get_params()
        X = np.linspace(-1.0, 1.0, 23)
        search_options = dict(cv=3, random_state=0)
        first = ParameterSearchCV(template, V=[0.25], **search_options).fit(X)
        points = np.array([-0.75, 0.0, 0.75])
        first_scores = first.score_samples(points)
        first_best_score = first.best_score_
        first_results = {
            key: values.copy() for key, values in first.cv_results_.items()
        }

        # Shift the second dataset so that overwriting the first fit would
        # make all of its original evaluation points fall outside its support.
        second = ParameterSearchCV(template, V=[2.0], **search_options).fit(X + 10)

        self.assertTrue(np.all(np.isfinite(first_scores)))
        np.testing.assert_array_equal(first.score_samples(points), first_scores)
        self.assertEqual(first.best_V_, 0.25)
        self.assertEqual(first.best_score_, first_best_score)
        self.assertEqual(first.best_estimator_.V_, [0.25])
        self.assertEqual(second.best_estimator_.V_, [2.0])
        self.assertEqual(first.cv_results_.keys(), first_results.keys())
        for key, values in first_results.items():
            np.testing.assert_array_equal(first.cv_results_[key], values)
        self.assertIsNot(first.best_estimator_, second.best_estimator_)
        self.assertIsNot(first.best_estimator_, template)
        self.assertIsNot(second.best_estimator_, template)
        self.assertEqual(template.get_params(), template_params)
        self.assertFalse(getattr(template, "is_fitted_", False))

    def test_failed_parameter_search_retries_preserve_last_success(self):
        template = NLCDensity(round_digits=None, solver=SOLVER)
        search = ParameterSearchCV(template, V=[0.25, 2.0], cv=2, random_state=0)
        # The initial search can score one test point in each fold.
        X = np.array([0.0, 2.0, 1.0, 3.0])
        search.fit(X)
        best_estimator = search.best_estimator_
        best_V = search.best_V_
        best_score = search.best_score_
        results = search.cv_results_
        saved_results = {key: values.copy() for key, values in results.items()}
        points = np.array([0.5, 1.5, 2.5])
        scores = search.score_samples(points)

        original_fit = NLCDensity.fit

        def fail_refit(estimator, samples):
            if len(samples) == len(X):
                raise RuntimeError("Intentional final refit failure.")
            return original_fit(estimator, samples)

        cases = (
            (
                [-5.0, -4.0, 4.0, 5.0],
                contextlib.nullcontext(),
                "All test scores are NaN",
            ),
            (
                2 * X + 10,
                patch.object(NLCDensity, "fit", fail_refit),
                "final refit failure",
            ),
        )
        for retry_data, patch_fit, message in cases:
            with self.subTest(message=message):
                with patch_fit, contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, message):
                        search.fit(retry_data)

                self.assertIs(search.best_estimator_, best_estimator)
                self.assertEqual(search.best_V_, best_V)
                self.assertEqual(search.best_score_, best_score)
                self.assertIs(search.cv_results_, results)
                self.assertEqual(search.cv_results_.keys(), saved_results.keys())
                for key, values in saved_results.items():
                    np.testing.assert_array_equal(search.cv_results_[key], values)
                np.testing.assert_array_equal(search.score_samples(points), scores)

    def test_cross_validation_includes_scores_within_support_tolerance(self):
        model = NLCDensity(method="lc", solver=SOLVER)
        half_unit = 0.5 * 10**(-3)
        left = -half_unit - model.support_tol
        right = 3.0 + half_unit + model.support_tol
        training = [0.0, 1.0, 1.0, 1.0, 3.0]
        X = np.array(training + [left, right, np.nextafter(right, np.inf)])
        scores = _fit_and_evaluate_split(
            model.get_params(), X, np.arange(5), np.arange(5, 8),
            False, 0, 2, [None],
        )
        endpoints = model.fit(training).score_samples([-half_unit, 3 + half_unit])
        np.testing.assert_allclose(scores, [np.mean(endpoints)])

    def test_cross_validation_reports_no_finite_scores(self):
        model = NLCDensity(method="lc", solver=SOLVER)
        X = np.array([0.0, 1.0, 2.0])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            scores = _fit_and_evaluate_split(
                model.get_params(), X, np.array([0, 1]), np.array([2]),
                False, 1, 2, [None],
            )
        np.testing.assert_array_equal(scores, [np.nan])
        self.assertEqual(
            output.getvalue().strip(),
            "In split 2, no test samples have finite log-density scores "
            "under the training fit.",
        )

    def test_cross_validation_reports_training_fold_on_fit_failure(self):
        model = NLCDensity(method="lc", solver=SOLVER)
        X = [0, 0, 0, 0, 0, 1]
        with self.assertRaisesRegex(
            ValueError,
            r"In split 3, fitting the training samples failed\. "
            r"Training data must contain at least two distinct values\.",
        ):
            cross_validate(model, X, cv=3, random_state=1)

    def test_cross_validation_reports_nonfinite_score_inside_support(self):
        model = NLCDensity(method="lc", solver=SOLVER)
        X = np.array([0.0, 1.0, 0.5])
        with patch(
            "nlcden.nlcden._interpolate_log_density",
            return_value=np.array([[-np.inf]]),
        ):
            with self.assertRaises(RuntimeError) as exc:
                _fit_and_evaluate_split(
                    model.get_params(), X, np.array([0, 1]), np.array([2]),
                    False, 1, 2, [None],
                )
        self.assertEqual(
            str(exc.exception),
            "In split 2, scoring the test samples failed. "
            "Some samples within the density support or its boundary "
            "tolerance have nonfinite log-density scores.",
        )

if __name__ == "__main__":
    unittest.main()

"""Regression tests for cross-validation scoring and model selection."""

import contextlib
import io
import unittest
import warnings
from unittest.mock import patch

import cvxpy as cp
import numpy as np
from sklearn.model_selection import KFold

from nlcden import NLCDensity, ParameterSearchCV, cross_validate
from nlcden.cross_validation import _fit_and_evaluate_split


INSTALLED_SOLVERS = set(cp.installed_solvers())
SOLVER = next(
    (name for name in (cp.CLARABEL, cp.SCS) if name in INSTALLED_SOLVERS),
    None,
)


@unittest.skipIf(SOLVER is None, "CLARABEL or SCS is required")
class CrossValidationTests(unittest.TestCase):
    def test_fold_scores_match_manual_fits_for_each_method(self):
        X = np.r_[np.linspace(-1.6, 1.7, 17), -2.9, 3.1, -0.4, -0.4, 0.3]
        budgets = [0.75, 0.25, 0.75]
        cv_options = dict(cv=3, random_state=17)
        splitter = KFold(n_splits=3, shuffle=True, random_state=17)
        folds = list(splitter.split(X))

        for method in ("lc", "nlc", "tv"):
            with self.subTest(method=method):
                options = dict(
                    method=method, V=budgets, solver=SOLVER, round_digits=None,
                    subintervals_per_gap=3, warm_start=False,
                )
                template = NLCDensity(**options)
                results = cross_validate(template, X, **cv_options)
                if method == "lc":
                    self.assertNotIn("V", results)
                    self.assertEqual(results["test_score"].shape, (3,))
                else:
                    np.testing.assert_array_equal(results["V"], [0.25, 0.75])
                    self.assertEqual(results["test_score"].shape, (2, 3))

                excluded = 0
                for fold, (train, test) in enumerate(folds):
                    train_X, test_X = X[train], X[test]
                    actual = np.atleast_2d(results["test_score"])[:, fold]
                    np.testing.assert_array_equal(
                        results["indices"]["train"][fold], train
                    )
                    np.testing.assert_array_equal(
                        results["indices"]["test"][fold], test
                    )
                    fitted = NLCDensity(**options).fit(train_X)
                    # Identify the scoring interval independently of the
                    # finite-score mask used by cross_validate.
                    retained = (
                        (test_X >= train_X.min() - fitted.support_tol)
                        & (test_X <= train_X.max() + fitted.support_tol)
                    )
                    excluded += np.count_nonzero(~retained)
                    expected = np.atleast_2d(
                        fitted.score_samples(test_X[retained])
                    ).mean(axis=1)
                    np.testing.assert_allclose(
                        actual, expected, rtol=0, atol=1e-9
                    )

                self.assertGreater(excluded, 0)
                self.assertFalse(getattr(template, "is_fitted_", False))

                if method == "tv":
                    parallel = cross_validate(
                        template, X, n_jobs=2, **cv_options
                    )
                    np.testing.assert_array_equal(
                        parallel["V"], results["V"]
                    )
                    np.testing.assert_allclose(
                        parallel["test_score"], results["test_score"],
                        rtol=0, atol=1e-9,
                    )

    def test_parameter_search_rejects_invalid_estimator(self):
        search = ParameterSearchCV(None, V=1.0)
        with self.assertRaisesRegex(
            TypeError,
            r"Invalid estimator: None\. Must be a NLCDensity object\.",
        ):
            search.fit([0.0, 1.0])

    def test_verbose_fit_count_with_numpy_integer_cv(self):
        X = np.linspace(0, 1, 6)
        budgets = np.linspace(0.5, 2, 30)
        scores = np.zeros((budgets.size, 5))
        template = NLCDensity(method="tv", round_digits=None, solver=SOLVER)
        search = ParameterSearchCV(
            template, V=budgets, cv=np.int8(5), verbose=True
        )
        with patch(
            "nlcden.cross_validation.cross_validate",
            return_value={"V": budgets, "test_score": scores},
        ), contextlib.redirect_stdout(io.StringIO()) as output:
            search.fit(X)

        self.assertIn(
            "Evaluating 30 candidates across 5 splits, totalling 150 fits",
            output.getvalue(),
        )

    def test_fold_mean_handles_extreme_finite_scores(self):
        largest = np.finfo(np.float64).max
        X = np.array([0.0, 1.0, 0.25, 0.75, 2.0])
        budgets = [0.25, 0.5, 1.0]
        model = NLCDensity(method="tv", V=budgets)
        log_scores = np.array([[-largest, -largest, -np.inf], [0, 2, -np.inf]])
        with (
            patch.object(NLCDensity, "fit"),
            patch.object(NLCDensity, "score_samples", return_value=log_scores),
        ):
            scores = _fit_and_evaluate_split(
                model.get_params(), X, np.arange(2), np.arange(2, 5),
                False, 0, 2, budgets,
            )
        np.testing.assert_array_equal(scores, [-largest, 1.0, np.nan])

    def test_verbose_fold_lines_are_aligned(self):
        X = np.array([0.0, 1.0, 0.5])
        budgets = [1.2345678901234567e-100, 0.0003, 0.0007, 1.0]
        log_scores = np.array([
            [-np.finfo(np.float64).max], [0.0], [-0.25], [1.0],
        ])
        model = NLCDensity(method="tv", V=budgets)
        with (
            patch.object(NLCDensity, "fit"),
            patch.object(NLCDensity, "score_samples", return_value=log_scores),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            for split_idx in (0, 9):
                _fit_and_evaluate_split(
                    model.get_params(), X, np.arange(2), np.array([2]),
                    True, split_idx, 10, budgets,
                )

        lines = output.getvalue().splitlines()
        lines_per_fold = len(budgets) + 1
        self.assertEqual(len(lines), 2 * lines_per_fold)
        self.assertTrue(all(
            line.startswith("[CV  1/10] ") for line in lines[:lines_per_fold]
        ))
        self.assertTrue(all(
            line.startswith("[CV 10/10] ") for line in lines[lines_per_fold:]
        ))
        self.assertEqual(len({len(line) for line in lines}), 1)

        end_lines = [line for line in lines if "V = " in line]
        budget_labels = [
            line.split("V = ")[1].split(",")[0] for line in end_lines
        ]
        self.assertEqual(
            [label.strip() for label in budget_labels],
            [repr(V) for V in budgets] * 2,
        )
        self.assertEqual(len({len(label) for label in budget_labels}), 1)
        self.assertEqual(
            len({line.index("avg log-likelihood") for line in end_lines}), 1
        )
        self.assertIn("-1.7977e+308", end_lines[0])

    def test_parameter_search_reports_no_scoreable_folds_without_warning(self):
        X = [-5.0, -4.0, 4.0, 5.0]
        template = NLCDensity(method="tv", round_digits=None, solver=SOLVER)
        for budgets in (0.25, [0.25, 2.0]):
            with self.subTest(budgets=budgets):
                search = ParameterSearchCV(
                    template, V=budgets, cv=2, random_state=0
                )
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    warnings.catch_warnings(),
                ):
                    warnings.simplefilter("error", RuntimeWarning)
                    with self.assertRaisesRegex(
                        RuntimeError, "All test scores are NaN"
                    ):
                        search.fit(X)

    def test_parameter_search_averages_extreme_scores_and_breaks_ties(self):
        X = np.linspace(0, 1, 6)
        budgets = np.array([0.5, 1.0, 2.0, 3.0])
        scores = np.array([
            [-1.5e308, -1.5e308],
            [-1e308, -1e308],
            [-1e308, -1e308],
            [np.inf, np.inf],
        ])
        template = NLCDensity(method="tv", round_digits=None, solver=SOLVER)
        search = ParameterSearchCV(template, V=budgets, cv=2)
        with patch(
            "nlcden.cross_validation.cross_validate",
            return_value={"V": budgets, "test_score": scores},
        ):
            search.fit(X)

        np.testing.assert_array_equal(
            search.cv_results_["mean_test_score"], [-1.5e308, -1e308, -1e308, np.nan]
        )
        self.assertEqual(search.best_V_, 1.0)
        self.assertEqual(search.best_score_, -1e308)

    def test_parameter_search_requires_scores_on_every_retained_fold(self):
        X = np.array([-2.0, -1.0, -0.25, 0.0, 0.5, 1.0, 2.0])
        budgets = np.array([0.15, 0.4, 1.2])
        # The middle fold has no scoreable test samples. The largest
        # budget scores well once but failed on another retained fold.
        scores = np.array([
            [0.6, np.nan, 1.2],
            [1.6, np.nan, 0.9],
            [100.0, np.nan, np.nan],
        ])
        template = NLCDensity(method="tv", round_digits=None, solver=SOLVER)
        search = ParameterSearchCV(template, V=budgets, cv=3, random_state=0)
        with patch(
            "nlcden.cross_validation.cross_validate",
            return_value={"V": budgets, "test_score": scores},
        ):
            search.fit(X)

        self.assertEqual(search.best_V_, 0.4)
        self.assertAlmostEqual(search.best_score_, 1.25)
        np.testing.assert_allclose(
            search.cv_results_["mean_test_score"], [0.9, 1.25, np.nan]
        )
        for fold in range(3):
            np.testing.assert_array_equal(
                search.cv_results_[f"split{fold}_test_score"], scores[:, fold]
            )
        self.assertEqual(search.best_estimator_.V_, [0.4])
        independent_fit = NLCDensity(
            method="tv", V=0.4, round_digits=None, solver=SOLVER
        ).fit(X)
        np.testing.assert_allclose(
            search.score_samples(X), independent_fit.score_samples(X),
            rtol=0, atol=1e-9,
        )


if __name__ == "__main__":
    unittest.main()

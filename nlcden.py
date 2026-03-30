import numpy as np
import cvxpy as cp
import numbers
from typing import Self, Optional, Union, Sequence
from numpy.typing import ArrayLike
from .optimization_solver import solve_cvx_problem

class NLCDensity:
    """
    Parameters
    ----------
    method : {"nlc", "lc", "tv"}, default="nlc"
        Method used for density estimation.

        - "nlc": nearly log-concave density estimation.
        - "lc": log-concave density estimation.
        - "tv": density estimation by total variation regularization
                (Koenker and Mizera (2007)).

    V : float, sequence of floats, default=1.0
        Upper bound(s) on the deviation from log-concavity. Ignored
        when ``method == "lc"``.

    round_digits : int or None, default=3
        Number of decimal digits to which the training samples are
        rounded before fitting the estimator. If ``None``, no rounding
        is performed.

    solver : str, sequence of str, or None, default=None
        Solver(s) used for the CVXPY optimization. If a sequence is
        given, solvers are tried in order until one succeeds. If
        ``None``, a default list is used (``MOSEK -> CLARABEL -> SCS``
        if ``MOSEK`` is available, otherwise ``CLARABEL -> SCS``).

    warm_start : bool, default=True
        Whether to warm-start repeated solves of the CVXPY optimization
        problem. Used only when ``method in ("nlc", "tv")`` and multiple
        values of ``V`` are supplied.

    verbose : bool, default=False
        Whether to print optimization progress messages during fitting.

    integral_tol : float, default=1e-4
        Numerical tolerance used when evaluating the integral of the
        fitted density for renormalization. If the difference between
        consecutive log-density values is smaller than ``integral_tol``,
        the function ``(exp(x) - 1) / x`` is evaluated using a Taylor
        expansion to avoid division by a very small number.

    support_tol : float, default=1e-10
        Extra margin added to the support of the fitted density when
        evaluating in ``score_samples``. The support is extended by this
        amount beyond the knot range (and beyond the rounding half-unit)
        so that boundary points are evaluated in a numerically stable
        way.

    Attributes
    ----------
    is_fitted_ : bool
        Whether the estimator has been fitted.

    knots_ : ndarray
        Knot locations of the piecewise linear log-density estimator.
        Array of shape ``(2 * n_unique_samples - 1,)`` when
        ``method in ("nlc", "tv")``, or ``(n_unique_samples,)`` when
        ``method == "lc"``, where ``n_unique_samples`` is the number of
        unique samples in the training data.

    log_density_ : ndarray
        Optimal log-density values at the knots. When
        ``method == "lc"``, the array has shape ``(1, knots.size)``.
        When ``method in ("nlc", "tv")``, the array has shape
        ``(n_successful_V, knots.size)``, where ``n_successful_V`` is
        the number of values of ``V`` for which the optimization
        problems are solved successfully. The rows correspond to the
        successful values of ``V`` in ascending order. Values of ``V``
        larger than the first value for which optimization fails are not
        tried.

    V_ : list of floats or None
        When ``method in ("nlc", "tv")``, this attribute contains the
        values of ``V`` for which the optimization problems are solved
        successfully, in ascending order. The entries correspond
        one-to-one to the rows of ``log_density_``. When
        ``method == "lc"``, this attribute is ``None``.
    """

    def __init__(
        self, method: str = "nlc", V: Union[float, Sequence[float]] = 1.0,
        round_digits: Optional[int] = 3,
        solver: Optional[Union[str, Sequence[str]]] = None,
        warm_start: bool = True, verbose: bool = False,
        integral_tol: float = 1e-4, support_tol: float = 1e-10
    ) -> None:
        self.method = method
        self.V = V
        self.round_digits = round_digits
        self.solver = solver
        self.warm_start = warm_start
        self.verbose = verbose
        self.integral_tol = integral_tol
        self.support_tol = support_tol

        self._validate_params()

    def get_params(self) -> dict:
        """Get parameters of the density estimator.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        return {
            "method": self.method,
            "V": self.V,
            "round_digits": self.round_digits,
            "solver": self.solver,
            "warm_start": self.warm_start,
            "verbose": self.verbose,
            "integral_tol": self.integral_tol,
            "support_tol": self.support_tol,
        }

    def set_params(self, **params) -> Self:
        """Set parameters of the density estimator.

        Parameters
        ----------
        **params : dict
            Estimator parameters to be set.

        Returns
        -------
        self : NLCDensity
            Returns self.
        """
        if not params:
            return self

        valid_params = self.get_params()
        for key, value in params.items():
            if key not in valid_params:
                raise ValueError(
                    f"Invalid parameter: {key!r}. Valid parameters are "
                    f"{sorted(valid_params.keys())}."
                )
            
            setattr(self, key, value)

        self._validate_params()
        return self

    def _validate_params(self) -> None:
        """Validate types and values of parameters."""
        if self.method not in ("nlc", "lc", "tv"):
            raise ValueError(
                f"Invalid method: {self.method!r}. Must be either 'nlc', "
                "'lc', or 'tv'."
            )
        if self.method in ("nlc", "tv"):
            if isinstance(self.V, numbers.Real):
                if not np.isfinite(self.V) or self.V <= 0:
                    raise ValueError(
                        f"Invalid V: {self.V!r}. Must be a positive finite "
                        "real number when method = 'nlc' or 'tv'."
                    )
            else:
                try:
                    V_array = np.asarray(self.V, dtype=np.float64)
                except (TypeError, ValueError) as exc:
                    raise TypeError(
                        "V must be a positive finite real number or a "
                        "non-empty sequence of positive finite real numbers "
                        "when method = 'nlc' or 'tv'."
                    ) from exc

                if V_array.ndim != 1 or V_array.size == 0:
                    raise ValueError(
                        "V must be a positive finite real number or a "
                        "non-empty one-dimensional sequence of positive "
                        "finite real numbers when method = 'nlc' or 'tv'."
                    )

                if not np.all(np.isfinite(V_array)) or np.any(V_array <= 0):
                    raise ValueError(
                        "All values in V must be positive and finite when "
                        "method = 'nlc' or 'tv'."
                    )

        if self.round_digits is not None:
            if not isinstance(self.round_digits, numbers.Integral):
                raise TypeError(
                    f"Invalid round_digits: {self.round_digits!r}. Must be an "
                    "integer or None."
                )

        if self.solver is not None:
            installed_solvers = set(cp.installed_solvers())
            if isinstance(self.solver, str):
                if self.solver not in installed_solvers:
                    raise ValueError(
                        f"Invalid solver: {self.solver!r}. Must be one of "
                        f"{sorted(installed_solvers)}."
                    )
            else:
                try:
                    solver_list = list(self.solver)
                except TypeError as exc:
                    raise TypeError(
                        "solver must be a string, a non-empty sequence of "
                        "strings, or None."
                    ) from exc

                if len(solver_list) == 0:
                    raise ValueError(
                        "solver must be a string, a non-empty sequence of "
                        "strings, or None."
                    )
                if not all(isinstance(s, str) for s in solver_list):
                    raise TypeError(
                        "All entries in solver must be strings."
                    )

                invalid_solvers = [
                    s for s in solver_list if s not in installed_solvers
                ]
                if invalid_solvers:
                    raise ValueError(
                        f"Invalid solvers: {invalid_solvers!r}. Must be "
                        f"chosen from {sorted(installed_solvers)}."
                    )

        if not isinstance(self.warm_start, bool):
            raise TypeError(
                f"Invalid warm_start: {self.warm_start!r}. Must be a boolean."
            )

        if not isinstance(self.verbose, bool):
            raise TypeError(
                f"Invalid verbose: {self.verbose!r}. Must be a boolean."
            )

        if (not isinstance(self.integral_tol, numbers.Real)
            or not np.isfinite(self.integral_tol)):
            raise TypeError(
                f"Invalid integral_tol: {self.integral_tol!r}. Must be a "
                "finite real number."
            )
        if self.integral_tol <= 0:
            raise ValueError(
                f"Invalid integral_tol: {self.integral_tol!r}. Must be "
                "positive."
            )

        if (not isinstance(self.support_tol, numbers.Real)
            or not np.isfinite(self.support_tol)):
            raise TypeError(
                f"Invalid support_tol: {self.support_tol!r}. Must be a finite "
                "real number."
            )
        if self.support_tol <= 0:
            raise ValueError(
                f"Invalid support_tol: {self.support_tol!r}. Must be positive."
            )

    def fit(self, X: ArrayLike) -> Self:
        """Fit the density estimator to one-dimensional training data.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            One-dimensional array of training samples.

        Returns
        -------
        self : NLCDensity
            Returns self.
        """
        X = np.asarray(X, dtype=np.float64).ravel()
        n_samples = X.size

        if not np.all(np.isfinite(X)):
            raise ValueError(
                "Training data must contain only finite values."
            )

        # Round the training samples to the specified number of decimal
        # digits
        if self.round_digits is not None:
            X = np.round(X, decimals=self.round_digits)

        # Extract unique samples and compute their relative frequencies
        # (np.unique returns a sorted array)
        X_unique, counts = np.unique(X, return_counts=True)
        sample_freqs = counts / n_samples
        n_unique_samples = X_unique.size

        if n_unique_samples < 2:
            raise ValueError(
                "Training data must contain at least two distinct values."
            )

        # Solve the maximum-likelihood estimation problems using CVXPY
        knots, opt_log_density, successful_V = solve_cvx_problem(
            X_unique, sample_freqs, self.method, self.V, self.solver,
            self.warm_start, self.verbose
        )

        opt_log_density_diff = np.diff(opt_log_density, axis=1)

        # Compute more accurate integrals of the fitted densities and
        # renormalize them. This amounts to computing
        #     np.diff(knots) * np.exp(opt_log_density[:, :-1])
        #     * (((exp(x) - 1) / x) evaluated at each log-density
        #        difference)
        # The function x -> (exp(x) - 1) / x is evaluated directly
        # unless x is very close to zero. When x is close to zero, a
        # Taylor expansion is used instead to avoid division by a very
        # small number.
        is_almost_zero = (
            np.abs(opt_log_density_diff) < self.integral_tol
        )  # mask for near-zero log-density differences

        expm1_over_log_diff = np.empty_like(opt_log_density_diff)
        expm1_over_log_diff[~is_almost_zero] = (
            np.expm1(opt_log_density_diff[~is_almost_zero])
            / opt_log_density_diff[~is_almost_zero]
        )

        expm1_over_log_diff[is_almost_zero] = (
            1.0 + opt_log_density_diff[is_almost_zero] / 2.0
            + opt_log_density_diff[is_almost_zero]**2 / 6.0
        )

        # Renormalize the fitted log-densities so that the estimated
        # densities integrate to one
        accurate_density_integral = np.sum(
            np.diff(knots) * np.exp(opt_log_density[:, :-1])
            * expm1_over_log_diff,
            axis=1, keepdims=True
        )

        self.log_density_ = (
            opt_log_density - np.log(accurate_density_integral)
        )
        self.V_ = successful_V
        self.knots_ = knots
        self.is_fitted_ = True

        return self

    def score_samples(self, X: ArrayLike) -> np.ndarray:
        """Evaluate the fitted log-densities at given data points.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            Points at which the log-densities are evaluated.

        Returns
        -------
        log_density : ndarray
            Log-densities evaluated at the given data points. When
            ``method == "lc"``, the array has shape ``(n_samples,)``.
            When ``method in ("nlc", "tv")``, the array has shape
            ``(n_samples,)`` if a single density is fitted, and
            ``(n_successful_V, n_samples)`` if multiple densities are
            fitted, where ``n_successful_V`` is the number of values of
            ``V`` for which the density estimators are fitted
            successfully. The rows correspond to the successful values
            of ``V`` in ascending order. The support of the fitted
            densities is the training sample range extended by the half
            unit of rounding and ``support_tol`` on both sides. Points
            outside this support are assigned ``-np.inf``.
        """
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError(
                "Estimator is not fitted yet. "
                "Call 'fit' before using this method."
            )

        X = np.asarray(X, dtype=np.float64).ravel()

        if not np.all(np.isfinite(X)):
            raise ValueError("Data must contain only finite values.")

        if self.round_digits is not None:
            half_unit = 0.5 * 10**(-self.round_digits)
        else:
            half_unit = 0.0

        # Extend the support of the density estimators to reflect
        # rounding and numerical tolerance
        knots = np.hstack((
            [self.knots_[0] - half_unit - self.support_tol],
            self.knots_,
            [self.knots_[-1] + half_unit + self.support_tol]
        ))

        log_density_at_knots = np.hstack((
            self.log_density_[:, [0]],
            self.log_density_,
            self.log_density_[:, [-1]]
        ))

        log_density_at_X = np.full(
            (self.log_density_.shape[0], X.size), -np.inf,
            dtype=np.float64
        )

        # Identify the data points that lie within the extended support
        is_in_support = (X >= knots[0]) & (X < knots[-1])
        X_in_support = X[is_in_support]

        if X_in_support.size == 0:
            return log_density_at_X

        # Find the indices of the intervals containing each data point
        interval_idx = np.searchsorted(knots, X_in_support, side="right") - 1

        # Linearly interpolate the log-densities at the data points
        log_density_at_X[:, is_in_support] = (
            log_density_at_knots[:, interval_idx]
            + (X_in_support - knots[interval_idx])
            / (knots[interval_idx + 1] - knots[interval_idx])
            * (log_density_at_knots[:, interval_idx + 1]
               - log_density_at_knots[:, interval_idx])
        )

        return (
            log_density_at_X if log_density_at_X.shape[0] > 1
            else log_density_at_X[0, :]
        )

    def score(self, X: ArrayLike) -> Union[float, np.ndarray]:
        """Compute the log-likelihood of the given data.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            Samples on which the log-likelihood is computed.

        Returns
        -------
        log_likelihood : float or ndarray
            Log-likelihoods of the data under the fitted densities. When
            ``method == "lc"``, a scalar is returned. When
            ``method in ("nlc", "tv")``, a scalar is returned if a
            single density is fitted, and an array of shape
            ``(n_successful_V,)`` is returned if multiple densities are
            fitted, where ``n_successful_V`` is the number of values of
            ``V`` for which the density estimators are fitted
            successfully. The entries correspond to the successful
            values of ``V`` in ascending order.
        """
        log_density = self.score_samples(X)

        return (
            float(np.sum(log_density)) if log_density.ndim == 1
            else np.sum(log_density, axis=1)
        )
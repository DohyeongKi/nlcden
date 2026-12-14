import numbers
import warnings
from collections.abc import Iterator
from typing import Optional, Self, Sequence, Union

import cvxpy as cp
import numpy as np
from numpy.typing import ArrayLike

from .optimization_solver import _VARIATION_BUDGET_RTOL, solve_cvx_problem

# Log-concavity requires zero upward log-slope variation. Warn when
# the fitted density's variation in unit-interval coordinates exceeds
# this absolute tolerance after accounting for roundoff in neighboring
# slopes.
_LC_VARIATION_ATOL = 1e-3


class NLCDensity:
    """
    Parameters
    ----------
    method : {"nlc", "lc", "tv"}, default="nlc"
        Method used for density estimation.

        - ``"nlc"`` selects nearly log-concave density estimation (NLC).
        - ``"lc"`` selects log-concave density estimation (LC).
        - ``"tv"`` selects density estimation by total variation (TV)
          regularization (Koenker and Mizera, 2007).

    V : float, sequence of floats, default=1.0
        For NLC, positive upper bound(s) on upward log-slope variation.
        For TV, positive upper bound(s) on total log-slope variation.
        For LC, upward variation is zero and ``V`` is ignored.

    round_digits : int or None, default=3
        Number of decimal places to which training samples are rounded
        before fitting. After fitting, the log-density is extrapolated
        linearly by half a rounding unit on each side of the fitted
        support. The density is then normalized over the extended
        support. If ``None``, no rounding is performed.

    subintervals_per_gap : int, default=2
        Number of equal-length trapezoidal panels per gap between
        consecutive distinct training sample values in sorted order.
        Must be a positive integer. For TV, the panel boundaries also
        form the knot grid at which the log-density slope can vary.

    solver : str, sequence of str, or None, default=None
        Solver(s) used for the CVXPY optimization. Solvers are tried in
        order until an optimal result passes validation. If ``None``,
        the order is ``MOSEK -> CLARABEL -> SCS`` if ``MOSEK`` is
        available, otherwise ``CLARABEL -> SCS``.

    warm_start : bool, default=True
        Whether to warm-start repeated solves of the CVXPY optimization
        problem. Applies to NLC and TV when multiple values of ``V`` are
        supplied.

    verbose : bool, default=False
        Whether to print optimization progress messages during fitting.

    integral_tol : float, default=1e-4
        Threshold for using a Taylor expansion during normalization. The
        density is integrated separately over each interval where the
        log-density is linear. If the absolute difference ``d`` between
        the endpoint log-density values is less than
        ``min(integral_tol, 1e-4)``, the factor ``(1 - exp(-d)) / d`` is
        evaluated using a Taylor expansion. Otherwise, it is evaluated
        using ``expm1``.

    support_tol : float, default=1e-10
        Absolute tolerance for comparisons at the endpoints of the
        density support. In ``score_samples``, a sample outside the
        support by at most ``support_tol`` is scored at the nearest
        endpoint. Samples farther outside receive ``-np.inf``.

    Attributes
    ----------
    is_fitted_ : bool
        Available after the first successful call to ``fit()``, when it
        is set to ``True``.

    knots_ : ndarray
        Sorted knot locations of the fitted piecewise linear
        log-densities. For NLC, this is the union of the distinct
        training sample values and attained knots across successful
        fits. For TV, it coincides with the trapezoidal panel
        boundaries. For LC, it contains the distinct training sample
        values. The rounding extensions may lie outside this knot grid.

    log_density_ : ndarray
        Normalized log-density values at the fitted knots. For LC, the
        array has shape ``(1, knots_.size)``. For NLC and TV, the array
        has shape ``(n_successful_V, knots_.size)``, where
        ``n_successful_V`` is the number of values of ``V`` for which
        the optimization problems are solved successfully. The rows
        correspond to the successful values of ``V`` in increasing
        order. Values of ``V`` larger than the first value for which
        optimization fails are not tried.

    V_ : list of floats or None
        For NLC and TV, this attribute contains the values of ``V`` for
        which the optimization problems are solved successfully, in
        increasing order. The entries correspond one-to-one to the rows
        of ``log_density_``. For LC, this attribute is ``None``.
    """

    def __init__(
        self, method: str = "nlc", V: Union[float, Sequence[float]] = 1.0,
        *, round_digits: Optional[int] = 3, subintervals_per_gap: int = 2,
        solver: Optional[Union[str, Sequence[str]]] = None,
        warm_start: bool = True, verbose: bool = False,
        integral_tol: float = 1e-4, support_tol: float = 1e-10
    ) -> None:
        self.method = method
        self.V = V
        self.round_digits = round_digits
        self.subintervals_per_gap = subintervals_per_gap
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
            "subintervals_per_gap": self.subintervals_per_gap,
            "solver": self.solver,
            "warm_start": self.warm_start,
            "verbose": self.verbose,
            "integral_tol": self.integral_tol,
            "support_tol": self.support_tol,
        }

    def set_params(self, **params) -> Self:
        """Set parameters of the density estimator.

        If validation fails, the previous parameter values are restored.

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

        original_params = self.get_params()
        for key in params:
            if key not in original_params:
                raise ValueError(
                    f"Invalid parameter: {key!r}. Valid parameters are "
                    f"{sorted(original_params.keys())}."
                )

        try:
            for key, value in params.items():
                setattr(self, key, value)
            self._validate_params()
        except Exception:
            for key in params:
                setattr(self, key, original_params[key])
            raise

        return self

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

        Warns
        -----
        RuntimeWarning
            If the fitted density's log-slope variation is nonfinite or
            exceeds the diagnostic threshold. For NLC and TV, warn when
            the measured variation exceeds ``V`` by more than
            ``_VARIATION_BUDGET_RTOL * V``. For LC, warn when upward
            log-slope variation exceeds ``_LC_VARIATION_ATOL`` in
            unit-interval coordinates, after allowing for roundoff in
            neighboring slopes.

            If floating-point rounding shifts an NLC interior knot or TV
            panel boundary by more than ``_KNOT_FRACTION_TOL`` times the
            width of its sample gap. The constant is defined in
            ``optimization_solver``.

            For NLC, if the solver returns a negative atom mass for an
            interior knot.
        """
        self._validate_params()
        X = np.asarray(X, dtype=np.float64).ravel()
        n_samples = X.size
        if not np.all(np.isfinite(X)):
            raise ValueError(
                "Training data must contain only finite values."
            )

        # Round the training samples to the specified number of decimal
        # digits
        if self.round_digits is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                X = np.round(X, decimals=self.round_digits)
            if not np.all(np.isfinite(X)):
                raise ValueError("Rounding produced nonfinite training data.")

        # Extract unique samples and compute their relative frequencies
        # (np.unique returns a sorted array)
        X_unique, counts = np.unique(X, return_counts=True)
        if X_unique.size < 2:
            raise ValueError(
                "Training data must contain at least two distinct values."
            )
        sample_freqs = counts / n_samples

        # Solve the maximum-likelihood estimation problems using CVXPY
        fits, successful_V = solve_cvx_problem(
            X_unique, sample_freqs, self.method, self.V,
            subintervals_per_gap=self.subintervals_per_gap,
            solver=self.solver, warm_start=self.warm_start, verbose=self.verbose
        )

        knots = fits[0][0]
        if self.method == "nlc" and len(fits) > 1:
            fits_knots = [fit_knots for fit_knots, _ in fits]
            knots = np.unique(np.concatenate(fits_knots))

        half_unit = self._rounding_half_unit()
        with np.errstate(over="ignore"):
            left, right = knots[[0, -1]] + [-half_unit, half_unit]
        if not np.isfinite(left) or not np.isfinite(right):
            raise RuntimeError("The extended density support is not finite.")

        # Add only boundaries that are distinct in floating point
        left_extension = np.array([left]) if left < knots[0] else np.empty(0)
        right_extension = np.array([right]) if right > knots[-1] else np.empty(0)
        evaluation_knots = np.concatenate((
            left_extension, knots, right_extension
        ))
        fit_slice = slice(
            left_extension.size, left_extension.size + knots.size
        )

        # Extrapolate and normalize on each fit's own knots, then
        # evaluate on the shared grid. Its extra knots only subdivide
        # affine segments.
        log_density_rows = []
        for fit_knots, log_heights in fits:
            integration_knots = np.concatenate((
                left_extension, fit_knots, right_extension
            ))
            integration_log_heights = np.concatenate((
                _extrapolate_log_density(
                    left_extension, fit_knots[:2], log_heights[:2]
                ),
                log_heights,
                _extrapolate_log_density(
                    right_extension, fit_knots[[-1, -2]], log_heights[[-1, -2]]
                ),
            ))
            log_density = self._normalize_log_density(
                integration_knots, integration_log_heights
            )
            if not np.array_equal(knots, fit_knots):
                log_density = _interpolate_log_density(
                    evaluation_knots, integration_knots, log_density
                )
            log_density_rows.append(log_density)

        evaluation_log_density = np.stack(log_density_rows)
        self._warn_if_variation_exceeds_bound(
            evaluation_knots, evaluation_log_density, successful_V,
            X_unique[-1] - X_unique[0]
        )
        self._evaluation_grid = evaluation_knots, evaluation_log_density
        self.log_density_ = evaluation_log_density[:, fit_slice]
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
            Log-densities evaluated at the given data points. For LC,
            the array has shape ``(n_samples,)``. For NLC and TV, the
            array has shape ``(n_samples,)`` if a single density is
            fitted, and ``(n_successful_V, n_samples)`` if multiple
            densities are fitted, where ``n_successful_V`` is the number
            of values of ``V`` for which the density estimators are
            fitted successfully. The rows correspond to the successful
            values of ``V`` in increasing order. The log-density is
            extrapolated linearly over the rounding extensions and
            normalized over the resulting support. Points outside the
            support by at most ``support_tol`` are scored at the nearest
            endpoint. Points farther outside receive ``-np.inf``. A
            nonfinite score at a point evaluated on the support raises
            ``RuntimeError``.
        """
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError(
                "Estimator is not fitted yet. "
                "Call 'fit' before using this method."
            )

        X = np.asarray(X, dtype=np.float64).ravel()
        if not np.all(np.isfinite(X)):
            raise ValueError("Data must contain only finite values.")

        log_density_at_X = np.full(
            (self.log_density_.shape[0], X.size), -np.inf,
            dtype=np.float64
        )

        # Fitted objects saved before rounding-aware normalization have
        # only the fitted grid and use its endpoints for padded scores
        knots, log_density = getattr(
            self, "_evaluation_grid", (self.knots_, self.log_density_)
        )
        is_scored = self._is_in_support_with_tolerance(X)
        X_eval = np.clip(X[is_scored], knots[0], knots[-1])
        scores = _interpolate_log_density(X_eval, knots, log_density)
        if not np.all(np.isfinite(scores)):
            raise RuntimeError(
                "Some samples within the density support or its boundary "
                "tolerance have nonfinite log-density scores."
            )
        log_density_at_X[:, is_scored] = scores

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
            Log-likelihoods of the data under the fitted densities. For
            LC, the result is a scalar. For NLC and TV, the result is a
            scalar if a single density is fitted. For multiple fitted
            densities, the array has shape ``(n_successful_V,)``, where
            ``n_successful_V`` is the number of values of ``V`` for
            which the density estimators are fitted successfully. The
            entries correspond to the successful values of ``V`` in
            increasing order.
        """
        log_density = self.score_samples(X)

        return (
            float(np.sum(log_density)) if log_density.ndim == 1
            else np.sum(log_density, axis=1)
        )

    def _validate_params(self) -> None:
        """Validate types and values of parameters."""
        if (not isinstance(self.method, str)
            or self.method not in ("nlc", "lc", "tv")):
            raise ValueError(
                f"Invalid method: {self.method!r}. Must be a string equal "
                "to 'nlc', 'lc', or 'tv'."
            )
        if self.method in ("nlc", "tv"):
            if isinstance(self.V, numbers.Real):
                if not np.isfinite(self.V) or self.V <= 0:
                    raise ValueError(
                        f"Invalid V: {self.V!r}. Must be a positive finite "
                        "real number for NLC and TV."
                    )
            else:
                try:
                    V_array = np.asarray(self.V, dtype=np.float64)
                except (TypeError, ValueError) as exc:
                    raise TypeError(
                        "V must be a positive finite real number or a "
                        "non-empty sequence of positive finite real numbers "
                        "for NLC and TV."
                    ) from exc

                if V_array.ndim != 1 or V_array.size == 0:
                    raise ValueError(
                        "V must be a positive finite real number or a "
                        "non-empty one-dimensional sequence of positive "
                        "finite real numbers for NLC and TV."
                    )

                if not np.all(np.isfinite(V_array)) or np.any(V_array <= 0):
                    raise ValueError(
                        "All values in V must be positive and finite for "
                        "NLC and TV."
                    )

        if self.round_digits is not None:
            if not isinstance(self.round_digits, numbers.Integral):
                raise TypeError(
                    f"Invalid round_digits: {self.round_digits!r}. Must be an "
                    "integer or None."
                )

        if (isinstance(self.subintervals_per_gap, bool)
            or not isinstance(self.subintervals_per_gap, numbers.Integral)
            or self.subintervals_per_gap < 1):
            raise ValueError(
                f"Invalid subintervals_per_gap: {self.subintervals_per_gap!r}. "
                "Must be a positive integer."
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
                if isinstance(self.solver, Iterator):
                    raise TypeError(
                        "solver is an iterator. Pass a reusable sequence of "
                        "solver names, such as a list or tuple."
                    )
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

    def _rounding_half_unit(self) -> float:
        return (
            0.0 if self.round_digits is None
            else 0.5 * 10.0**(-int(self.round_digits))
        )

    def _normalize_log_density(
        self, knots: np.ndarray, log_heights: np.ndarray
    ) -> np.ndarray:
        """Normalize a piecewise affine log-density on its knot range."""
        with np.errstate(over="ignore", invalid="ignore"):
            widths = np.diff(knots)
            shifted = log_heights - np.max(log_heights)
            d = np.abs(np.diff(log_heights))

        if (not np.all(np.isfinite(widths)) or np.any(widths <= 0)
            or not np.all(np.isfinite(shifted)) or not np.all(np.isfinite(d))):
            raise RuntimeError("Cannot integrate the fitted log-density.")

        # For d = |s - r|, the segment integral is its width times
        # exp(max(r, s)) * (1 - exp(-d)) / d. Taking the larger endpoint
        # first avoids a product of an underflow and an overflow.
        near_zero = (d < min(self.integral_tol, 1e-4))
        log_ratio = np.empty_like(d)
        small_d = d[near_zero]
        log_ratio[near_zero] = np.log1p(-small_d / 2.0 + small_d**2 / 6.0)
        other_d = d[~near_zero]
        log_ratio[~near_zero] = np.log(-np.expm1(-other_d) / other_d)
        log_mass = np.logaddexp.reduce(
            np.log(widths) + np.maximum(shifted[:-1], shifted[1:]) + log_ratio
        )
        normalized = shifted - log_mass
        if not np.all(np.isfinite(normalized)):
            raise RuntimeError("Cannot normalize the fitted log-density.")

        return normalized

    def _warn_if_variation_exceeds_bound(
        self, knots: np.ndarray, log_density: np.ndarray,
        successful_V: Optional[list[float]], sample_range: float
    ) -> None:
        """Check the fitted density's log-slope variation over its support."""
        if knots.size < 3:
            return

        # On very short intervals, rounding during normalization or
        # interpolation can change the computed log-slopes.
        with np.errstate(over="ignore", under="ignore", divide="ignore",
                         invalid="ignore"):
            widths = np.diff(knots)
            if successful_V is None:
                widths = widths / sample_range

            slopes = np.diff(log_density, axis=1) / widths
            jumps = np.diff(slopes, axis=1)

            if successful_V is None:
                # For LC, allow for roundoff when taking the difference
                # between neighboring log-slopes.
                slope_scale = np.maximum(
                    np.abs(slopes[:, :-1]), np.abs(slopes[:, 1:])
                )
                roundoff = 4 * np.finfo(np.float64).eps * slope_scale
                jumps[np.isfinite(jumps) & (np.abs(jumps) <= roundoff)] = 0.0

            variation = (
                np.abs(jumps) if self.method == "tv" else np.maximum(jumps, 0)
            ).sum(axis=1)

        for idx, amount in enumerate(variation):
            label = f"The fitted {self.method.upper()} density"
            if successful_V is not None:
                V = successful_V[idx]
                label += f" for V = {V!r}"

            if not np.isfinite(amount):
                message = f"{label} has nonfinite measured log-slope variation."
            elif successful_V is None:
                if amount <= _LC_VARIATION_ATOL:
                    continue

                message = (
                    f"{label} violates log-concavity (upward log-slope "
                    f"variation {amount:.6g} in unit-interval coordinates)."
                )
            else:
                if amount - V <= _VARIATION_BUDGET_RTOL * V:
                    continue

                message = (
                    f"{label} exceeds its variation budget "
                    f"(log-slope variation {amount:.6g})."
                )
            warnings.warn(message, RuntimeWarning, stacklevel=3)

    def _is_in_support_with_tolerance(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self, "_evaluation_grid"):
            knots, _ = self._evaluation_grid
            left = knots[0] - self.support_tol
            right = knots[-1] + self.support_tol
        else:
            half_unit = self._rounding_half_unit()
            left = self.knots_[0] - half_unit - self.support_tol
            right = self.knots_[-1] + half_unit + self.support_tol
        return (X >= left) & (X <= right)


def _extrapolate_log_density(
    X: np.ndarray, knots: np.ndarray, log_heights: np.ndarray
) -> np.ndarray:
    """Continue the affine segment outward from its first supplied knot."""
    if X.size == 0:
        return X

    # Multiply the log-height change by padding width / knot spacing.
    # Combine binary exponents to avoid forming an overflowing slope or
    # an underflowing product before the division.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        delta, delta_exp = np.frexp(log_heights[0] - log_heights[1])
        padding, padding_exp = np.frexp(np.abs(X - knots[0]))
        width, width_exp = np.frexp(abs(knots[1] - knots[0]))
        return log_heights[0] + np.ldexp(
            delta * padding / width, delta_exp + padding_exp - width_exp
        )


def _interpolate_log_density(
    X: np.ndarray, knots: np.ndarray, log_density: np.ndarray
) -> np.ndarray:
    """Interpolate at points in the closed knot interval."""
    idx = np.minimum(
        np.searchsorted(knots, X, side="right") - 1, knots.size - 2
    )
    t = (X - knots[idx]) / (knots[idx + 1] - knots[idx])
    return (1.0 - t) * log_density[..., idx] + t * log_density[..., idx + 1]

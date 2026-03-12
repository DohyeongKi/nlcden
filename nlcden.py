import numpy as np
import cvxpy as cp
import warnings
from typing import Self, Optional, Union, Sequence
from numpy.typing import ArrayLike

class NLCDensity:
    """
    Parameters
    ----------
    method : {"nlc", "lc"}, default="nlc"
        Method used for density estimation. 

        - "nlc": nearly log-concave density estimation.
        - "lc": log-concave density estimation.

    V : float, default=1.0
        Upper bound on the deviation from log-concavity. This parameter is 
        ignored when ``method="lc"``.

    round_digits : int or None, default=3
        Number of decimal digits to which the training samples are rounded 
        before fitting the estimator. If None, no rounding is performed.

    solver : str, sequence of str, or None, default=None
        Solver(s) used for the CVXPY optimization. If a sequence is given, 
        the solvers are tried in order until one succeeds. If None, a default 
        solver list is used (MOSEK -> CLARABEL -> SCS if MOSEK is available, 
        otherwise CLARABEL -> SCS).

    integral_tol : float, default=1e-4
        Numerical tolerance used when evaluating the integral of the fitted 
        density for renormalization. If the difference between consecutive 
        log-density values is smaller than ``integral_tol``, the function 
        ``(exp(x) - 1) / x`` is evaluated using a Taylor expansion to avoid 
        division by a very small number.

    support_tol : float, default=1e-10
        Extra margin added to the support of the fitted density when evaluating 
        in ``score_samples``. The support is extended by this amount beyond the 
        knot range (and beyond the rounding half-unit) so that boundary points 
        are evaluated numerically stably.

    Attributes
    ----------
    is_fitted_ : bool
        Whether the estimator has been fitted.

    knots_ : ndarray
        Knot locations of the piecewise linear log-density estimator. 
        Array of shape (2 * n_unique_samples - 1,) when ``method="nlc"``, or 
        (n_unique_samples,) when ``method="lc"``, where ``n_unique_samples`` is 
        the number of unique samples in the training data.

    log_density_ : ndarray
        Optimal values of the log-density at the knots. Has the same shape as 
        ``knots_``.
    """

    def __init__(self, method: str = "nlc", V: float = 1.0, 
                 round_digits: Optional[int] = 3,
                 solver: Optional[Union[str, Sequence[str]]] = None, 
                 integral_tol: float = 1e-4,
                 support_tol: float = 1e-10) -> None:
        if method not in ("nlc", "lc"):
            raise ValueError(
                f"Invalid method: {method}. Must be either 'nlc' or 'lc'."
            )
        if method == "nlc" and V <= 0:
            raise ValueError(
                f"Invalid V: {V}. Must be positive when method='nlc'."
            )
        if round_digits is not None and not isinstance(round_digits, int):
            raise TypeError(
                f"Invalid round_digits: {round_digits}. Must be an integer."
            )
        if integral_tol <= 0:
            raise ValueError(
                f"Invalid integral_tol: {integral_tol}. Must be positive."
            )
        if support_tol <= 0:
            raise ValueError(
                f"Invalid support_tol: {support_tol}. Must be positive."
            )

        self.method = method
        self.V = V
        self.round_digits = round_digits
        self.solver = solver
        self.integral_tol = integral_tol
        self.support_tol = support_tol

    def fit(self, X: ArrayLike) -> Self:
        """Fit a nearly log-concave density estimator.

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

        # Round the training samples to the specified number of decimal digits
        if self.round_digits is not None: 
            X = np.round(X, decimals=self.round_digits)

        # Extract unique samples and their counts (np.unique returns sorted)
        X_unique, counts = np.unique(X, return_counts=True)
        sample_ratios = counts / n_samples  
        n_unique_samples = X_unique.size

        if n_unique_samples < 2:
            raise ValueError(
                "Training data must contain at least two distinct values."
            )

        # Construct knots for the piecewise linear log-density estimator. For 
        # the nearly log-concave density estimator, knots include both sample
        # locations and midpoints between adjacent sample locations. For the 
        # log-concave density estimator, the knots are just the unique samples.
        if self.method == "nlc":
            knots = np.empty(2 * n_unique_samples - 1, dtype=np.float64)
            knots[::2] = X_unique
            knots[1::2] = 0.5 * (X_unique[:-1] + X_unique[1:])
            sample_idx = slice(None, None, 2)
        else:
            knots = X_unique
            sample_idx = slice(None)
        knots_diff = np.diff(knots)

        # Define CVXPY variables for the maximum likelihood estimation problem
        log_density_slope_increments = cp.Variable(knots.size - 2) 
        # Increments between consecutive log-density slopes
        log_density_init_slope = cp.Variable()  
        # Initial slope of the log-density at the first knot
        log_density_init = cp.Variable()  
        # Initial value of the log-density at the first knot

        # Define CVXPY expressions for the density, log-density, and its slopes
        log_density_slope = cp.cumsum(
            cp.hstack([log_density_init_slope, log_density_slope_increments])
        )
        log_density = cp.cumsum(
            cp.hstack(
                [log_density_init, cp.multiply(knots_diff, log_density_slope)]
            )
        )
        density = cp.exp(log_density)

        # Define constraints for the CVXPY optimization problem
        if self.method == "nlc":
            constraints = [
                log_density_slope_increments[::2] >= 0,
                log_density_slope_increments[1::2] <= 0,
                cp.sum(log_density_slope_increments[::2]) <= 2.0 * self.V,
            ]
        elif self.method == "lc":
            constraints = [log_density_slope_increments <= 0]

        neg_log_lik = -cp.sum(
            cp.multiply(log_density[sample_idx], sample_ratios)
        )  # Negative log-likelihood
        # Perform trapezoidal approximation to compute the density integral
        density_integral = cp.sum(
            cp.multiply(knots_diff, 0.5 * (density[:-1] + density[1:]))
        ) 

        # Define and solve the CVXPY optimization problem
        prob = cp.Problem(
            cp.Minimize(neg_log_lik + density_integral), constraints
        )

        if self.solver is None:
            solver_list = (
                [cp.MOSEK, cp.CLARABEL, cp.SCS] 
                if "MOSEK" in cp.installed_solvers() else [cp.CLARABEL, cp.SCS]
            ) 
        else: 
            solver_list = (
                [self.solver] if isinstance(self.solver, str) 
                else list(self.solver)
            )

        try:
            prob.solve(solver_path=solver_list, verbose=False)
        except Exception as e:
            raise RuntimeError(
                f"CVXPY optimization failed for solvers {solver_list}."
            ) from e

        if prob.status != cp.OPTIMAL:
            warnings.warn(
                f"CVXPY optimization status: {prob.status}.", 
                RuntimeWarning, stacklevel=2
            )

        # Extract the fitted log-density values at the knots
        opt_log_density = np.asarray(log_density.value).ravel()  
        opt_log_density_diff = np.diff(opt_log_density)

        # Compute a more accurate integral of the fitted density and 
        # renormalize it. This involves computing
        #     knots_diff * np.exp(opt_log_density[:-1]) 
        #     * ((exp(x) - 1) / x evaluated at each log-density difference)
        # The function x -> (exp(x) - 1) / x is evaluated directly unless x is
        # very close to zero. When x is close to zero, a Taylor expansion is
        # used instead to avoid division by a very small number.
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

        # Renormalize the fitted log-density so that the estimated density 
        # integrates to one
        accurate_density_integral = np.sum(
            knots_diff * np.exp(opt_log_density[:-1]) * expm1_over_log_diff
        )

        self.log_density_ = opt_log_density - np.log(accurate_density_integral)
        self.knots_ = knots
        self.is_fitted_ = True

        return self

    def score_samples(self, X: ArrayLike) -> np.ndarray:
        """Evaluate the fitted log-density function at given data points.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            Points at which the log-density is evaluated.

        Returns
        -------
        log_density : ndarray of shape (n_samples,)
            Log-density evaluated at the given data points. The support is
            the training sample range extended by the half unit of rounding and
            ``support_tol`` (left and right). Points outside this support are
            assigned -np.inf.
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
        
        # Extend the support of the density estimator to reflect rounding and
        # numerical tolerance
        knots = np.concatenate((
            [self.knots_[0] - half_unit - self.support_tol], 
            self.knots_, 
            [self.knots_[-1] + half_unit + self.support_tol]
        ))

        log_density_knots = np.concatenate((
            [self.log_density_[0]], 
            self.log_density_, 
            [self.log_density_[-1]]
        ))

        log_density_X = np.full(X.shape, -np.inf, dtype=np.float64)

        # Find the indices of the data points that are within the support of the
        # density estimator
        is_within_supp = (X >= knots[0]) & (X < knots[-1])
        X_within_supp = X[is_within_supp]

        if X_within_supp.size == 0:
            return log_density_X

        # Find the indices of bins that contain each data point
        bin_idx = np.searchsorted(knots, X_within_supp, side="right") - 1

        # Linearly interpolate the log-density at the data points
        log_density_X[is_within_supp] = (
            log_density_knots[bin_idx] 
            + (X_within_supp - knots[bin_idx]) 
            / (knots[bin_idx + 1] - knots[bin_idx])
            * (log_density_knots[bin_idx + 1] - log_density_knots[bin_idx])
        )

        return log_density_X
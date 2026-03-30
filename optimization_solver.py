import numpy as np
import cvxpy as cp
import numbers
from typing import Optional, Union, Sequence

def solve_cvx_problem(
    X_unique: np.ndarray, sample_freqs: np.ndarray, method: str,
    V: Union[float, Sequence[float]],
    solver: Optional[Union[str, Sequence[str]]], warm_start: bool, 
    verbose: bool
) -> tuple[np.ndarray, np.ndarray, Optional[list[float]]]:
    """Solve the maximum-likelihood estimation problems using CVXPY.

    Parameters
    ----------
    X_unique : ndarray of shape (n_unique_samples,)
        Unique training samples, sorted in ascending order.

    sample_freqs : ndarray of shape (n_unique_samples,)
        Empirical relative frequencies of the unique sample values.

    method : {"nlc", "lc", "tv"}
        Method used for density estimation: ``"nlc"`` for nearly
        log-concave density estimation, ``"lc"`` for log-concave
        density estimation, and ``"tv"`` for density estimation by
        total variation regularization.

    V : float, sequence of floats
        Upper bound(s) on the deviation from log-concavity. Required
        when ``method in ("nlc", "tv")`` and ignored when
        ``method == "lc"``. If a sequence is given, the problems are
        solved in ascending order of ``V``.

    solver : str, sequence of str, or None
        Solver(s) used for the CVXPY optimization. If a sequence is
        given, solvers are tried in order until one succeeds. If
        ``None``, a default list is used (``MOSEK -> CLARABEL -> SCS``
        if ``MOSEK`` is available, otherwise ``CLARABEL -> SCS``).

    warm_start : bool
        Whether to warm-start repeated solves of the CVXPY optimization
        problem. Used only when ``method in ("nlc", "tv")`` and multiple
        values of ``V`` are supplied.

    verbose : bool
        Whether to print optimization progress messages.

    Returns
    -------
    knots : ndarray
        Knot locations of the piecewise linear log-density. Array of
        shape ``(2 * n_unique_samples - 1,)`` when
        ``method in ("nlc", "tv")``, or ``(n_unique_samples,)`` when
        ``method == "lc"``.

    log_density : ndarray
        Optimal log-density values at the knots. When
        ``method == "lc"``, the array has shape ``(1, knots.size)``.
        When ``method in ("nlc", "tv")``, the array has shape
        ``(n_successful_V, knots.size)``, where ``n_successful_V`` is
        the number of successful solves of the optimization problem. The
        rows correspond to the successful values of ``V`` in ascending
        order. Values of ``V`` larger than the first value for which
        optimization fails are not tried.

    successful_V : list of floats or None
        When ``method in ("nlc", "tv")``, this contains the values of
        ``V`` for which the optimization problems are solved
        successfully, in ascending order. When ``method == "lc"``, this
        is ``None``.
    """
    # Construct knots for the piecewise linear log-density estimator.
    # For the nearly log-concave density estimator and the density
    # estimator by total variation regularization, knots include both
    # sample locations and midpoints between adjacent sample locations.
    # For the log-concave density estimator, the knots are just the
    # unique samples.
    n_unique_samples = X_unique.size

    if method in ("nlc", "tv"):
        knots = np.empty(2 * n_unique_samples - 1, dtype=np.float64)
        knots[::2] = X_unique
        knots[1::2] = 0.5 * (X_unique[:-1] + X_unique[1:])
        sample_idx = slice(None, None, 2)
    else: # method == "lc"
        knots = X_unique
        sample_idx = slice(None)

    knots_diff = np.diff(knots)

    # Define CVXPY variables for the optimization problem
    log_density_slope_deltas = cp.Variable(knots.size - 2)
    # Increments between consecutive log-density slopes
    log_density_init_slope = cp.Variable()
    # Initial slope of the log-density
    log_density_init_val = cp.Variable()
    # Value of the log-density at the first knot

    # Define CVXPY expressions for the density, log-density, and slopes
    log_density_slope = cp.cumsum(
        cp.hstack([log_density_init_slope, log_density_slope_deltas])
    )
    log_density = cp.cumsum(
        cp.hstack(
            [log_density_init_val, cp.multiply(knots_diff, log_density_slope)]
        )
    )
    density = cp.exp(log_density)

    # Define constraints for the CVXPY optimization problem
    if method == "nlc":
        V_param = cp.Parameter(nonneg=True)
        constraints = [
            log_density_slope_deltas[::2] >= 0,
            log_density_slope_deltas[1::2] <= 0,
            cp.sum(log_density_slope_deltas[::2]) <= 2.0 * V_param,
        ]
    elif method == "tv":
        V_param = cp.Parameter(nonneg=True)
        constraints = [
            log_density_slope_deltas[::2] >= 0,
            log_density_slope_deltas[1::2] <= 0,
            (
                cp.sum(log_density_slope_deltas[::2])
                - cp.sum(log_density_slope_deltas[1::2])
            ) <= 2.0 * V_param,
        ]
    else: # method == "lc"
        constraints = [log_density_slope_deltas <= 0]

    # Define the objective terms for the CVXPY optimization problem
    neg_log_lik = -cp.sum(
        cp.multiply(log_density[sample_idx], sample_freqs)
    )  # Negative log-likelihood
    # Perform trapezoidal approximation to compute the density integral
    density_integral = cp.sum(
        cp.multiply(knots_diff, 0.5 * (density[:-1] + density[1:]))
    )

    # Define the CVXPY optimization problem
    prob = cp.Problem(
        cp.Minimize(neg_log_lik + density_integral), constraints
    )

    # Choose the solvers for the CVXPY optimization problem
    if solver is None:
        installed_solvers = cp.installed_solvers()
        solver_list = (
            [cp.MOSEK, cp.CLARABEL, cp.SCS]
            if "MOSEK" in installed_solvers else [cp.CLARABEL, cp.SCS]
        )
    else:
        solver_list = (
            [solver] if isinstance(solver, str) else list(solver)
        )

    # Sort the values of V in ascending order
    if method in ("nlc", "tv"):
        V_list = (
            [float(V)] if isinstance(V, numbers.Real)
            else sorted(set(float(v) for v in V))
        )
    else: # method == "lc"
        V_list = [None]

    # Pre-allocate storage for the optimal log-density values
    opt_log_density = np.empty((len(V_list), knots.size), dtype=np.float64)
    n_successful_V = len(V_list)

    # Solve the CVXPY optimization problem for each value of V
    if verbose:
        print("Start solving the optimization problems using CVXPY and")
        print(f"  solvers: {solver_list}.")
    
    for V_idx, V_val in enumerate(V_list):
        if method in ("nlc", "tv"):
            V_param.value = V_val

        if verbose:
            if method in ("nlc", "tv"):
                print(
                    f"Start solving the optimization problem for "
                    f"V = {V_val:-6.2f}."
                )
            else: # method == "lc"
                print("Start solving the optimization problem.")
        try:
            prob.solve(
                solver_path=solver_list, warm_start=(warm_start and V_idx > 0),
                verbose=False
            )
        except Exception as exc:
            if method in ("nlc", "tv"):
                print(
                    f"Optimization failed for V = {V_val:-6.2f} with "
                    f"error: {exc}"
                )
            else: # method == "lc"
                print(f"Optimization failed with error: {exc}")

            # Do not try larger values of V if the current solve fails
            if method in ("nlc", "tv"):
                print(
                    f"Values of V larger than {V_val:-6.2f} will not be tried."
                )
            n_successful_V = V_idx
            break 

        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            if method in ("nlc", "tv"):
                print(
                    f"Optimization status for V = {V_val:-6.2f}: "
                    f"{prob.status}."
                )
            else: # method == "lc"
                print(f"Optimization status: {prob.status}.")

            # Stop if the current status is neither OPTIMAL nor
            # OPTIMAL_INACCURATE
            if method in ("nlc", "tv"):
                print(
                    f"Values of V larger than {V_val:-6.2f} will not be tried."
                )
            n_successful_V = V_idx
            break
            
        if verbose:
            if method in ("nlc", "tv"):
                print(
                    f"Optimization completed for V = {V_val:-6.2f} with "
                    f"status {prob.status!r}."
                )
            else: # method == "lc"
                print(
                    f"Optimization completed with status {prob.status!r}."
                )

        opt_log_density[V_idx, :] = log_density.value

    if n_successful_V == 0:
        if method in ("nlc", "tv"):
            raise RuntimeError(
                "Optimization failed for the smallest value of V."
            )
        else: # method == "lc"
            raise RuntimeError("Optimization failed.")

    successful_V = (
        V_list[:n_successful_V] if method in ("nlc", "tv") else None
    )

    return (
        knots, opt_log_density[:n_successful_V, :], successful_V 
    )
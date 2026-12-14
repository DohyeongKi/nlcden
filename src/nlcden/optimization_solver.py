import numbers
import warnings
from typing import Optional, Sequence, Union

import cvxpy as cp
import numpy as np

# Relative tolerance for the NLC and TV variation budgets. It applies
# when validating solver results and checking the fitted density after
# normalization.
_VARIATION_BUDGET_RTOL = 0.01

# Warn when rounding shifts an NLC knot or TV panel boundary by more
# than this fraction of the width of its sample gap.
_KNOT_FRACTION_TOL = np.sqrt(np.finfo(np.float64).eps)


def solve_cvx_problem(
    X_unique: np.ndarray, sample_freqs: np.ndarray, method: str,
    V: Union[float, Sequence[float]], *, subintervals_per_gap: int = 2,
    solver: Optional[Union[str, Sequence[str]]], warm_start: bool,
    verbose: bool
) -> tuple[list[tuple[np.ndarray, np.ndarray]], Optional[list[float]]]:
    """Solve approximate maximum-likelihood problems using CVXPY.

    The objective approximates the density integral with the trapezoidal
    rule.

    Parameters
    ----------
    X_unique : ndarray of shape (n_unique_samples,)
        Unique training samples, sorted in increasing order.

    sample_freqs : ndarray of shape (n_unique_samples,)
        Empirical relative frequencies of the unique sample values.

    method : {"nlc", "lc", "tv"}
        Method used for density estimation.

        - ``"nlc"`` selects nearly log-concave density estimation (NLC).
        - ``"lc"`` selects log-concave density estimation (LC).
        - ``"tv"`` selects density estimation by total variation (TV)
          regularization.

    V : float, sequence of floats
        For NLC, bounds on upward log-slope variation. For TV, bounds
        on total log-slope variation. For LC, ``V`` is ignored.
        Distinct values of ``V`` are processed in
        increasing order, stopping if every solver fails for a value.
        The validation step rejects a solver result if the fitted
        model's log-slope variation exceeds
        ``(1 + _VARIATION_BUDGET_RTOL) * V``.

    subintervals_per_gap : int, default=2
        Number of equal-length trapezoidal panels per gap between
        consecutive distinct training sample values in sorted order.
        For TV, the panel boundaries also form the knot grid at
        which the log-density slope can vary.

    solver : str, sequence of str, or None
        Solver(s) used for the CVXPY optimization. Solvers are tried
        in order until an optimal result passes validation. If
        ``None``, the order is ``MOSEK`` (if installed), ``CLARABEL``,
        and ``SCS``.

    warm_start : bool
        Whether to warm-start repeated solves of the CVXPY optimization
        problem. Applies to NLC and TV when multiple values of ``V``
        are supplied.

    verbose : bool
        Whether to print optimization progress messages.

    Returns
    -------
    solutions : list of (ndarray, ndarray)
        Knot locations and unnormalized log-density values at those
        knots, in the same order as ``successful_V``. For LC, the list
        contains one pair.

    successful_V : list of floats or None
        Distinct values of ``V`` fitted successfully before any failure,
        in increasing order. For LC, this is ``None``.
    """
    with np.errstate(over="ignore"):
        sample_gaps = np.diff(X_unique)
        sample_range = X_unique[-1] - X_unique[0]
    if not np.all(np.isfinite(sample_gaps) & (sample_gaps > 0)):
        raise ValueError(
            "Gaps between sample values must be finite and positive."
        )
    if not np.isfinite(sample_range):
        raise ValueError("The training range is too large to represent.")
    log_sample_range = np.log(sample_range)

    # Build the models on [0, 1] using widths divided by sample_range.
    # Under u = (x - X_unique[0]) / sample_range, the chain rule
    # multiplies log-density slope jumps by sample_range.
    if method == "nlc":
        (
            prob, log_density, left_slopes, masses, local_moments, V_param
        ) = _build_nlc_problem(
            sample_gaps, sample_freqs, sample_range, subintervals_per_gap
        )
    elif method == "tv":
        prob, log_density, V_param, knots, slope_variation = _build_tv_problem(
            X_unique, sample_gaps, sample_freqs, sample_range,
            subintervals_per_gap
        )
    else:  # LC
        prob, log_density = _build_lc_problem(
            sample_gaps, sample_freqs, sample_range, subintervals_per_gap
        )
        V_param = None
        knots = X_unique
        slope_variation = None

    # Choose the solvers for the CVXPY optimization problem
    if solver is None:
        installed_solvers = cp.installed_solvers()
        solver_list = (
            [cp.MOSEK, cp.CLARABEL, cp.SCS]
            if "MOSEK" in installed_solvers else [cp.CLARABEL, cp.SCS]
        )
    else:
        solver_list = [solver] if isinstance(solver, str) else list(solver)

    if method in ("nlc", "tv"):
        V_list = (
            [float(V)] if isinstance(V, numbers.Real)
            else sorted(set(float(v) for v in V))
        )
    else:  # LC
        V_list = [None]

    solutions = []
    failure = None

    if verbose:
        print("Start solving the optimization problems using CVXPY and")
        print(f"  solvers: {solver_list}.")

    for V_idx, V_val in enumerate(V_list):
        subject = f" for V = {V_val!r}" if V_val is not None else ""
        if verbose:
            print(f"Start solving the optimization problem{subject}.")

        try:
            if V_param is not None:
                with np.errstate(over="ignore", under="ignore"):
                    if method == "nlc":
                        # For a feasible fit, total atom mass bounds
                        # half the upward slope variation. Upward and
                        # downward jumps can cancel at a sample knot.
                        # Halve the larger factor first to avoid
                        # intermediate overflow. The halving is exact
                        # whenever the final budget rounds to a
                        # positive float, so the product rounds once.
                        budget = (
                            (0.5 * V_val) * sample_range
                            if V_val >= sample_range
                            else (0.5 * sample_range) * V_val
                        )
                    else:  # TV
                        budget = V_val * sample_range
                if not np.isfinite(budget) or budget <= 0:
                    raise ValueError(
                        "The scaled variation budget cannot be represented."
                    )
                V_param.value = budget

            solver_failure = None
            for solver_name in solver_list:
                try:
                    prob.solve(
                        solver=solver_name,
                        warm_start=(warm_start and V_idx > 0), verbose=False
                    )
                    if prob.status != cp.OPTIMAL:
                        raise ValueError(f"Solver status is {prob.status!r}")

                    log_heights = np.asarray(
                        log_density.value, dtype=np.float64
                    )
                    if (not np.isfinite(prob.value)
                        or not np.all(np.isfinite(log_heights))):
                        raise ValueError(
                            "The solution or objective is not finite."
                        )

                    if method == "nlc":
                        slope_vals = np.asarray(
                            left_slopes.value, dtype=np.float64
                        )
                        mass_vals = np.asarray(
                            masses.value, dtype=np.float64
                        )
                        moment_vals = np.asarray(
                            local_moments.value, dtype=np.float64
                        )
                        if not all(np.all(np.isfinite(arr)) for arr in (
                            slope_vals, mass_vals, moment_vals
                        )):
                            raise ValueError(
                                "The fitted slopes or atom parameters "
                                "are not finite."
                            )

                        half_slope_variation = (
                            _compute_half_upward_slope_variation(
                                slope_vals, mass_vals, moment_vals
                            )
                        )
                        _check_variation_budget(
                            half_slope_variation, budget, V_val
                        )
                        knots, knot_log_heights = _recover_nlc_knots(
                            X_unique, sample_gaps, sample_range,
                            log_heights[0], slope_vals, mass_vals, moment_vals
                        )
                    else:
                        if slope_variation is not None:
                            _check_variation_budget(
                                slope_variation.value, budget, V_val
                            )
                        knot_log_heights = log_heights.copy()

                    # Convert the density back to the original coordinates
                    knot_log_heights -= log_sample_range
                    if not np.all(np.isfinite(knot_log_heights)):
                        raise ValueError(
                            "The recovered log-density values are not finite."
                        )
                except Exception as exc:
                    # Backend exceptions can have solver-specific types
                    solver_failure = exc
                    if verbose:
                        print(f"Solver {solver_name} failed{subject}: {exc}")
                else:
                    break
            else:
                if solver_failure is None:
                    raise ValueError("The solver list is empty.")
                raise solver_failure
        except Exception as exc:
            failure = exc
            print(f"Optimization failed{subject} with error: {exc}")
            if V_val is not None:
                print(
                    f"Values of V larger than {V_val!r} will not be tried."
                )
            break

        if verbose:
            print(
                f"Optimization completed{subject} with status {prob.status!r}."
            )

        solutions.append((knots, knot_log_heights))

    if not solutions:
        if method in ("nlc", "tv"):
            raise RuntimeError(
                "Optimization failed for the smallest value of V."
            ) from failure
        else:  # LC
            raise RuntimeError("Optimization failed.") from failure

    successful_V = V_list[:len(solutions)] if method in ("nlc", "tv") else None
    return solutions, successful_V


def _build_nlc_problem(
    sample_gaps, sample_freqs, sample_range, subintervals_per_gap
):
    """Build the NLC free-knot problem in scaled coordinates."""
    n_gaps = sample_gaps.size
    n_panels = subintervals_per_gap
    scaled_gaps = sample_gaps / sample_range
    panel_widths = scaled_gaps / n_panels
    if np.any(panel_widths == 0):
        raise ValueError(
            "A scaled trapezoidal panel width cannot be represented."
        )

    log_density = cp.Variable(n_gaps + 1)
    left_slopes = cp.Variable(n_gaps)
    masses = cp.Variable(n_gaps)
    local_moments = cp.Variable(n_gaps)
    V_param = cp.Parameter(nonneg=True)

    # In a gap of width h, let t be the fractional position and s the
    # slope of the left affine branch. For an atom of mass w at z, the
    # paper uses y = w * z. With u_left the left endpoint, the local
    # moment lambda = (y - w * u_left) / h is w times the fractional
    # knot position. The bounds 0 <= lambda <= w keep the knot in the
    # gap. Split the absolute-value term into its left affine branch and
    # a positive-part term, max(t * w - lambda, 0), called the hinge.
    # The log-height increment is h * (t * s + 2 * hinge). For w > 0,
    # the hinge is zero up to the knot at t = lambda / w and increases
    # linearly after it. At t = 1, it equals w - lambda, giving the
    # affine constraint joining consecutive sample log-heights.
    # V_param is half the upward-variation bound in scaled coordinates.
    constraints = [
        local_moments >= 0,
        local_moments <= masses,
        cp.sum(masses) <= V_param,
        log_density[1:] - log_density[:-1] == cp.multiply(
            scaled_gaps, left_slopes + 2.0 * (masses - local_moments)
        ),
    ]
    if n_gaps > 1:
        # The right affine branch has slope s + 2 * w. The paper's
        # nonnegative mass v at the next sample contributes a downward
        # slope jump of 2 * v. This inequality encodes that jump.
        constraints.append(
            left_slopes[1:] <= left_slopes[:-1] + 2.0 * masses[:-1]
        )

    interior_log_heights = None
    if n_panels > 1:
        # Evaluate the gap formula at the interior trapezoidal nodes.
        fractions = (np.arange(1, n_panels) / n_panels)[np.newaxis, :]
        slopes_col = cp.reshape(left_slopes, (n_gaps, 1), order="C")
        log_heights_col = cp.reshape(log_density[:-1], (n_gaps, 1), order="C")
        masses_col = cp.reshape(masses, (n_gaps, 1), order="C")
        moments_col = cp.reshape(local_moments, (n_gaps, 1), order="C")
        interior_log_heights = log_heights_col + cp.multiply(
            scaled_gaps[:, np.newaxis],
            slopes_col @ fractions
            + 2.0 * cp.pos(masses_col @ fractions - moments_col)
        )

    density_integral = _trapezoidal_integral(
        panel_widths, log_density, interior_log_heights
    )
    objective = -(sample_freqs @ log_density) + density_integral
    return (
        cp.Problem(cp.Minimize(objective), constraints),
        log_density, left_slopes, masses, local_moments, V_param
    )


def _build_tv_problem(
    X_unique, sample_gaps, sample_freqs, sample_range, subintervals_per_gap
):
    """Build the TV problem with knots at the panel boundaries."""
    n_panels = int(subintervals_per_gap)
    fractions = np.arange(1, n_panels) / n_panels
    knots = np.empty(sample_gaps.size * n_panels + 1, dtype=np.float64)
    knots[::n_panels] = X_unique
    interior_knots = knots[:-1].reshape(-1, n_panels)[:, 1:]
    left_samples = X_unique[:-1, np.newaxis]
    gap_widths = sample_gaps[:, np.newaxis]
    interior_knots[:] = left_samples + gap_widths * fractions
    knot_widths = np.diff(knots)
    if not np.all(knot_widths > 0):
        raise ValueError(
            "The TV grid is not strictly increasing in floating point."
        )

    # Floating-point rounding can shift panel boundaries while leaving
    # the grid strictly increasing. Measure each shift relative to its
    # sample gap.
    stored_fractions = (interior_knots - left_samples) / gap_widths
    displacement = np.max(np.abs(stored_fractions - fractions), initial=0.0)
    if displacement > _KNOT_FRACTION_TOL:
        warnings.warn(
            "TV grid boundaries cannot be represented accurately "
            "within their gaps "
            f"(maximum fractional displacement {displacement:.3g}).",
            RuntimeWarning, stacklevel=3
        )

    sample_idx = slice(None, None, n_panels)

    # With only two knots, there is no slope jump to constrain.
    V_param = cp.Parameter(nonneg=True) if knots.size > 2 else None

    # Scale the widths of the actual returned knots. Differencing
    # scaled positions could collapse distinct knots.
    scaled_widths = knot_widths / sample_range
    prob, log_density, slope_variation = _build_fixed_grid_problem(
        scaled_widths, sample_freqs, sample_idx, "tv", V_param,
        subintervals_per_gap=None
    )
    return prob, log_density, V_param, knots, slope_variation


def _build_lc_problem(
    sample_gaps, sample_freqs, sample_range, subintervals_per_gap
):
    """Build the LC problem with knots at the distinct sample values."""
    scaled_widths = sample_gaps / sample_range
    prob, log_density, _ = _build_fixed_grid_problem(
        scaled_widths, sample_freqs, slice(None), "lc", None,
        subintervals_per_gap
    )
    return prob, log_density


def _build_fixed_grid_problem(
    scaled_widths, sample_freqs, sample_idx, method, V_param,
    subintervals_per_gap
):
    """Build the fixed-grid LC or TV problem in scaled coordinates.

    For LC, subdivide each knot interval into ``subintervals_per_gap``
    panels. TV passes ``None`` because each knot interval is one panel.
    """
    if np.any(scaled_widths == 0):
        raise ValueError("A scaled knot width cannot be represented.")

    initial_log_slope = cp.Variable()
    initial_log_density = cp.Variable()
    slope_variation = None
    if scaled_widths.size == 1:
        log_slopes = cp.hstack([initial_log_slope])
        constraints = []
    else:
        log_slope_jumps = cp.Variable(scaled_widths.size - 1)
        log_slopes = cp.cumsum(
            cp.hstack([initial_log_slope, log_slope_jumps])
        )
        if method == "tv":
            # Both signs of slope jump are allowed at every interior knot.
            # Their absolute sum is the total variation of the log-slope.
            slope_variation = cp.norm1(log_slope_jumps)
            constraints = [slope_variation <= V_param]
        else:  # LC
            constraints = [log_slope_jumps <= 0]

    log_density = cp.cumsum(
        cp.hstack([
            initial_log_density, cp.multiply(scaled_widths, log_slopes)
        ])
    )

    if method == "lc" and subintervals_per_gap > 1:
        n_panels = subintervals_per_gap
        panel_widths = scaled_widths / n_panels
        if np.any(panel_widths == 0):
            raise ValueError(
                "An LC trapezoidal panel width cannot be represented."
            )
        fractions = (np.arange(1, n_panels) / n_panels)[np.newaxis, :]

        # Interpolate the log-heights at the interior integration nodes
        # using the values at the sample knots.
        column_shape = (scaled_widths.size, 1)
        left_log_heights = cp.reshape(
            log_density[:-1], column_shape, order="C"
        )
        right_log_heights = cp.reshape(
            log_density[1:], column_shape, order="C"
        )
        interior_log_heights = (
            left_log_heights @ (1.0 - fractions)
            + right_log_heights @ fractions
        )
        density_integral = _trapezoidal_integral(
            panel_widths, log_density, interior_log_heights
        )
    else:
        density_integral = _trapezoidal_integral(scaled_widths, log_density)

    objective = -(sample_freqs @ log_density[sample_idx]) + density_integral
    return (
        cp.Problem(cp.Minimize(objective), constraints), log_density,
        slope_variation
    )


def _trapezoidal_integral(
    panel_widths, log_density, interior_log_heights=None
):
    """Approximate the density integral using the trapezoidal rule.

    When ``interior_log_heights`` is supplied, ``panel_widths`` gives the
    common panel width within each gap. Otherwise, it gives the
    width of each individual panel, as for the TV grid.
    """
    density = cp.exp(log_density)

    # Each gap contributes half a panel width at either endpoint. An
    # interior node is shared by two panels and gets a full panel width.
    integral = 0.5 * (panel_widths @ (density[:-1] + density[1:]))
    if interior_log_heights is not None:
        integral = integral + panel_widths @ cp.sum(
            cp.exp(interior_log_heights), axis=1
        )
    return integral


def _compute_half_upward_slope_variation(left_slopes, masses, moments):
    """Measure half the upward variation of the fitted NLC model."""
    # In a gap, the hinge is max(t * w - lambda, 0), where t is the
    # fractional position, w is the atom mass, and lambda is the local
    # moment. The hinge adds w to half the slope when t * w > lambda.
    # If t * w = lambda at an endpoint, use the slope just inside the
    # gap. The hinge is active there at the left endpoint if w > 0
    # and at the right endpoint if w < 0.
    active_left = (moments < 0) | ((moments == 0) & (masses > 0))
    active_right = (moments < masses) | (
        (moments == masses) & (masses < 0)
    )

    # Different branches at the endpoints imply an interior upward
    # jump of 2 * abs(w). Count half of it to match the mass budget.
    interior_mass = np.abs(masses[active_left != active_right]).sum()

    # At a shared sample, subtract the half-slope leaving the
    # previous gap from the half-slope entering the next gap.
    # Only positive jumps contribute to upward variation.
    sample_jumps = (
        0.5 * left_slopes[1:] - 0.5 * left_slopes[:-1]
        + np.where(active_left[1:], masses[1:], 0.0)
        - np.where(active_right[:-1], masses[:-1], 0.0)
    )

    return interior_mass + np.maximum(sample_jumps, 0.0).sum()


def _check_variation_budget(variation, budget, V):
    """Check the fitted model's slope variation against its budget."""
    if not np.isfinite(variation):
        raise ValueError("The fitted log-slope variation is not finite.")

    # Compare the ratio to avoid a fixed absolute tolerance in the
    # scaled coordinates. The scale factors cancel in variation / budget.
    with np.errstate(over="ignore"):
        ratio = variation / budget
    if ratio > 1 + _VARIATION_BUDGET_RTOL:
        raise ValueError(
            "The fitted log-density exceeds the variation budget "
            f"(variation is {ratio:.6g} times V = {V!r})."
        )


def _recover_nlc_knots(
    X_unique, sample_gaps, sample_range, initial_log_density, left_slopes,
    masses, moments
):
    """Recover the fitted knots and log-heights from the solution."""
    scaled_gaps = sample_gaps / sample_range

    # Let h be the scaled gap width and t the fraction of the gap
    # measured from its left sample. For mass w and local moment lambda,
    # the hinge is H(t) = max(t * w - lambda, 0). For slope parameter s,
    # the log-height change from the left sample is
    # h * (t * s + 2 * (H(t) - H(0))). Subtracting H(0) makes the
    # change zero at t = 0 even if the solver returns a positive H(0).
    #
    # Evaluate the change at t = 1 in each gap and accumulate these
    # changes from the first fitted sample log-height. Computing slopes
    # from two fitted endpoint log-heights would amplify a residual in
    # the solver's log-height equation when the gap is short.
    hinge_at_left = np.maximum(-moments, 0.0)
    hinge_at_right = np.maximum(masses - moments, 0.0)
    log_height_increments = scaled_gaps * (
        left_slopes + 2.0 * (hinge_at_right - hinge_at_left)
    )
    sample_log_heights = np.concatenate((
        [initial_log_density],
        initial_log_density + np.cumsum(log_height_increments)
    ))

    # The hinge changes branches where t * w = lambda. An interior knot
    # therefore requires 0 < lambda / w < 1. Test this before dividing.
    # The equivalent inequalities are 0 < lambda < w for positive w
    # and w < lambda < 0 for negative w. This selects only crossings
    # strictly inside the gap and skips division when w is zero.
    has_knot = (
        ((moments > 0) & (moments < masses))
        | ((moments < 0) & (moments > masses))
    )
    fractions = moments[has_knot] / masses[has_knot]
    left = X_unique[:-1][has_knot]
    right = X_unique[1:][has_knot]

    # Map each selected fraction back to the original coordinates.
    # Reject knots that round to a sample endpoint so the returned
    # coordinates stay strictly increasing.
    interior_knots = left + sample_gaps[has_knot] * fractions
    if np.any((interior_knots <= left) | (interior_knots >= right)):
        raise ValueError(
            "A fitted interior knot cannot be represented within its gap."
        )

    knot_masses = masses[has_knot]
    if np.any(knot_masses < 0):
        warnings.warn(
            "The solver returned a negative NLC atom mass with an interior "
            "knot. Recovery uses the hinge defined by the returned mass "
            "and moment.",
            RuntimeWarning, stacklevel=2
        )

    # Recompute the fraction using each stored coordinate. If a gap
    # spans only a few representable values, even a knot that stays
    # inside it can move substantially relative to the gap width.
    stored_fractions = (interior_knots - left) / sample_gaps[has_knot]
    displacement = np.max(np.abs(stored_fractions - fractions), initial=0.0)
    if displacement > _KNOT_FRACTION_TOL:
        warnings.warn(
            "A fitted interior knot cannot be represented accurately "
            "within its gap "
            f"(maximum fractional displacement {displacement:.3g}).",
            RuntimeWarning, stacklevel=2
        )

    # Evaluate the log-height change at the stored fraction and add it
    # to the reconstructed left sample log-height. Each returned knot
    # is paired with the log-height evaluated at its stored coordinate.
    hinge_at_knot = np.maximum(
        stored_fractions * knot_masses - moments[has_knot], 0.0
    )
    interior_log_heights = (
        sample_log_heights[:-1][has_knot]
        + scaled_gaps[has_knot] * (
            stored_fractions * left_slopes[has_knot]
            + 2.0 * (hinge_at_knot - hinge_at_left[has_knot])
        )
    )

    # A knot in gap i follows sample i, so its index starts at i + 1.
    # Add the number of earlier interior knots to get its final index.
    # Use the same mask for coordinates and log-heights.
    is_sample = np.ones(X_unique.size + interior_knots.size, dtype=bool)
    is_sample[np.flatnonzero(has_knot) + 1 + np.arange(interior_knots.size)] = False
    knots = np.empty(is_sample.size, dtype=np.float64)
    knot_log_heights = np.empty_like(knots)
    knots[is_sample] = X_unique
    knots[~is_sample] = interior_knots
    knot_log_heights[is_sample] = sample_log_heights
    knot_log_heights[~is_sample] = interior_log_heights
    return knots, knot_log_heights

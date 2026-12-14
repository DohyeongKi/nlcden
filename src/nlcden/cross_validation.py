import numbers
from typing import List, Optional, Self, Sequence, Union

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import ArrayLike
from sklearn.model_selection import KFold

from .nlcden import NLCDensity


def cross_validate(
    estimator: NLCDensity, X: ArrayLike, cv: int = 5,
    random_state: Optional[int] = None, verbose: bool = False,
    n_jobs: Optional[int] = None
) -> dict:
    """Cross-validate the density estimator using K-fold splits.

    This function repeatedly fits the given estimator on K-1 folds of
    the data and evaluates the average test log-likelihood on the
    remaining fold using only test samples with finite log-density
    scores for every successful fit on that split.

    Parameters
    ----------
    estimator : NLCDensity
        Density estimator to cross-validate. The estimator instance
        itself is not modified by this function. Instead, its parameters
        (from ``estimator.get_params()``) are used to create fresh
        estimators for each cv split.

    X : array-like of shape (n_samples,)
        One-dimensional array of samples to be split into K folds for
        cross-validation.

    cv : int, default=5
        Number of folds for K-fold cross-validation. Must be at least
        ``2``.

    random_state : int or None, default=None
        Random seed used for shuffling the samples before splitting them
        into K folds.

    verbose : bool, default=False
        Whether to print per-split progress messages and average test
        log-likelihoods.

    n_jobs : int or None, default=None
        Number of jobs to run in parallel when fitting and evaluating
        the estimator on each cv split. When ``None`` or ``1``, no
        parallelization is performed and splits are processed
        sequentially. When ``-1``, all available processors are used.
        This parameter is passed directly to ``joblib.Parallel``.

    Returns
    -------
    scores : dict
        Dictionary with the following keys:

        - "test_score" : ndarray
            Average test log-likelihoods for each cv split, computed
            only over test samples with finite log-density scores for
            every successful fit on that split. If no test samples meet
            this condition, the split's scores are ``np.nan``. A
            candidate that fails to fit on a split also receives
            ``np.nan`` for that split. For LC, the array has shape
            ``(cv,)``. For NLC and TV, ``n_unique_V`` is the number of
            distinct candidate values of ``V``. The array has shape
            ``(cv,)`` if ``n_unique_V`` is 1 and ``(n_unique_V, cv)``
            otherwise. The rows follow the distinct values of ``V`` in
            increasing order.

        - "V" : float or ndarray
            Unique values of ``V`` given to the estimator, in increasing
            order. Scalar when there is one unique value. Present only
            for NLC and TV.

        - "indices" : dict
            "train" and "test": tuples of length ``cv``, where each
            element is an array of indices for the training or test set
            of the corresponding split.
    """
    _validate_estimator_type(estimator)

    X = np.asarray(X, dtype=np.float64).ravel()
    if not np.all(np.isfinite(X)):
        raise ValueError("Data must contain only finite values.")

    if not isinstance(cv, numbers.Integral) or cv < 2:
        raise ValueError(
            f"Invalid cv: {cv!r}. Must be an integer at least 2."
        )

    if random_state is not None:
        if not isinstance(random_state, numbers.Integral):
            raise TypeError(
                f"Invalid random_state: {random_state!r}. Must be an integer "
                "or None."
            )

    if not isinstance(verbose, bool):
        raise TypeError(
            f"Invalid verbose: {verbose!r}. Must be a boolean."
        )

    if n_jobs is not None:
        if not isinstance(n_jobs, numbers.Integral):
            raise TypeError(
                f"Invalid n_jobs: {n_jobs!r}. Must be an integer or None."
            )
    if estimator.method in ("nlc", "tv"):
        V_list = (
            [float(estimator.V)] if isinstance(estimator.V, numbers.Real)
            else sorted(set(float(v) for v in estimator.V))
        )
    else:  # LC
        V_list = [None]
    n_unique_V = len(V_list)

    estimator_params = estimator.get_params()

    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    cv_splits = list(kf.split(X))

    effective_n_jobs = (1 if n_jobs in (None, 1) else n_jobs)
    if effective_n_jobs == 1:  # No parallelization
        cv_test_scores = np.full((n_unique_V, cv), np.nan, dtype=np.float64)

        for split_idx, (train_indices, test_indices) in enumerate(cv_splits):
            avg_log_likelihood = _fit_and_evaluate_split(
                estimator_params, X, train_indices, test_indices,
                verbose, split_idx, cv, V_list
            )

            cv_test_scores[:, split_idx] = avg_log_likelihood
    else:  # Parallelization via joblib
        evaluation_results = Parallel(n_jobs=effective_n_jobs)(
            delayed(_fit_and_evaluate_split)(
                estimator_params, X, train_indices, test_indices,
                verbose, split_idx, cv, V_list
            )
            for split_idx, (train_indices, test_indices) in enumerate(cv_splits)
        )

        cv_test_scores = np.column_stack(evaluation_results)

    scores = {}
    if estimator.method in ("nlc", "tv"):
        scores["V"] = (np.asarray(V_list) if n_unique_V > 1 else V_list[0])

    train_sets, test_sets = zip(*cv_splits)
    scores["indices"] = {
        "train": tuple(map(np.asarray, train_sets)),
        "test": tuple(map(np.asarray, test_sets)),
    }

    scores["test_score"] = (
        cv_test_scores if cv_test_scores.shape[0] > 1
        else cv_test_scores[0, :]
    )

    return scores


class ParameterSearchCV:
    """Hyperparameter search over ``V`` using K-fold cross-validation.

    Parameters
    ----------
    estimator : NLCDensity
        Estimator providing the parameters for the search and final
        refit. Each search uses a separate estimator. For an LC
        estimator, the search uses NLC.

    V : sequence of floats
        Candidate values of the hyperparameter ``V`` to be evaluated.

    cv : int, default=5
        Number of folds for K-fold cross-validation. Must be at least
        ``2``.

    random_state : int or None, default=None
        Random seed used for shuffling the samples before splitting
        them into K folds.

    verbose : bool, default=False
        Whether to print progress messages for the hyperparameter search
        and per-split evaluation during cross-validation.

    n_jobs : int or None, default=None
        Number of jobs to run in parallel when fitting and evaluating
        the estimator on each cv split. When ``None`` or ``1``, no
        parallelization is performed and splits are processed
        sequentially. When ``-1``, all available processors are used.
        This parameter is passed directly to ``joblib.Parallel``.

    Attributes
    ----------
    cv_results_ : dict
        Cross-validation results from the most recent successful search,
        with the following keys:

        - "V" : ndarray
            Unique values of ``V`` considered in the search, in
            increasing order.

        - "split{idx}_test_score" : ndarray
            Average test log-likelihoods for split ``idx``.
            One-dimensional array whose entries correspond to the unique
            values of ``V``, in increasing order. Entries are ``np.nan``
            for candidates that fail to fit or when the split has no
            scoreable test samples.

        - "mean_test_score" : ndarray
            Average test log-likelihood for each candidate ``V``.
            Splits with ``np.nan`` for every candidate are skipped.
            A candidate missing a score on any remaining split has a
            mean score of ``np.nan`` and is ineligible for selection.

    best_estimator_ : NLCDensity
        New estimator fitted on the entire dataset using the selected
        best ``V``.

    best_score_ : float
        Best average test log-likelihood achieved across all candidate
        values of ``V``.

    best_V_ : float
        Selected value of ``V`` that maximizes the average test
        log-likelihood over the retained splits. If multiple candidates
        tie, the smallest ``V`` is selected.
    """

    def __init__(
        self, estimator: NLCDensity, V: Union[float, Sequence[float]], 
        cv: int = 5, random_state: Optional[int] = None, verbose: bool = False,
        n_jobs: Optional[int] = None
    ) -> None:
        self.estimator = estimator
        self.V = V
        self.cv = cv
        self.random_state = random_state
        self.verbose = verbose
        self.n_jobs = n_jobs

    def fit(self, X: ArrayLike) -> Self:
        """Perform the hyperparameter search over ``V``.

        This method performs the hyperparameter search over ``V`` for
        the density estimator using K-fold cross-validation via
        ``cross_validate``. After the search, the estimator is refitted
        on the entire dataset using the selected best ``V``.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            One-dimensional array of samples to be split into K folds
            for cross-validation.

        Returns
        -------
        self : ParameterSearchCV
            Returns self.
        """
        _validate_estimator_type(self.estimator)
        estimator_params = self.estimator.get_params()
        if estimator_params["method"] == "lc":
            print(
                "The supplied estimator uses LC. Using NLC for "
                "parameter search over V."
            )
            estimator_params["method"] = "nlc"
        estimator_params["V"] = self.V
        search_estimator = NLCDensity(**estimator_params)

        if self.verbose and isinstance(self.cv, numbers.Integral):
            n_unique_V = (
                1 if isinstance(self.V, numbers.Real)
                else len(set(float(v) for v in self.V))
            )
            n_fits = int(self.cv) * n_unique_V
            print(
                f"Evaluating {n_unique_V} candidates across {self.cv} splits, "
                f"totalling {n_fits} fits"
            )

        scores = cross_validate(
            search_estimator, X, cv=self.cv, random_state=self.random_state,
            verbose=self.verbose, n_jobs=self.n_jobs
        )
        cv_results = {"V": np.atleast_1d(scores["V"])}
        test_scores = np.atleast_2d(scores["test_score"])
        for split_idx, split_scores in enumerate(test_scores.T):
            cv_results[f"split{split_idx}_test_score"] = split_scores

        # Skip splits where no candidate has a score
        valid_splits = ~np.all(np.isnan(test_scores), axis=0)
        if not np.any(valid_splits):
            raise RuntimeError(
                "All test scores are NaN. Cannot select the best V."
            )

        valid_scores = test_scores[:, valid_splits]
        has_all_scores = np.all(np.isfinite(valid_scores), axis=1)
        mean_scores = np.full(test_scores.shape[0], np.nan)
        mean_scores[has_all_scores] = _average_finite_scores(
            valid_scores[has_all_scores]
        )
        cv_results["mean_test_score"] = mean_scores

        eligible = np.flatnonzero(np.isfinite(mean_scores))
        if eligible.size == 0:
            raise RuntimeError(
                "No candidate has a finite mean test score. "
                "Cannot select the best V."
            )

        best_V_idx = eligible[np.argmax(mean_scores[eligible])]
        best_V = float(cv_results["V"][best_V_idx])
        best_score = float(mean_scores[best_V_idx])

        # Refit the estimator with the best V to the entire dataset
        search_estimator.set_params(V=best_V)
        search_estimator.fit(X)

        self.cv_results_ = cv_results
        self.best_estimator_ = search_estimator
        self.best_V_ = best_V
        self.best_score_ = best_score

        return self

    def score_samples(self, X: ArrayLike) -> np.ndarray:
        """Evaluate the log-density fitted with the selected best ``V``.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            Points at which the log-density is evaluated.

        Returns
        -------
        log_density : ndarray of shape (n_samples,)
            Log-densities evaluated at the given data points. Points
            more than ``support_tol`` outside the support are assigned
            ``-np.inf``. See ``NLCDensity.score_samples`` for details.
        """
        if not hasattr(self, "best_estimator_"):
            raise RuntimeError(
                "Best estimator is not fitted yet. "
                "Call 'fit' before using this method."
            )

        return self.best_estimator_.score_samples(X)

    def score(self, X: ArrayLike) -> float:
        """Compute the log-likelihood of the data for the best ``V``.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            Samples on which the log-likelihood is computed.

        Returns
        -------
        log_likelihood : float
            Log-likelihood of the data under the density fitted with the
            selected best ``V``.
        """
        if not hasattr(self, "best_estimator_"):
            raise RuntimeError(
                "Best estimator is not fitted yet. "
                "Call 'fit' before using this method."
            )

        return self.best_estimator_.score(X)


def _validate_estimator_type(estimator: object) -> None:
    if not isinstance(estimator, NLCDensity):
        raise TypeError(
            f"Invalid estimator: {estimator!r}. Must be a NLCDensity object."
        )


def _fit_and_evaluate_split(
    estimator_params: dict, X: np.ndarray,
    train_indices: np.ndarray, test_indices: np.ndarray,
    verbose: bool, split_idx: int, cv: int, V_list: List[float]
) -> np.ndarray:
    """Fit a fresh estimator on one cv split and return average test
    log-likelihoods for each value of ``V``.

    Parameters
    ----------
    estimator_params : dict
        Parameters to construct a fresh estimator for the current split.

    X : ndarray of shape (n_samples,)
        One-dimensional array of all samples.

    train_indices : ndarray
        Integer indices for the training samples of the current split.

    test_indices : ndarray
        Integer indices for the test samples of the current split.

    verbose : bool
        Whether to print progress and average test log-likelihoods.

    split_idx : int
        Index of the current split (0-based).

    cv : int
        Total number of cv splits.

    V_list : list of floats
        Unique values of ``V`` given to the estimator. Ignored for LC.

    Returns
    -------
    avg_log_likelihood : ndarray
        Average test log-likelihoods for the current split. For LC, the
        array has shape ``(1,)``. For NLC and TV, the array has shape
        ``(n_unique_V,)``, with one entry per value in ``V_list``. All
        entries are ``np.nan`` if no test sample has a finite
        log-density score for every successful fit. When only some fits
        succeed, entries for other values of ``V`` are set to
        ``np.nan``. If no fit succeeds, the error identifies the split.
    """
    if verbose:
        split_width = len(str(cv))
        split_prefix = f"[CV {split_idx + 1:>{split_width}}/{cv}]"
        if estimator_params["method"] in ("nlc", "tv"):
            V_labels = [repr(V) for V in V_list]
            V_width = max(map(len, V_labels))
            end_prefixes = [
                f"{split_prefix} END ...... V = {label:>{V_width}}, "
                for label in V_labels
            ]
        else:
            end_prefixes = [f"{split_prefix} END .................. "]

        score_label = "avg log-likelihood = "
        # Four decimals in scientific notation fit any float64 score
        score_width = 12
        end_suffix = " ..."
        line_width = (
            len(end_prefixes[0]) + len(score_label) + score_width
            + len(end_suffix)
        )
        print(f"{split_prefix} START ".ljust(line_width, "."))

    n_unique_V = len(V_list)

    try:
        estimator = NLCDensity(**estimator_params)
        estimator.fit(X[train_indices])
    except (TypeError, ValueError, RuntimeError, ArithmeticError) as exc:
        raise type(exc)(
            f"In split {split_idx + 1}, fitting the training samples failed. "
            f"{exc}"
        ) from exc

    try:
        log_density = np.atleast_2d(estimator.score_samples(X[test_indices]))
    except RuntimeError as exc:
        raise RuntimeError(
            f"In split {split_idx + 1}, scoring the test samples failed. {exc}"
        ) from exc

    # Use the same test samples for every successful fit
    has_finite_scores = np.all(np.isfinite(log_density), axis=0)
    if not np.any(has_finite_scores):
        print(
            f"In split {split_idx + 1}, no test samples have finite "
            "log-density scores under the training fit."
        )
        return np.full(n_unique_V, np.nan, dtype=np.float64)

    avg_log_likelihood = _average_finite_scores(
        log_density[:, has_finite_scores]
    )
    if avg_log_likelihood.size < n_unique_V:
        padded = np.full(n_unique_V, np.nan, dtype=np.float64)
        padded[:avg_log_likelihood.size] = avg_log_likelihood
        avg_log_likelihood = padded

    if verbose:
        for end_prefix, score in zip(end_prefixes, avg_log_likelihood):
            score_text = f"{score:.4f}"
            if len(score_text) > score_width:
                score_text = f"{score:.4e}"
            print(
                f"{end_prefix}{score_label}"
                f"{score_text:>{score_width}}{end_suffix}"
            )

    return avg_log_likelihood


def _average_finite_scores(scores: np.ndarray) -> np.ndarray:
    """Average each row of finite scores without overflowing the sum."""
    with np.errstate(over="ignore", invalid="ignore"):
        means = np.mean(scores, axis=1)

    overflowed = ~np.isfinite(means)
    if np.any(overflowed):
        # Rescale only rows whose ordinary mean overflowed. Their
        # normalized scores lie in [-1, 1], so rescaling is safe.
        large_scores = scores[overflowed]
        scale = np.max(np.abs(large_scores), axis=1)
        means[overflowed] = scale * np.mean(
            large_scores / scale[:, np.newaxis], axis=1
        )
    return means

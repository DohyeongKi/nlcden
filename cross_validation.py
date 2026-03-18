import numpy as np
import numbers
from typing import Self, Optional, Union, Sequence
from numpy.typing import ArrayLike
from sklearn.model_selection import KFold
from nlcden import NLCDensity

"""
Todo:
    - Parallelization of the method "cross_validate"
"""

def cross_validate(estimator: NLCDensity, X: ArrayLike,
                   cv: int = 5, random_state: Optional[int] = None,
                   verbose: bool = False) -> dict:
    """Cross-validate the density estimator using K-fold splits.

    This function repeatedly refits the given estimator on K-1 folds of
    the data and evaluates the average test log-likelihood on the
    remaining fold. When computing the likelihood, only test samples
    that lie inside the support of the density fitted on the training
    set are considered.

    Parameters
    ----------
    estimator : NLCDensity
        Density estimator to cross-validate. The same estimator instance
        is refitted on each training set; its parameters are not
        modified by this function.

    X : array-like of shape (n_samples,)
        One-dimensional array of samples to be split into K folds for
        cross-validation.

    cv : int, default=5
        Number of folds in the K-fold cross-validation. Must be at
        least 2.

    random_state : int or None, default=None
        Random seed used for shuffling the samples before splitting
        them into K folds.

    verbose : bool, default=False
        Whether to print per-fold progress messages and average
        test log-likelihoods.

    Returns
    -------
    scores : dict
        Dictionary with the following keys:

        - "test_score" : ndarray
            Average test log-likelihoods for each cv split, computed
            only over test samples that lie inside the support of the
            density fitted on the corresponding training set. When
            ``method="lc"``, the array has shape (cv,). When
            ``method="nlc"``, the array has shape (cv,) if a single
            ``V`` is given, and (n_V, cv) if multiple ``V`` are given,
            where ``n_V`` is the number of unique values of ``V``. The
            rows correspond to unique ``V`` in ascending order.

        - "V" : float or ndarray
            Unique values of ``V`` given to the estimator, in ascending
            order. Scalar when a single ``V`` is given. Only present
            when ``method="nlc"``.

        - "indices" : dict
            "train" and "test": tuples of length ``cv``, where each
            element is an array of indices for the training or test set
            of the corresponding split.
    """
    if not isinstance(estimator, NLCDensity):
        raise TypeError(
            f"Invalid estimator: {estimator!r}. Must be a NLCDensity object."
        )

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

    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)

    train_test_indices = {"train": [], "test": []}

    if estimator.method == "lc":
        V_list = [None]
    else:
        V_list = (
            [float(estimator.V)] if isinstance(estimator.V, numbers.Real)
            else sorted(set(float(v) for v in estimator.V))
        )

    cv_test_scores = np.full((len(V_list), cv), np.nan, dtype=np.float64)

    for split_idx, (train, test) in enumerate(kf.split(X)):
        if verbose: 
            print(
                f"[CV {split_idx + 1}/{cv}] START ............................"
                "......................"
            )

        train_test_indices["train"].append(np.asarray(train))
        train_test_indices["test"].append(np.asarray(test))

        estimator.fit(X[train])
        log_density = estimator.score_samples(X[test])
        if log_density.ndim == 1:
            log_density = log_density[np.newaxis, :]

        # Identify the test samples that lie inside the support of the
        # density fitted on the corresponding training set
        is_in_support = np.all(np.isfinite(log_density), axis=0)
        if not np.any(is_in_support):
            print(
                f"In fold {split_idx}, all test data are outside the "
                "support of the density fitted to the training data. "
            )
            cv_test_scores[:, split_idx] = np.nan
            continue

        avg_log_likelihood = np.mean(log_density[:, is_in_support], axis=1)
        n_successful_V = avg_log_likelihood.size
        cv_test_scores[:n_successful_V, split_idx] = avg_log_likelihood

        if verbose:
            if estimator.method == "lc":
                print(
                    f"[CV {split_idx + 1}/{cv}] END .................. "
                    "avg log-likelihood = "
                    f"{float(cv_test_scores[0, split_idx]):-8.4f} ..."
                )
            else:
                for V_idx in range(len(V_list)):
                    print(
                        f"[CV {split_idx + 1}/{cv}] END ...... V = "
                        f"{V_list[V_idx]:-6.2f}, avg log-likelihood = "
                        f"{float(cv_test_scores[V_idx, split_idx]):-8.4f} ..."
                    )

    scores = {}
    if estimator.method == "nlc":
        scores["V"] = (np.asarray(V_list) if len(V_list) > 1 else V_list[0])

    scores["indices"] = {}
    scores["indices"]["train"] = tuple(train_test_indices["train"])
    scores["indices"]["test"] = tuple(train_test_indices["test"])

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
        Density estimator to perform the hyperparameter search over. If
        ``estimator.method`` is "lc", it is internally overridden to
        "nlc" before the search.

    V : sequence of floats
        Candidate values of the hyperparameter ``V`` to be evaluated.

    cv : int, default=5
        Number of folds in the K-fold cross-validation. Must be at
        least 2.

    random_state : int or None, default=None
        Random seed used for shuffling the samples before splitting
        them into K folds.

    verbose : bool, default=False
        Whether to print progress messages for the hyperparameter search
        and per-fold evaluation during cross-validation.

    Attributes
    ----------
    cv_results_ : dict
        Dictionary of cross-validation results with the following keys:

        - "V" : ndarray
            Unique values of ``V`` considered in the search, in
            ascending order.

        - "split{idx}_test_score" : ndarray
            Average test log-likelihoods for split ``idx``.
            One-dimensional array whose entries correspond to the unique
            values of ``V``, in ascending order.

        - "mean_test_score" : ndarray
            Average test log-likelihood for each candidate ``V``,
            computed by averaging over splits and ignoring splits where
            all test samples fall outside the support of the density
            fitted on the corresponding training set.

    best_estimator_ : NLCDensity
        Estimator refit on the entire dataset using the selected
        best ``V``.

    best_score_ : float
        Best average test log-likelihood achieved across all candidate
        values of ``V``.

    best_V_ : float
        Selected value of ``V`` that maximizes the average test
        log-likelihood over all cv splits.
    """
    def __init__(self, estimator: NLCDensity, V: Union[float, Sequence[float]],
                 cv: int = 5, random_state: Optional[int] = None,
                 verbose: bool = False) -> None:
        self.estimator = estimator
        self.V = V
        self.cv = cv
        self.random_state = random_state
        self.verbose = verbose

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
        if self.estimator.method == "lc":
            print(
                "Estimator method is set to 'lc'. Overriding it to 'nlc' for "
                "parameter search over V."
            )
        self.estimator.set_params(method="nlc", V=self.V)

        if self.verbose:
            n_unique_V = (
                1 if isinstance(self.V, numbers.Real)
                else len(set(float(v) for v in self.V))
            )
            print(
                f"Fitting {self.cv} folds for each of {n_unique_V} "
                f"candidates, totalling {self.cv * n_unique_V} fits"
            )

        scores = cross_validate(
            self.estimator, X, cv=self.cv, random_state=self.random_state,
            verbose=self.verbose
        )

        cv_results = {"V": np.atleast_1d(scores["V"])}

        test_scores = scores["test_score"]
        is_1d_array = (test_scores.ndim == 1)
        for fold_idx in range(self.cv):
            cv_results[f"split{fold_idx}_test_score"] = (
                np.atleast_1d(test_scores[fold_idx]) if is_1d_array
                else test_scores[:, fold_idx]
            )

        if is_1d_array:
            cv_results["mean_test_score"] = np.atleast_1d(
                np.nanmean(test_scores)
            )
        else:
            # Ignore splits where all candidates failed
            valid_splits = ~np.all(np.isnan(test_scores), axis=0)
            if not np.any(valid_splits):
                mean_scores = np.full(test_scores.shape[0], np.nan)
            else:
                valid_scores = test_scores[:, valid_splits]
                mean_scores = np.mean(valid_scores, axis=1)

            cv_results["mean_test_score"] = mean_scores

        self.cv_results_ = cv_results

        if np.all(np.isnan(cv_results["mean_test_score"])):
            raise RuntimeError(
                "All test scores are NaN. Cannot select the best V."
            )

        best_V_idx = np.nanargmax(cv_results["mean_test_score"])
        self.best_V_ = float(cv_results["V"][best_V_idx])
        self.best_score_ = float(cv_results["mean_test_score"][best_V_idx])

        # Refit the estimator with the best V to the entire dataset
        self.best_estimator_ = self.estimator.set_params(V=self.best_V_)
        self.best_estimator_.fit(X)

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
            outside the support of the density fitted with the best ``V``
            are assigned -np.inf. Refer to ``NLCDensity.score_samples``
            for more details.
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
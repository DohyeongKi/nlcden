import numpy as np
import numbers
from typing import Self, Optional, Union, Sequence
from numpy.typing import ArrayLike
from sklearn.model_selection import KFold
from nlcden import NLCDensity

"""
Todo:
    - Class similar to GridSearchCV of scikit-learn
    - Parallelization of the method "cross_validate"
"""

def cross_validate(estimator: NLCDensity, X: ArrayLike,
                   cv: int = 5, random_state: Optional[int] = None,
                   verbose: bool = True) -> dict:
    """Cross-validate the density estimator using K-fold splits.

    This function repeatedly refits the given estimator on K-1 folds of
    the data and evaluates the average test log-likelihood on the
    remaining fold. When computing the likelihood, only test samples
    that lie inside the support of the density fitted on the training
    set are considered.

    Parameters
    ----------
    estimator : NLCDensity
        The density estimator to cross-validate. The same estimator
        instance is refitted on each training set; its parameters are
        not modified by this function.

    X : array-like of shape (n_samples,)
        One-dimensional array of samples to be split into K folds for
        cross-validation.

    cv : int, default=5
        Number of folds in the K-fold cross-validation. Must be at
        least 2.

    random_state : int or None, default=None
        Random seed used for shuffling the samples before splitting 
        them into K folds.

    verbose : bool, default=True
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

        - "V" : np.float64 or ndarray
            Unique values of ``V`` given to the estimator, in ascending
            order. Scalar when a single ``V`` is given. Only present
            when ``method="nlc"``.

        - "indices" : dict
            "train" and "test": tuples of length ``cv``, where each
            element is an array of indices for the corresponding training 
            or test set of that fold.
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
        V_array = np.asarray(V_list)
        scores["V"] = (V_array if V_array.size > 1 else V_array[0])

    scores["indices"] = {}
    scores["indices"]["train"] = tuple(train_test_indices["train"])
    scores["indices"]["test"] = tuple(train_test_indices["test"])

    scores["test_score"] = (
        cv_test_scores if cv_test_scores.shape[0] > 1
        else cv_test_scores[0, :]
    )

    return scores
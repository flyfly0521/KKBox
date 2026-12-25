"""Shared pieces of both stages: small LightGBM corrections added on the log-odds scale."""

import lightgbm as lgb
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import expit, logit

FOLDS = 4
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.09,
    "num_leaves": 7,
    "min_data_in_leaf": 2500,
    "max_bin": 95,
    "lambda_l2": 70,
    "num_threads": 8,
    "verbosity": -1,
    "force_col_wise": True,
    "deterministic": True,
    "seed": 2046,
}


def make_strata(source):
    """Group rows by entry point and consecutive blocks of 185,000 rows."""
    return np.arange(len(source)) // 185000 * 16 + source


def remove_drift(y, p, strata):
    # Fit nuisance intercepts only on the rows being used for this fit.
    # They are omitted from the correction when predicting a different batch.
    score = logit(p)
    for _ in range(4):
        q = expit(score)
        g = np.bincount(strata, y - q)
        h = np.bincount(strata, q * (1 - q))
        score += (g / (h + 3))[strata]
    return score


def train_tree(x, y, p, strata, rounds, **overrides):
    data = lgb.Dataset(x, label=y, init_score=remove_drift(y, p, strata))
    return lgb.train({**PARAMS, **overrides}, data, num_boost_round=rounds)


def load_tree(path):
    return lgb.Booster(model_file=str(path))


def predict(tree, x):
    if tree.feature_name() != list(x.columns):
        raise ValueError("Model columns differ from input")
    return tree.predict(x, raw_score=True, num_threads=8)


def estimate_weights(y, p, strata, z):
    # One regularized logistic Newton step in the out-of-fold scores.
    q = expit(remove_drift(y, p, strata))
    h = np.maximum(q * (1 - q), 1e-5)
    gram = (z.T * h) @ z
    cross = z.T @ (y - q)
    # Moderate shrinkage and no reversal/amplification of a branch.
    chol = np.linalg.cholesky(gram + np.diag(0.1 * np.diag(gram) + 1e-7))
    result = lsq_linear(chol.T, np.linalg.solve(chol, cross), bounds=(0, 1))
    if not result.success:
        raise RuntimeError(result.message)
    return result.x

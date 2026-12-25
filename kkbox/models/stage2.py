"""Stage 2: add cross-visit affinity, routine and credit branches to the stage 1 scores."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from kkbox.config import CACHE, DEVELOPMENT, STAGE2, TEST, WORK
from kkbox.data.loader import baseline_scores, batch, labels
from kkbox.features.affinity import affinity, recent
from kkbox.features.credits import credits
from kkbox.features.routine import routine
from kkbox.models.correction import (
    FOLDS,
    estimate_weights,
    load_tree,
    make_strata,
    predict,
    train_tree,
)
from kkbox.models.stage1 import stage1_scores
from kkbox.utils import read_json, write_json

# Branch name -> (feature function, prefixes of its feature columns).
BRANCHES = {
    "history": (affinity, ("history_",)),
    "other_visits": (affinity, ("past_", "future_")),
    "activity": (routine, ("active_",)),
    "routine": (routine, ("earlier_",)),
    "catalog": (credits, ("batch",)),
    "short_history": (recent, ("history_",)),
    "short_visits": (recent, ("past_", "future_")),
}
ROUNDS = 50
TREE = {"learning_rate": 0.075, "feature_fraction": 0.8}
SHRINKAGE = 0.15  # share of the stage 1 correction that is taken back


def inputs(k):
    p = stage1_scores(k)
    u, _, e = batch(CACHE, k)
    y = labels(k) if k != TEST else None
    return p, y, u, make_strata(e)


def feature_table(func, k):
    """Compute the output of one feature function once and reuse it between branches."""
    path = WORK / f"{func.__name__}_{k}.npy"
    names = path.with_suffix(".json")
    if not names.is_file():
        x = pd.DataFrame(func(k, stage1_scores(k)))
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError(f"Invalid features from {func.__name__}")
        WORK.mkdir(parents=True, exist_ok=True)
        np.save(path, x.to_numpy(dtype="f"))
        write_json(names, list(x))
        print(f"Built {func.__name__} features on partition {k}: {x.shape}", flush=True)
    return pd.DataFrame(np.load(path, mmap_mode="r"), columns=read_json(names))


def features(name, k):
    func, prefixes = BRANCHES[name]
    x = feature_table(func, k)
    return x.loc[:, [column for column in x if column.startswith(prefixes)]].copy()


def fit_branch(name, out):
    trees = out / "trees"
    trees.mkdir(parents=True, exist_ok=True)
    p, y, u, strata = inputs(DEVELOPMENT)
    x = features(name, DEVELOPMENT)
    oof = np.full(len(p), np.nan)
    # Same disjoint listener folds as stage 1.
    for j, (a, b) in enumerate(GroupKFold(FOLDS).split(u, y, groups=u)):
        tree = train_tree(x.iloc[a], y[a], p[a], strata[a], ROUNDS, seed=701 + j, **TREE)
        oof[b] = predict(tree, x.iloc[b])
        tree.save_model(str(trees / f"{name}_{j}.txt"))
    full = train_tree(x, y, p, strata, ROUNDS, seed=708, **TREE)
    full.save_model(str(trees / f"{name}_{FOLDS}.txt"))
    if not np.isfinite(oof).all():
        raise ValueError("Missing out-of-fold scores")
    print(f"Fitted {name} with {x.shape[1]} columns", flush=True)
    return oof


def fit(out):
    """Train every branch on the development block and estimate the fusion weights."""
    oof = np.column_stack([fit_branch(name, out) for name in BRANCHES])
    p, y, _, strata = inputs(DEVELOPMENT)
    w = estimate_weights(y, p, strata, oof)
    report = {
        "weights": dict(zip(BRANCHES, w.tolist())),
        "oof_base": float(roc_auc_score(y, p)),
        "tuning_auc": float(roc_auc_score(y, logit(p) + oof @ w)),
    }
    write_json(out / "fusion.json", report)


def apply_branch(name, k, out):
    x = features(name, k)
    z = np.zeros(len(x))
    for j in range(FOLDS + 1):
        z += predict(load_tree(out / "trees" / f"{name}_{j}.txt"), x) / (FOLDS + 1)
    return z


def apply(k, out=STAGE2):
    """Return final probabilities, the stage 1 shrinkage term and weighted branch outputs."""
    weights = read_json(out / "fusion.json")["weights"]
    w = np.array([weights[name] for name in BRANCHES])
    z = np.column_stack([apply_branch(name, k, out) for name in BRANCHES])
    p = stage1_scores(k)
    if z.shape != (len(p), len(w)) or not np.isfinite(z).all():
        raise ValueError("Invalid branch predictions")
    change = SHRINKAGE * (logit(baseline_scores(k)) - logit(p))
    return expit(logit(p) + change + z @ w), change, z * w

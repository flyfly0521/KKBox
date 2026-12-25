"""Stage 1: correct the baseline with membership, pace, habit, playlist and feedback branches."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from kkbox.config import CACHE, DEVELOPMENT, STAGE1, TEST, VALIDATION, WORK
from kkbox.data.loader import baseline_scores, batch, labels, load
from kkbox.features.feedback import retrieval
from kkbox.features.playlist import links
from kkbox.features.session import temporal
from kkbox.models.correction import (
    FOLDS,
    estimate_weights,
    load_tree,
    make_strata,
    predict,
    train_tree,
)
from kkbox.utils import digest, read_json, write_json

# Branch name -> prefixes of its feature columns.
BRANCHES = {
    "membership": ("mem",),
    "pace": ("pace",),
    "habits": ("habit",),
    "playlists": ("peer", "contrast"),
    "feedback": ("corr", "edge"),
}
ROUNDS = 60


def branches(k, p, cache=CACHE):
    for func, names in (
        (temporal, ("membership", "pace", "habits")),
        (links, ("playlists",)),
        (retrieval, ("feedback",)),
    ):
        print(f"Computing {func.__name__} features on partition {k}", flush=True)
        values = func(cache, k, p)
        for name in names:
            x = pd.DataFrame(
                {key: v for key, v in values.items() if key.split("_")[0] in BRANCHES[name]}
            )
            if not x.shape[1] or not np.isfinite(x.to_numpy()).all():
                raise ValueError(f"Invalid features for {name}")
            yield name, x


def fit(out):
    """Train every branch on the development block and save its trees and weight."""
    p = baseline_scores(DEVELOPMENT)
    y = labels(DEVELOPMENT)
    u, _, e = batch(CACHE, DEVELOPMENT)
    strata = make_strata(e)
    folds = list(GroupKFold(n_splits=FOLDS).split(u, y, groups=u))
    trees = out / "trees"
    trees.mkdir(parents=True, exist_ok=True)
    z = np.full((len(y), len(BRANCHES)), np.nan)
    details = {}
    for j, (name, x) in enumerate(branches(DEVELOPMENT, p)):
        for split, (a, b) in enumerate(folds):
            tree = train_tree(x.iloc[a], y[a], p[a], strata[a], ROUNDS)
            z[b, j] = predict(tree, x.iloc[b])
            tree.save_model(str(trees / f"{name}_fold{split}.txt"))
        final = train_tree(x, y, p, strata, ROUNDS)
        final.save_model(str(trees / f"{name}.txt"))
        gain = final.feature_importance(importance_type="gain")
        details[name] = {
            "features": x.shape[1],
            "top_by_gain": list(x.columns[np.argsort(-gain)[:6]]),
        }
        print(f"Fitted {name} with {x.shape[1]} columns", flush=True)
    if not np.isfinite(z).all():
        raise ValueError("Missing out-of-fold scores")
    weights = estimate_weights(y, p, strata, z)
    report = {
        "folds": FOLDS,
        "stratification": "source_type x 185000 rows",
        "weights": dict(zip(BRANCHES, weights.tolist())),
        "branches": details,
        "fold_sizes": [len(b) for _, b in folds],
        "development_auc": float(roc_auc_score(y, p)),
        "development_tuning_auc": float(roc_auc_score(y, logit(p) + z @ weights)),
    }
    write_json(out / "fit.json", report)


def apply(k, out=STAGE1):
    """Average the full and fold trees of each branch, then add the weighted corrections."""
    weights = read_json(out / "fit.json")["weights"]
    p = baseline_scores(k)
    total = np.zeros(len(p))
    for name, x in branches(k, p):
        files = [f"{name}.txt", *(f"{name}_fold{split}.txt" for split in range(FOLDS))]
        delta = sum(predict(load_tree(out / "trees" / f), x) for f in files) / len(files)
        total += weights[name] * delta
    return expit(logit(p) + total)


def save_predictions(out):
    np.save(out / "validation.npy", apply(VALIDATION, out))
    r = apply(TEST, out)
    path = out / "submission.csv"
    pd.DataFrame({"id": load(CACHE, "test_id"), "target": r}).to_csv(
        path, index=False, float_format="%.12f", lineterminator="\n"
    )
    write_json(out / "submission_check.json", {"rows": len(r), "sha256": digest(path)})


def recover_development_scores():
    """Rebuild stage 1's out-of-fold development scores, the training offset of stage 2."""
    p = baseline_scores(DEVELOPMENT)
    y = labels(DEVELOPMENT)
    u, _, _ = batch(CACHE, DEVELOPMENT)
    folds = list(GroupKFold(n_splits=FOLDS).split(u, y, groups=u))
    meta = read_json(STAGE1 / "fit.json")
    total = np.zeros_like(p)
    for name, x in branches(DEVELOPMENT, p):
        for j, (_, b) in enumerate(folds):
            tree = load_tree(STAGE1 / "trees" / f"{name}_fold{j}.txt")
            total[b] += meta["weights"][name] * predict(tree, x.iloc[b])
    r = expit(logit(p) + total)
    np.testing.assert_allclose(
        roc_auc_score(y, r), meta["development_tuning_auc"], atol=1e-10, rtol=0
    )
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / "development.npy", r)


def stage1_scores(k):
    if k == DEVELOPMENT:
        return np.load(WORK / "development.npy")
    if k == VALIDATION:
        return np.load(STAGE1 / "validation.npy")
    path = STAGE1 / "submission.csv"
    if digest(path) != read_json(STAGE1 / "submission_check.json")["sha256"]:
        raise ValueError("Stage 1 test file checksum mismatch")
    frame = pd.read_csv(path)
    if not np.array_equal(frame.id, load(CACHE, "test_id")):
        raise ValueError("Stage 1 test order differs from test.csv")
    return frame.target.to_numpy()

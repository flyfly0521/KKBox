"""Access to cached event tables and saved baseline probabilities."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from kkbox.config import BASELINE, CACHE, DEVELOPMENT, EDGES, TEST, VALIDATION
from kkbox.utils import digest, read_json

SPLITS = {DEVELOPMENT: "development", VALIDATION: "validation"}


def load(cache, key):
    return np.load(cache / (key + ".npy"), mmap_mode="r", allow_pickle=False)


def batch(cache, k):
    """Return listener, song and source codes of one partition in original row order."""
    if k not in (DEVELOPMENT, VALIDATION, TEST):
        raise ValueError("Expected the development, validation or test partition")

    def get(key):
        if k == TEST:
            return load(cache, "test_" + key)
        return load(cache, "train_" + key)[EDGES[k] : EDGES[k + 1]]

    return get("user"), get("song"), get("source")


def baseline_scores(k, cache=CACHE):
    if k == TEST:
        path = BASELINE / "submission.csv"
        if digest(path) != read_json(BASELINE / "score.json")["sha256"]:
            raise ValueError("Baseline test file checksum mismatch")
        frame = pd.read_csv(path)
        if not frame.id.is_unique or not np.array_equal(frame.id, load(cache, "test_id")):
            raise ValueError("Baseline test order differs from test.csv")
        p = frame.target.to_numpy()
    else:
        p = np.load(BASELINE / (SPLITS[k] + ".npy"), allow_pickle=False)
    if p.shape != batch(cache, k)[0].shape or not np.all((p > 0) & (p < 1)):
        raise ValueError(f"Bad baseline scores for partition {k}")
    return p


def labels(k, cache=CACHE):
    """Return targets after checking that they reproduce the recorded baseline metrics."""
    if k not in SPLITS:
        raise ValueError("No labels for competition test rows")
    y = load(cache, "train_target")[EDGES[k] : EDGES[k + 1]]
    p = baseline_scores(k, cache)
    row = pd.read_csv(BASELINE / "metrics.csv").set_index("split").loc[SPLITS[k]]
    np.testing.assert_allclose(
        [roc_auc_score(y, p), log_loss(y, p)], [row.auc, row.logloss], atol=1e-10, rtol=0
    )
    return y

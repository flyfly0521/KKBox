"""Validation report and submission export."""

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import log_loss, roc_auc_score

from kkbox.config import CACHE, RAW, STAGE1, TEST, VALIDATION
from kkbox.data.loader import batch, load
from kkbox.evaluation.metrics import gauc, paired_change
from kkbox.evaluation.submission import verify
from kkbox.models.stage1 import stage1_scores
from kkbox.models.stage2 import BRANCHES, inputs
from kkbox.utils import digest, read_json, write_json


def summary(y, p, u):
    return {
        "auc": float(roc_auc_score(y, p)),
        "gauc": float(gauc(y, p, u)),
        "log_loss": float(log_loss(y, p)),
        "mean": float(np.mean(p)),
    }


def evaluate(r, change=None, parts=None):
    """Compare final predictions with stage 1 on the validation block."""
    p, y, u, _ = inputs(VALIDATION)
    if not np.all(np.isfinite(r) & (r > 0) & (r < 1)) or r.shape != p.shape:
        raise ValueError("Invalid validation scores")
    report = {
        "n": len(p),
        "listeners": len(np.unique(u)),
        "stage1": summary(y, p, u),
        "final": summary(y, r, u),
        "paired": paired_change(p, r, y, u),
    }
    np.testing.assert_allclose(
        report["final"]["auc"] - report["stage1"]["auc"],
        report["paired"]["paired_auc_gain"],
        atol=1e-12,
        rtol=0,
    )

    def group(ix):
        a = roc_auc_score(y[ix], p[ix])
        b = roc_auc_score(y[ix], r[ix])
        return {"n": len(y[ix]), "stage1": float(a), "final": float(b), "gain": float(b - a)}

    report["quarters"] = [group(ix) for ix in np.array_split(np.arange(len(p)), 4)]
    source = batch(CACHE, VALIDATION)[2]
    codes = read_json(CACHE / "cache.json")["categories"]["source"]
    report["sources"] = {
        name or "(empty)": group(source == code)
        for name, code in codes.items()
        if (source == code).sum() >= 1000
    }
    if parts is not None:
        report["without_stage1_shrinkage_auc"] = float(roc_auc_score(y, logit(r) - change))
        report["without_new_features_auc"] = float(roc_auc_score(y, logit(p) + change))
        report["remove_one_auc"] = {
            name: float(roc_auc_score(y, logit(r) - parts[:, j]))
            for j, name in enumerate(BRANCHES)
        }
    return report


def shift_audit(p, r):
    """Summarise test changes for listener-song pairs seen and unseen in training."""
    n = len(load(CACHE, "artist_name"))
    past = np.sort(load(CACHE, "train_user").astype("int64") * n + load(CACHE, "train_song"))
    test = load(CACHE, "test_user").astype("int64") * n + load(CACHE, "test_song")
    if np.any(past[1:] == past[:-1]) or len(np.unique(test)) != len(test):
        raise ValueError("Expected distinct user-song keys within each table")
    overlap = np.isin(test, past, assume_unique=True, kind="sort")

    def changes(idx):
        return {
            "n": len(r[idx]),
            "stage1_mean": float(p[idx].mean()),
            "final_mean": float(r[idx].mean()),
            "absolute_change_mean": float(abs(r[idx] - p[idx]).mean()),
        }

    return {
        "seen_in_train": changes(overlap),
        "unseen_in_train": changes(~overlap),
        "halves": [changes(idx) for idx in np.array_split(np.arange(len(p)), 2)],
    }


def export(r, out):
    """Write and verify the submission file. Existing submissions are never overwritten."""
    path = out / "submission.csv"
    if path.exists():
        raise FileExistsError(path)
    partial = out / "submission.partial.csv"
    pd.DataFrame({"id": load(CACHE, "test_id"), "target": r}).to_csv(
        partial, index=False, float_format="%.12f", lineterminator="\n"
    )
    verify(partial, RAW / "test.csv")
    partial.rename(path)
    write_json(
        out / "submission_check.json",
        {
            "rows": len(r),
            "file": path.name,
            "sha256": digest(path),
            "stage1_sha256": digest(STAGE1 / "submission.csv"),
            "min": float(r.min()),
            "max": float(r.max()),
            "test_changes": shift_audit(stage1_scores(TEST), r),
        },
    )

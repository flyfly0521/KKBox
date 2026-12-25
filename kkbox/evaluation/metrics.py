"""Grouped AUC and paired AUC comparison on matched rows with tie-aware ranks."""

import numpy as np


def placements(p, other, positive):
    opposing = np.sort(other)
    left = np.searchsorted(opposing, p, side="left")
    right = np.searchsorted(opposing, p, side="right")
    result = (left + right) / (2 * len(opposing))
    return result if positive else 1 - result


def cluster_interval(influence, group, gain):
    _, group = np.unique(group, return_inverse=True)
    contributions = np.bincount(group, weights=influence)
    count = len(contributions)
    if count < 2:
        return None
    stderr = np.sqrt(np.dot(contributions, contributions) * count / (count - 1))
    return [float(gain - 1.96 * stderr), float(gain + 1.96 * stderr)]


def paired_change(baseline, candidate, y, user):
    positive = y == 1
    negative = ~positive
    left = placements(candidate[positive], candidate[negative], True)
    left -= placements(baseline[positive], baseline[negative], True)
    right = placements(candidate[negative], candidate[positive], False)
    right -= placements(baseline[negative], baseline[positive], False)
    gain = float(left.mean())
    np.testing.assert_allclose(gain, right.mean(), atol=1e-12)
    influence = np.empty(len(y))
    influence[positive] = (left - gain) / len(left)
    influence[negative] = (right - gain) / len(right)
    time_blocks = np.arange(len(y)) // 25_000
    return {
        "paired_auc_gain": gain,
        "approx_95pct_clustered_by_listener": cluster_interval(influence, user, gain),
        "approx_95pct_clustered_by_25000_rows": cluster_interval(influence, time_blocks, gain),
    }


def gauc(y, p, user):
    # Partition each listener together, then calculate Mann–Whitney AUC on their ranks.
    sort = np.lexsort((p, user))
    ys, us, ps = y[sort], user[sort], p[sort]
    boundary = np.r_[0, np.flatnonzero(np.diff(us)) + 1, len(us)]
    ties = np.r_[0, np.flatnonzero((np.diff(ps) != 0) | (np.diff(us) != 0)) + 1, len(us)]
    rank = np.repeat((ties[1:] + ties[:-1] + 1) / 2, np.diff(ties))
    count = np.diff(boundary)
    positive = np.add.reduceat(ys, boundary[:-1]).astype(np.float64)
    negative = count - positive
    rank_sum = np.add.reduceat(rank * ys, boundary[:-1]) - boundary[:-1] * positive
    valid = (positive > 0) & (negative > 0)
    wins = rank_sum[valid] - positive[valid] * (positive[valid] + 1) / 2
    return float(np.average(wins / (positive[valid] * negative[valid]), weights=count[valid]))

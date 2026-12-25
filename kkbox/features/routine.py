"""Compare activity during similar listening sessions, accounting for changes in site traffic."""

import numpy as np
from numba import njit, prange, set_num_threads

from kkbox.config import CACHE, EDGES
from kkbox.data.loader import batch, load


def elapsed(user):
    order = np.argsort(user, kind="stable").astype("i")
    diff = np.diff(order)
    ok = (diff > 55) & (diff < 4600) & (user[order[:-1]] == user[order[1:]])
    buckets = order[:-1][ok] // 512
    idx = (np.log(diff[ok] / 50) * 20).astype("i")
    steps = np.arange(0, len(user), 512)
    cnt = np.bincount(buckets * 100 + idx, minlength=len(steps) * 100).reshape(-1, 100)
    pad = np.pad(cnt, ((1, 1), (0, 0)))
    c = np.cumsum(pad[:-2] + 2 * pad[1:-1] + pad[2:], axis=1)
    typical = 50 * np.exp((np.argmax(c >= 0.38 * c[:, -1:], axis=1) + 0.5) / 20)
    density = np.interp(np.arange(len(user)), steps + 256, typical.clip(140, 3400))
    return np.cumsum(1 / density) / 98.0, order


@njit(parallel=True)
def similar(m, begin, idx, day, src, song, artist, dur, val, dev):
    # At most two pools of numbers: prefix feedback and current unlabelled scores.
    result = np.zeros((len(idx) - m, 3, 16), np.float32)
    for u in prange(len(begin) - 1):
        for i in range(begin[u], begin[u + 1]):
            if idx[i] < m:
                continue
            q = result[idx[i] - m]
            for j in range(begin[u], begin[u + 1]):
                if i == j or song[j] == song[i]:
                    continue
                gap = abs(day[i] - day[j])
                if gap < 0.075:
                    continue
                side = 0 if idx[j] < m else (1 if j < i else 2)
                x = q[side]
                same = src[i] == src[j]
                phase = abs(gap - np.rint(gap))
                near = 1 / (1 + (phase / 0.08) ** 2)
                rec = 1 / (1 + gap / 3.0)
                weight = near * rec
                x[0] += rec
                x[1] += weight
                x[2] += weight * val[j]
                x[3] += weight * same
                x[4] += weight * same * val[j]
                x[5] += weight * same * dev[j]
                x[6] += weight * same * (artist[i] == artist[j])
                x[7] = max(x[7], weight * same)
                x[8] += weight * same / (1 + abs(dur[i] - dur[j]) / 300.0)
                x[9] += weight * dev[j]
                x[10] += rec * same
                x[11] += rec * same * dev[j]
                x[12] += rec * dev[j]
                x[13] += rec * same * (artist[i] == artist[j])
                x[14] += rec * (artist[i] == artist[j])
                x[15] += weight * (artist[i] == artist[j])
    return result


def routine(k, p, cache=CACHE):
    set_num_threads(8)
    u, s, e = batch(cache, k)
    past = slice(EDGES[k] - 1900000, EDGES[k])

    def both(field, future):
        return np.r_[load(cache, "train_" + field)[past], future]

    user = both("user", u)
    song = both("song", s)
    source = both("source", e)
    day, idx = elapsed(user)
    y = load(cache, "train_target")[past]
    m = len(y)
    src = source[idx]
    a = load(cache, "artist_name")[song[idx]]
    length = load(cache, "song_length")[song[idx]].clip(30, 750)
    uid = user[idx]
    bounds = np.r_[0, np.bincount(uid).cumsum()].astype("i")
    dh = day[idx]
    new = np.r_[True, (np.diff(uid) != 0) | (np.diff(idx) > 55)]
    b = np.cumsum(new, dtype="i") - 1
    starts = np.flatnonzero(new)
    size = np.diff(np.r_[starts, len(idx)])
    dur = np.add.reduceat(length, starts)
    vals = np.r_[y, p]
    pool = source + 16 * (np.arange(len(user)) // 100000)
    residual = vals - np.bincount(pool, vals)[pool] / np.bincount(pool)[pool]
    x = similar(
        m,
        bounds,
        idx,
        dh,
        src,
        song[idx],
        a,
        dur[b],
        vals[idx].astype("f"),
        residual[idx].astype("f"),
    )
    result = {}
    for j, tag in enumerate(("earlier", "left", "right")):
        f = x[:, j]
        for col in range(f.shape[1]):
            result[f"{tag}_{col}"] = f[:, col]
        for i, den in [
            (1, 0),
            (2, 1),
            (3, 1),
            (4, 3),
            (5, 3),
            (6, 3),
            (8, 3),
            (9, 1),
            (10, 0),
            (11, 10),
            (12, 0),
            (13, 10),
            (14, 0),
            (15, 1),
        ]:
            result[f"{tag}_norm{i}"] = f[:, i] / (f[:, den] + 1.0)
    # Activity density in symmetric time windows. Observation time is truncated at batch boundaries.
    rev = np.empty_like(idx)
    rev[idx] = np.arange(len(idx), dtype="i")
    loc = rev[m:]
    slot = dh[starts]
    clock = slot + uid[starts] * 200.0
    bid = b[loc]
    delta = clock[bid]
    cum = np.r_[0, np.cumsum(dur.clip(0, 1200), dtype="d")]
    ns = np.r_[0, np.cumsum(size)]
    for h in (1.75, 5.5, 24, 96):
        lo = np.searchsorted(clock, delta - h / 24)
        hi = np.searchsorted(clock, delta + h / 24, "right")
        for tag, beg, end in [("prev", lo, bid), ("next", bid + 1, hi)]:
            n = end - beg
            prefix = f"active_{tag}{int(h)}"
            result[prefix + "events"] = ns[end] - ns[beg]
            result[prefix + "bursts"] = n
            result[prefix + "occupied"] = (cum[end] - cum[beg]) / (n + 1.0)
            result[prefix + "spare"] = (n * 900 - cum[end] + cum[beg]) / 900.0
    return {key: np.asarray(v, "f") for key, v in result.items()}

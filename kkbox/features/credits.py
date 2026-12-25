"""Content neighbourhoods from credits, recording codes and titles."""

import numpy as np
from numba import njit, prange, set_num_threads

from kkbox.config import CACHE, EDGES
from kkbox.data.catalog import prepare_catalog
from kkbox.data.loader import batch, load
from kkbox.features.sequence import sequences


@njit(parallel=True)
def match(meta, off, ix, s, e, visit, y, r, m):
    out = np.zeros((len(s) - m, 5, 13), np.float32)
    for u in prange(len(off) - 1):
        for i in range(off[u], off[u + 1]):
            if ix[i] < m:
                continue
            a = meta[s[i]]
            z = out[ix[i] - m]
            for j in range(off[u], off[u + 1]):
                if visit[i] == visit[j] or s[i] == s[j]:
                    continue
                b = meta[s[j]]
                same = a[0] != 0 and a[0] == b[0]
                title = a[6] != 0 and a[6] == b[6]
                album = a[8] != 0 and a[8] == b[8] and abs(a[9] - b[9]) <= 15
                music = False
                cross = False
                for l in range(2, 6):
                    if a[l] != 0:
                        if a[l] == b[0] or a[l] == b[1]:
                            cross = True
                        if a[l] == b[2] or a[l] == b[3] or a[l] == b[4] or a[l] == b[5]:
                            music = True
                    if b[l] != 0 and (a[0] == b[l] or a[1] == b[l]):
                        cross = True
                if not (same or title or album or music or cross):
                    continue
                w = 1.0 / (1 + abs(ix[i] - ix[j]) / 700000.0)
                for k in range(5):
                    if k == 0 and not same:
                        continue
                    if k == 1 and not music:
                        continue
                    if k == 2 and not cross:
                        continue
                    if k == 3 and not album:
                        continue
                    if k == 4 and not title:
                        continue
                    a1 = z[k]
                    if ix[j] < m:
                        a1[0] += 1.0
                        a1[1] += w
                        a1[2] += w * r[j]
                        a1[3] += w * (e[i] == e[j])
                        a1[4] += w * r[j] * (e[i] == e[j])
                        a1[5] = max(a1[5], w * y[j])
                        a1[6] = max(a1[6], w * (1.0 - y[j]))
                    else:
                        h = 7 if j < i else 10
                        a1[h] += 1.0
                        a1[h + 1] += w
                        a1[h + 2] += w * y[j]
    return out


def credits(k, p, cache=CACHE):
    set_num_threads(8)
    meta = prepare_catalog()
    m = EDGES[k]
    u, s, e = batch(cache, k)

    def both(key, now):
        return np.r_[load(cache, "train_" + key)[:m], now]

    ix, uid, song, src, visit = sequences(both("user", u), both("song", s), both("source", e))
    # Ensure the historical and query sessions do not straddle the boundary.
    visit = 2 * visit + (ix >= m)
    off = np.r_[0, np.bincount(uid).cumsum()].astype("i")
    old = load(cache, "train_target")[:m]
    t = np.arange(m) // 100000 * 16 + load(cache, "train_source")[:m]
    y = np.r_[old, p].astype("f")[ix]
    dev = np.r_[old - np.bincount(t, old)[t] / np.bincount(t)[t], np.zeros(len(p))].astype("f")[ix]
    arr = match(meta, off, ix, song, src, visit, y, dev, m)
    v = np.zeros_like(u)
    v[ix[ix >= m] - m] = visit[ix >= m]
    out = {}
    for j, key in enumerate(("singer", "writer", "relation", "album", "title")):
        z = arr[:, j]
        for c in range(z.shape[1]):
            name = key if c <= 6 else "batch" + key
            out[f"{name}_{c}"] = z[:, c]
        for c, den in [(2, 1), (4, 3), (9, 8), (12, 11)]:
            name = key if c <= 6 else "batch" + key
            x = z[:, c] / (0.25 + z[:, den])
            out[f"{name}_ratio{c}"] = x
            out[f"{name}_visit{c}"] = (np.bincount(v, x)[v] / np.bincount(v)[v]).astype("f")
    return out

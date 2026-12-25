"""Exact cross-visit collaborative affinity. Exclude the focal listener in both populations."""

import numpy as np
from numba import njit, prange, set_num_threads

from kkbox.config import CACHE, EDGES
from kkbox.data.loader import batch, load
from kkbox.features.sequence import index, sequences


def population(rows, feedback, n_users, n_songs):
    ix, uid, s, e, v = sequences(*rows)
    start = np.r_[0, np.bincount(uid, minlength=n_users).cumsum()].astype("i")
    by, ptr = index(s, n_songs)
    return ix, uid, s, e, v, feedback[ix].astype("f"), start, by, ptr


@njit
def votes(s, pop, a, own, hist):
    ix, uid, song, src, seg, y, start, by, ptr = pop
    for idx in range(ptr[s], ptr[s + 1]):
        i = by[idx]
        if hist:
            own[uid[i]] = i
        u = uid[i]
        w = 10.0 / np.sqrt(50.0 + start[u + 1] - start[u])
        pos = y[i]
        for j in range(start[u], start[u + 1]):
            if seg[i] == seg[j]:
                continue
            t = song[j]
            if a[t, 0] != s:
                a[t, 0] = s
                for z in range(1, 7):
                    a[t, z] = 0.0
            a[t, 1] += 1
            a[t, 2] += w
            a[t, 3] += w * pos
            a[t, 4] += w * y[j]
            a[t, 5] += w * pos * y[j]
            a[t, 6] += w * (src[j] == 2 or src[j] == 3)


@njit(parallel=True)
def match(hist, cur, rates, njobs, hist_lookup, cur_lookup):
    hi, hu, hs, he, hv, hy, hb, ho, hp = hist
    qi, qu, qs, qe, qv, qy, qb, qo, qp = cur
    res = np.zeros((len(qs), 3, 13), np.float32)
    for job in prange(njobs):
        a = np.zeros((len(hp), 7), np.float32)
        own = np.full(len(hb), -1, np.int32)
        for s in range(1 + job, len(hp) - 1, njobs):
            if qp[s] == qp[s + 1] or hp[s + 1] - hp[s] + qp[s + 1] - qp[s] < 3:
                continue
            votes(s, hist, a, own, True)
            votes(s, cur, a, own, False)
            for idx in range(qp[s], qp[s + 1]):
                i = qo[idx]
                u = qu[i]
                h = own[u]
                ds = hp[s + 1] - hp[s] + qp[s + 1] - qp[s] - 1 - int(h >= 0)
                wt = 10.0 / np.sqrt(50.0 + qb[u + 1] - qb[u])
                wh = 10.0 / np.sqrt(50.0 + hb[u + 1] - hb[u])
                # Account for songs present in both user profiles.
                for part in range(2):
                    if part == 0:
                        lo, hi0 = hb[u], hb[u + 1]
                    else:
                        lo, hi0 = qb[u], qb[u + 1]
                    for j in range(lo, hi0):
                        if part == 1 and qv[i] == qv[j]:
                            continue
                        t = hs[j] if part == 0 else qs[j]
                        if t == s or a[t, 0] != s:
                            continue
                        old = j if part == 0 else -1
                        new = j if part == 1 else -1
                        if part == 0:
                            new = hist_lookup[j]
                        else:
                            old = cur_lookup[j]
                        remove_h = h >= 0 and old >= 0 and hv[old] != hv[h]
                        remove_q = new >= 0 and qv[i] != qv[new]
                        count = a[t, 1] - remove_h - remove_q
                        if count < 1:
                            continue
                        total = a[t, 2]
                        yes = a[t, 3]
                        other = a[t, 4]
                        both = a[t, 5]
                        local = a[t, 6]
                        if remove_h:
                            total -= wh
                            yes -= wh * hy[h]
                            other -= wh * hy[old]
                            both -= wh * hy[h] * hy[old]
                            local -= wh * (he[old] == 2 or he[old] == 3)
                        if remove_q:
                            total -= wt
                            yes -= wt * qy[i]
                            other -= wt * qy[new]
                            both -= wt * qy[i] * qy[new]
                            local -= wt * (qe[new] == 2 or qe[new] == 3)
                        dt = hp[t + 1] - hp[t] + qp[t + 1] - qp[t] - int(old >= 0) - int(new >= 0)
                        norm = np.sqrt((ds + 8.0) * (dt + 8.0))
                        sim = total / norm
                        # Penalize pairs expected simply from high exposure.
                        lift = sim / (1.0 + ds * dt / 15000.0) ** 0.5
                        adj = (yes - rates[s] * total) / (total + 5.0)
                        cov = (both - yes * other / (total + 1e-6)) / (total + 5.0)
                        pos = hy[j] if part == 0 else qy[j]
                        c = 0 if part == 0 else (1 if j < i else 2)
                        row = res[qi[i], c]
                        row[0] += sim
                        row[1] += lift
                        row[2] = max(row[2], lift)
                        row[3] = max(row[3], sim)
                        row[4] += lift * pos
                        row[5] = max(row[5], lift * pos)
                        row[6] = max(row[6], lift * (1.0 - pos))
                        row[7] += lift * adj
                        row[8] += lift * cov * (pos - 0.5)
                        row[9] += lift * local / (total + 3.0)
                        row[10] = max(row[10], total / (dt + 10.0))
                        row[11] += lift * lift
                        row[12] += lift * lift * pos
            for idx in range(hp[s], hp[s + 1]):
                own[hu[ho[idx]]] = -1
    return res


def affinity(k, p, cache=CACHE, lookback=3300000):
    set_num_threads(8)
    stop = EDGES[k]
    start = max(0, stop - lookback)
    old = tuple(load(cache, "train_" + field)[start:stop] for field in ("user", "song", "source"))
    now = batch(cache, k)
    ns = len(load(cache, "artist_name"))
    nu = len(load(cache, "reg"))
    y = load(cache, "train_target")[start:stop]
    hist = population(old, y, nu, ns)
    cur = population(now, p, nu, ns)
    # Build a one-to-one alignment for the rare overlaps in this time range.
    h = hist[1].astype("int64") * ns + hist[2]
    q = cur[1].astype("int64") * ns + cur[2]
    _, a, b = np.intersect1d(h, q, return_indices=True, assume_unique=True)
    oldmap = np.full(len(h), -1, "i")
    newmap = np.full(len(q), -1, "i")
    oldmap[a] = b
    newmap[b] = a
    rates = (
        np.bincount(hist[2], hist[5], minlength=ns) + np.bincount(cur[2], cur[5], minlength=ns) + 2
    ) / (np.diff(hist[-1]) + np.diff(cur[-1]) + 4)
    z = match(hist, cur, rates, 8, oldmap, newmap)
    ii = cur[0]
    visit = np.empty_like(ii)
    visit[ii] = cur[4]
    out = {}
    for j, name in enumerate(("history", "past", "future")):
        block = z[:, j, :]
        for col in range(block.shape[1]):
            x = block[:, col]
            if col in (4, 7, 8, 9):
                x = x / (block[:, 1] + 0.05)
            if col == 12:
                x = x / (block[:, 11] + 0.001)
            out[f"{name}_{col}"] = x
            if col in (1, 2, 4, 5, 7, 12):
                for key, ids in [("item", now[1]), ("visit", visit)]:
                    avg = np.bincount(ids, x)[ids] / np.bincount(ids)[ids]
                    out[f"{name}_{col}_{key}"] = ((x - avg) / (0.05 + abs(avg))).astype("f")
    return out


def recent(k, p):
    return affinity(k, p, lookback=950000)

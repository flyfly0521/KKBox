"""Search older listening sequences for links to the listener's other visits."""

import numpy as np
from numba import njit

from kkbox.config import EDGES
from kkbox.data.loader import batch, load
from kkbox.features.sequence import index, sequences, update


@njit
def query(ref, cur, refidx, curidx, prob, artist, left, right, nusers):
    _hi, hu, hs, _he, hv = ref
    qi, qu, qs, qe, qv = cur
    hb, hp = refidx
    qb, qp = curidx
    x = np.zeros((len(hp), 6), np.float32)
    own = np.full(nusers, -1, np.int32)
    res = np.zeros((len(qi), 42), np.float32)
    for s in range(1, len(hp) - 1):
        if qp[s] == qp[s + 1] or hp[s] == hp[s + 1]:
            continue
        for z in range(hp[s], hp[s + 1]):
            h = hb[z]
            own[hu[h]] = h
            update(x, s, h, hs, hv, 1.0)
        for z in range(qp[s], qp[s + 1]):
            i = qb[z]
            h = own[qu[i]]
            # A few users occur with the same song in both train and test.
            # Their own history must never count as independent support.
            duplicate = h >= 0 and hs[h] == s
            if duplicate:
                update(x, s, h, hs, hv, -1.0)
            ds = hp[s + 1] - hp[s] - int(duplicate)
            row = res[qi[i]]
            prev = -1
            run = -1
            runvalue = 0.0
            for j in range(left[i], right[i]):
                t = qs[j]
                if i == j or x[t, 0] != s or x[t, 1] < 0.5:
                    continue
                dt = hp[t + 1] - hp[t]
                count = x[t, 1]
                norm = np.sqrt((dt + 4.0) * (ds + 4.0))
                sim = count / norm
                close = (x[t, 2] + x[t, 3]) / norm
                direct = (x[t, 4] + x[t, 5]) / norm
                if qv[j] == qv[i]:
                    row[0] += sim
                    row[1] = max(row[1], close)
                    if abs(i - j) == 1:
                        row[2 if j < i else 3] = x[t, 4 if j < i else 5] / norm
                    continue
                if run != qv[j]:
                    runvalue = 0.0
                    run = qv[j]
                runvalue += sim
                c = 4 if j < i else 23
                row[c] += 1
                row[c + 1] += sim
                row[c + 2] = max(row[c + 2], sim)
                row[c + 3] += close
                row[c + 4] = max(row[c + 4], close)
                row[c + 5] = max(row[c + 5], direct)
                row[c + 6] = max(row[c + 6], count / (dt + 6.0))
                row[c + 7] = max(row[c + 7], count / (ds + 6.0))
                row[c + 8] = max(row[c + 8], runvalue)
                row[c + 9] = max(row[c + 9], sim * (artist[s] != artist[t]))
                row[c + 10] = max(row[c + 10], sim * (qe[i] != qe[j]))
                row[c + 11] += sim * prob[j]
                row[c + 12] = max(row[c + 12], sim * prob[j])
                row[c + 13] = max(row[c + 13], sim * (1 - prob[j]))
                row[c + 14] += sim * (qe[j] == 2 or qe[j] == 3)
                row[c + 15] = max(row[c + 15], sim / (1.0 + abs(qi[i] - qi[j]) / 100000.0))
                if prev >= 0 and qv[prev] == qv[j]:
                    a = qs[prev]
                    w = (hp[a + 1] - hp[a] + 4.0) * (dt + 4.0)
                    bridge = np.sqrt(max(x[a, 2] * x[t, 3], 0.0) / np.sqrt(w)) / (np.sqrt(ds + 4.0))
                    row[c + 16] = max(row[c + 16], bridge)
                    if j - prev == 1:
                        row[c + 17] = max(
                            row[c + 17],
                            np.sqrt(max(x[a, 4] * x[t, 5], 0.0) / np.sqrt(w)) / np.sqrt(ds + 4.0),
                        )
                        row[c + 18] = max(
                            row[c + 18],
                            np.sqrt(max(x[a, 3] * x[t, 2], 0.0) / np.sqrt(w)) / np.sqrt(ds + 4.0),
                        )
                prev = j
            if duplicate:
                update(x, s, h, hs, hv, 1.0)
        for z in range(hp[s], hp[s + 1]):
            own[hu[hb[z]]] = -1
    return res


def links(cache, k, p):
    u, s, e = batch(cache, k)
    current = sequences(u, s, e)
    old = sequences(
        *(load(cache, "train_" + field)[: EDGES[k]] for field in ("user", "song", "source"))
    )
    artist = load(cache, "artist_name")
    i, uid, song, _, vis = current
    n = np.bincount(uid)
    end = n.cumsum().astype(np.int32)
    left = (end - n).astype(np.int32)[uid]
    right = end[uid]
    res = query(
        old,
        current,
        index(old[2], len(artist)),
        index(song, len(artist)),
        p[i],
        artist,
        left,
        right,
        max(old[1].max(), uid.max()) + 1,
    )
    names = ["within", "maxnear", "incoming", "outgoing"]
    names += [
        f"{side}_{field}"
        for side in ("past", "future")
        for field in (
            "n",
            "sim",
            "best",
            "near",
            "closest",
            "direct",
            "given_other",
            "given_song",
            "visit",
            "artist",
            "entry",
            "weighted",
            "likely",
            "unlikely",
            "local",
            "recent",
            "between",
            "bridge",
            "reverse",
        )
    ]
    out = {"peer_" + name: res[:, j] for j, name in enumerate(names)}
    # How unusual is the support compared with the rest of this visit?
    inv = np.empty_like(vis)
    inv[i] = vis
    for j, name in enumerate(names):
        if j >= 4 and (j - 4) % 19 in (1, 2, 4, 5, 8, 9, 11, 16, 17):
            x = res[:, j]
            for tag, group in (("visit", inv), ("item", s)):
                avg = np.bincount(group, x)[group] / np.bincount(group)[group]
                out["contrast_" + name + "_" + tag] = ((x - avg) / (0.03 + avg)).astype("f")
    return out

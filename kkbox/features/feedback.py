"""Look up the listener's other songs, then read feedback strictly before the cutoff."""

import numpy as np
from numba import njit

from kkbox.config import EDGES
from kkbox.data.loader import batch, load
from kkbox.features.sequence import index, sequences, update


@njit
def collect(old, current, target_index, old_index, left, right, artist, label, adj):
    hi, hu, hs, he, hv = old
    qi, qu, qs, qe, qv = current
    ib, ip = target_index
    hb, hp = old_index
    info = np.zeros((len(hp), 6), np.float32)
    res = np.zeros((len(qs), 36), np.float32)
    own = np.full(len(left), -1, np.int32)
    for s in range(1, len(ip) - 1):
        if ip[s] == ip[s + 1]:
            continue
        for idx in range(hp[s], hp[s + 1]):
            h = hb[idx]
            own[hu[h]] = h
            update(info, s, h, hs, hv, 1.0)
        # Query-batch votes are unlabelled. Remove the focal listener below.
        for idx in range(ip[s], ip[s + 1]):
            update(info, s, ib[idx], qs, qv, 1.0)
        for idx in range(ip[s], ip[s + 1]):
            i = ib[idx]
            row = res[qi[i]]
            u = qu[i]
            h = own[u]
            update(info, s, i, qs, qv, -1.0)
            if h >= 0:
                update(info, s, h, hs, hv, -1.0)
            scale = hp[s + 1] - hp[s] + ip[s + 1] - ip[s] + 3.0 - int(h >= 0)
            # Scan backwards, using the most recent match when similarities tie.
            for j in range(right[u] - 1, left[u] - 1, -1):
                t = hs[j]
                if s == t:
                    continue
                similar = info[t, 0] == s and info[t, 1] > 0.5
                same = artist[s] != 0 and artist[s] == artist[t]
                if not similar and not same:
                    continue
                age = len(hs) + qi[i] - hi[j]
                source = he[j] == qe[i]
                v = adj[j]
                w = 1.0 / (1.0 + age / 650000.0)
                for c in range(3):
                    if c == 0:
                        if not same:
                            continue
                        weight = 1.0
                    else:
                        if not similar:
                            continue
                        if c == 1:
                            weight = info[t, 1]
                        else:
                            weight = info[t, 2] + info[t, 3] + 2.0 * (info[t, 4] + info[t, 5])
                        weight /= np.sqrt(scale * (hp[t + 1] - hp[t] + ip[t + 1] - ip[t] + 3.0))
                    z = c * 12
                    row[z] += weight
                    row[z + 1] += weight * label[j]
                    row[z + 2] += weight * v
                    row[z + 3] += weight * w
                    row[z + 4] += weight * w * v
                    row[z + 5] += weight * w * source
                    row[z + 6] += weight * w * source * v
                    if weight > row[z + 7]:
                        row[z + 7] = weight
                        row[z + 8] = v
                        row[z + 9] = w
                    row[z + 10 + int(label[j])] = max(row[z + 10 + int(label[j])], weight * w)
            update(info, s, i, qs, qv, 1.0)
            if h >= 0:
                update(info, s, h, hs, hv, 1.0)
        for idx in range(hp[s], hp[s + 1]):
            own[hu[hb[idx]]] = -1
    return res


def retrieval(cache, k, p):
    cur = sequences(*batch(cache, k))
    old = sequences(
        *(load(cache, "train_" + field)[: EDGES[k]] for field in ("user", "song", "source"))
    )
    hi, hu, hs, he, _hv = old
    qi, qu, qs, _qe, qv = cur
    length = max(hu.max(), qu.max()) + 1
    bounds = np.r_[0, np.bincount(hu, minlength=length).cumsum()].astype(np.int32)
    y = load(cache, "train_target")[: EDGES[k]][hi]
    group = hi // 100000 * 16 + he
    adj = y - np.bincount(group, y)[group] / np.bincount(group)[group]
    artist = load(cache, "artist_name")
    feat = collect(
        old,
        cur,
        index(qs, len(artist)),
        index(hs, len(artist)),
        bounds[:-1],
        bounds[1:],
        artist,
        y,
        adj,
    )
    out = {}
    v = np.empty_like(qv)
    v[qi] = qv
    n = np.bincount(v)[v]
    for c, name in enumerate(("artist", "corr", "edge")):
        x = feat[:, 12 * c : 12 * c + 12]
        prior = 1 if c == 0 else 0.04
        for token, col in zip(
            (
                "sum",
                "replayed",
                "center",
                "recency",
                "weighted",
                "entry",
                "same",
                "peak",
                "value",
                "age",
                "skip",
                "like",
            ),
            x.T,
        ):
            out[name + "_" + token] = col
        for j, den in ((2, 0), (4, 3), (6, 5)):
            val = x[:, j] / (x[:, den] + prior)
            out[f"{name}_adjusted{j}"] = val
            avg = np.bincount(v, val)[v] / n
            out[f"{name}_session{j}"] = avg.astype("f")
            out[f"{name}_relative{j}"] = (val - avg).astype("f")
    return out

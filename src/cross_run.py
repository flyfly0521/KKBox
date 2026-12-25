"""Exact item co-listening across visits. Uses only the current query's IDs and entries."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit

NAMES = [
    "total",
    "degree",
    "shared",
    "near_count",
    "far_count",
    "common",
    "near",
    "far",
    "near_max",
    "far_max",
    "cos_max",
    "confidence",
    "earlier",
    "later",
    "earlier_near",
    "later_near",
    "different_artist",
    "different_entry",
    "library",
    "same_artist",
    "mix",
    "visit_hits",
    "best_gap",
    "best_future_gap",
    "best_past_gap",
    "best_shift",
    "best_artist",
    "best_near",
    "best_later",
    "within_max",
    "within_mean",
    "same_visit",
]


@njit
def across(ix, song, session, source, artist, start, end, by_song, ptr):
    # For a fixed song s, each listener votes once for every other song t in
    # their profile. Reuse three O(number of songs) arrays, resetting by stamp.
    n = len(ix)
    feat = np.zeros((n, 32), np.float32)
    stamp = np.full(len(ptr), -1, np.int32)
    co = np.zeros(len(ptr), np.int32)
    near = np.zeros(len(ptr), np.int32)
    for s in range(len(ptr) - 1):
        ds = ptr[s + 1] - ptr[s]
        if ds < 2:
            continue
        for h in range(ptr[s], ptr[s + 1]):
            i = by_song[h]
            for j in range(start[i], end[i]):
                t = song[j]
                if stamp[t] != s:
                    stamp[t] = s
                    co[t] = near[t] = 0
                co[t] += 1
                near[t] += session[i] == session[j]
        for h in range(ptr[s], ptr[s + 1]):
            i = by_song[h]
            last_visit = -1
            past = future = 0.0
            for j in range(start[i], end[i]):
                if i == j:
                    continue
                t = song[j]
                same = session[i] == session[j]
                others = co[t] - 1
                if not same:
                    feat[i, 0] += 1
                if others < 1:
                    continue
                dt = ptr[t + 1] - ptr[t]
                inv = 1.0 / np.sqrt((ds + 4.0) * (dt + 4.0))
                cos = others * inv
                if same:
                    feat[i, 29] = max(feat[i, 29], cos)
                    feat[i, 30] += cos
                    feat[i, 31] += 1
                    continue
                # i and j come from different visits, so self contributed only
                # to co, never to near. Both signals now exclude the focal user.
                a, b = near[t] * inv, (others - near[t]) * inv
                feat[i, 1] += 1
                feat[i, 2] += others >= 3
                feat[i, 3] += a > 0
                feat[i, 4] += b > 0
                feat[i, 5] += cos
                feat[i, 6] += a
                feat[i, 7] += b
                feat[i, 8] = max(feat[i, 8], a)
                feat[i, 9] = max(feat[i, 9], b)
                feat[i, 11] = max(feat[i, 11], others / (dt + 4.0))
                feat[i, 12 + (j > i)] += cos
                feat[i, 14 + (j > i)] += a
                if artist[t] != artist[s]:
                    feat[i, 16] = max(feat[i, 16], cos)
                else:
                    feat[i, 19] = max(feat[i, 19], cos)
                if source[i] != source[j]:
                    feat[i, 17] = max(feat[i, 17], cos)
                if source[j] == 2 or source[j] == 3:
                    feat[i, 18] = max(feat[i, 18], cos)
                if session[j] != last_visit:
                    feat[i, 21] += 1
                    last_visit = session[j]
                gap = abs(ix[j] - ix[i])
                if cos > feat[i, 10]:
                    feat[i, 10] = cos
                    feat[i, 22] = gap
                    feat[i, 25] = source[i] != source[j]
                    feat[i, 26] = artist[t] == artist[s]
                    feat[i, 27] = a / cos
                    feat[i, 28] = j > i
                if j > i and cos > future:
                    future = cos
                    feat[i, 23] = gap
                if j < i and cos > past:
                    past = cos
                    feat[i, 24] = gap
            feat[i, 20] = feat[i, 6] / (0.01 + feat[i, 5])
            feat[i, 30] /= max(1.0, feat[i, 31])
    return feat


def calculate(u, s, e, artist):
    if len(np.unique(u.astype("int64") * len(artist) + s)) != len(s):
        raise ValueError("A user may listen to each candidate only once in the batch")
    ix = np.argsort(u, kind="stable").astype(np.int32)
    start = np.r_[0, 1 + np.flatnonzero(np.diff(u[ix]))].astype(np.int32)
    end = np.r_[start[1:], len(ix)].astype(np.int32)
    size = end - start
    session = np.cumsum(np.r_[True, (np.diff(u[ix]) != 0) | (np.diff(ix) > 3500)], dtype=np.int32)
    ptr = np.r_[0, np.cumsum(np.bincount(s))].astype(np.int32)
    songs = s[ix]
    by_song = np.argsort(songs, kind="stable").astype(np.int32)
    z = across(
        ix, songs, session, e[ix], artist, np.repeat(start, size), np.repeat(end, size), by_song, ptr
    )
    inv = np.empty_like(ix)
    inv[ix] = np.arange(len(s))
    return z, inv, session[inv]


def build(c, out, f):
    begin = time.monotonic()

    def load(k):
        return np.load(c / (k + ".npy"), mmap_mode="r")

    edges = json.loads((c / "features.json").read_text())["edges"]

    def query(k):
        return load("test_" + k) if f == 5 else load("train_" + k)[edges[f] : edges[f + 1]]

    u, s, e = map(query, ("msno", "song_id", "source_type"))
    z, inv, visit = calculate(u, s, e, load("artist"))
    vec, cols = [], []

    def put(name, value):
        x = value.astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError(name)
        x -= x.mean(dtype=np.float64)
        x *= 25 / max(0.0001, x.std(dtype=np.float64))
        vec.append(np.clip(np.rint(x), -125, 125).astype(np.int8))
        cols.append("cross_" + name)

    for j, label in enumerate(NAMES):
        v = z[:, j][inv]
        if j in (22, 23, 24):
            v = np.log1p(v)
        elif j not in (20, 25, 26, 27, 28):
            v = np.log1p(10 * v)
        put(label, v)
        if j in (3, 6, 8, 9, 10, 16, 18, 21):
            for kind, group in [("song", s), ("visit", visit), ("user", u)]:
                avg = (np.bincount(group, weights=v) / np.maximum(1, np.bincount(group)))[group]
                put(kind + "_" + label, avg)
    np.save(out / f"cross{f}.npy", np.column_stack(vec))
    (out / "cross_columns.json").write_text(json.dumps(cols, indent=2))
    print("cross", f, len(s), len(cols), round(time.monotonic() - begin, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        build(args.cache, args.out, fold)

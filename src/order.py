"""Directional affinity for songs heard across visits by a query listener."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit


@njit
def direction(ix, songs, session, entry, start, end, by_song, ptr):
    # The current listener's two songs are in distinct visits. The lookup
    # uses exclusively pairs that other listeners heard within one visit.
    out = np.zeros((len(ix), 2, 18), np.float32)
    stamp = np.full(len(ptr), -1, np.int32)
    counts = np.zeros((len(ptr), 6), np.int32)
    for s in range(len(ptr) - 1):
        ds = ptr[s + 1] - ptr[s]
        if ds < 2:
            continue
        for h in range(ptr[s], ptr[s + 1]):
            i = by_song[h]
            for j in range(start[i], end[i]):
                if i == j or session[i] != session[j]:
                    continue
                t = songs[j]
                if stamp[t] != s:
                    stamp[t] = s
                    for k in range(6):
                        counts[t, k] = 0
                d = int(j > i)
                counts[t, d] += 1
                if abs(j - i) <= 4:
                    counts[t, d + 2] += 1
                if abs(j - i) == 1:
                    counts[t, d + 4] += 1
        for h in range(ptr[s], ptr[s + 1]):
            i = by_song[h]
            last = -1
            for j in range(start[i], end[i]):
                t = songs[j]
                if session[i] == session[j] or stamp[t] != s:
                    continue
                d = int(j > i)
                row = out[i, d]
                dt = ptr[t + 1] - ptr[t]
                inv = 1.0 / np.sqrt((ds + 3.0) * (dt + 3.0))
                weight = (counts[t, 0] + counts[t, 1]) * inv
                for k in range(3):
                    same = counts[t, 2 * k + d] * inv
                    reverse = counts[t, 2 * k + 1 - d] * inv
                    row[2 * k] = max(row[2 * k], same)
                    row[2 * k + 1] = max(row[2 * k + 1], reverse)
                    row[6 + 2 * k] += same
                    row[7 + 2 * k] += reverse
                if last != session[j]:
                    row[12] += 1
                    last = session[j]
                if entry[i] == entry[j]:
                    row[13] += weight
                if entry[j] in (2, 3):
                    row[14] += weight
                row[15] = max(row[15], (counts[t, 0] + counts[t, 1]) / (ds + 3.0))
                row[16] = max(row[16], (counts[t, 0] + counts[t, 1]) / (dt + 3.0))
                row[17] += weight / np.sqrt(1 + abs(ix[i] - ix[j]) / 50000.0)
    return out


def build(c, out, f):
    now = time.monotonic()
    edges = json.loads((c / "features.json").read_text())["edges"]

    def query(k):
        if f == 5:
            return np.load(c / f"test_{k}.npy", mmap_mode="r")
        return np.load(c / f"train_{k}.npy", mmap_mode="r")[edges[f] : edges[f + 1]]

    u, s, e = map(query, ("msno", "song_id", "source_type"))
    if len(np.unique(u.astype(np.int64) * (int(s.max()) + 1) + s)) != len(s):
        raise ValueError("Duplicate listener-song pair")
    ix = np.argsort(u, kind="stable").astype(np.int32)
    begin = np.r_[0, 1 + np.flatnonzero(np.diff(u[ix]))].astype(np.int32)
    end = np.r_[begin[1:], len(ix)].astype(np.int32)
    size = end - begin
    session = np.cumsum(np.r_[True, (np.diff(u[ix]) != 0) | (np.diff(ix) > 3500)], dtype=np.int32)
    ptr = np.r_[0, np.cumsum(np.bincount(s))].astype(np.int32)
    by_song = np.argsort(s[ix], kind="stable").astype(np.int32)
    z = direction(ix, s[ix], session, e[ix], np.repeat(begin, size), np.repeat(end, size), by_song, ptr)
    inv = np.empty_like(ix)
    inv[ix] = np.arange(len(s))
    vec, cols = [], []

    def put(name, x):
        x = x.astype("f")
        if not np.isfinite(x).all():
            raise ValueError(name)
        x -= x.mean(dtype=np.float64)
        x *= 25 / max(0.0001, x.std(dtype=np.float64))
        vec.append(np.clip(np.rint(x), -125, 125).astype(np.int8))
        cols.append("order_" + name)

    names = [
        a + "_" + b + "_" + d
        for a in ("max", "sum")
        for b in ("all", "four", "one")
        for d in ("aligned", "reversed")
    ] + ["visits", "same_entry", "library", "source", "destination", "decay"]
    for d, side in enumerate(("past", "future")):
        for k, name in enumerate(names):
            v = np.log1p(100 * z[:, d, k][inv])
            put(side + "_" + name, v)
            if k in (0, 1, 4, 5, 12, 14, 17):
                for group, key in [("visit", session[inv]), ("song", s)]:
                    avg = (np.bincount(key, weights=v) / np.maximum(1, np.bincount(key)))[key]
                    put(side + "_" + group + "_" + name, avg)
    np.save(out / f"order{f}.npy", np.column_stack(vec))
    (out / "order_columns.json").write_text(json.dumps(cols, indent=2))
    print("order", f, len(s), len(cols), round(time.monotonic() - now, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        build(args.cache, args.out, fold)

"""Reconstruct shared playlist fragments from unlabeled, same-entry runs.

For a listener, use other listeners' runs as candidate templates. A template
must intersect this listener's collection in at least three distinct songs.
The candidate is observed only once. Look for an earlier or later run in which
the other matched songs surround its position in the template.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit

LOCAL = [
    "templates",
    "overlap",
    "fraction",
    "same_run",
    "same_share",
    "ordered3",
    "exact3",
    "reversed3",
    "both_sides",
    "same_source",
    "strong",
    "best_run",
    "run_count",
    "match_weight",
    "contiguous",
    "other_source",
]
SIDE = [
    "votes",
    "near_votes",
    "both",
    "ordered",
    "gap_one",
    "direct",
    "reverse",
    "tight",
    "jump",
    "max_hits",
    "best_share",
    "max_density",
    "best_weight",
    "mass",
    "same_entry",
    "library",
    "new_entry",
    "other_gap",
    "inside_gap",
    "nearby",
    "earlier_in_list",
    "later_in_list",
    "max_inversions",
    "matched_twice",
]
NAMES = ["fragment_" + k for k in LOCAL] + [side + "_" + k for side in ("past", "future") for k in SIDE]


@njit
def matches(ix, user, song, entry, run, begin, end, by_song, ptr, run_len, min_hits):
    # A temporary linked list per template holds only the intersections with
    # the current listener. Each template slot has at most one match per user.
    n = len(ix)
    z = np.zeros((n, 64), np.float32)
    head = np.full(len(run_len), -1, np.int32)
    count = np.zeros(len(run_len), np.int32)
    touched = np.empty(len(run_len), np.int32)
    link = np.empty(n, np.int32)
    who = np.empty(n, np.int32)
    positions = np.empty(run_len.max(), np.int32)
    for h in range(len(begin)):
        used = 0
        # Insert backwards so each template's linked list is in focal order.
        for i in range(end[h] - 1, begin[h] - 1, -1):
            s = song[i]
            for j in range(ptr[s], ptr[s + 1]):
                p = by_song[j]
                t = run[p]
                if user[i] == user[p] or run_len[t] < min_hits:
                    continue
                if count[t] == 0:
                    touched[used] = t
                    used += 1
                link[p] = head[t]
                who[p] = i
                head[t] = p
                count[t] += 1
        for v in range(used):
            t = touched[v]
            m = count[t]
            p = head[t]
            count[t] = 0
            head[t] = -1
            if m < min_hits:
                continue
            size = run_len[t]
            nr = 0
            for k in range(m):
                positions[k] = p
                if k == 0 or run[who[p]] != run[who[positions[k - 1]]]:
                    nr += 1
                p = link[p]
            for k in range(m):
                p = positions[k]
                i = who[p]
                row = z[i]
                row[0] += 1
                row[1] = max(row[1], m)
                row[2] = max(row[2], m / size)
                row[9] += entry[p] == entry[i]
                row[10] += m >= 5
                row[12] = max(row[12], nr)
                row[13] += (m - 1) / (size + 3.0)
                row[15] += entry[p] != entry[i]
                # The matched songs are contiguous in this list by focal run.
                start = 0
                while start < m:
                    a = who[positions[start]]
                    stop = start + 1
                    while stop < m and run[who[positions[stop]]] == run[a]:
                        stop += 1
                    hits = stop - start
                    if run[a] == run[i]:
                        row[3] = max(row[3], hits)
                        row[4] = max(row[4], hits / run_len[run[i]])
                        if hits >= 3:
                            row[11] = max(row[11], hits / np.sqrt(size * run_len[run[i]]))
                            left, right = 0, 0
                            exact, ordered, rev = False, False, False
                            for b in range(start, stop):
                                j = positions[b]
                                left += j < p
                                right += j > p
                            for b in range(max(start, k - 2), min(stop - 2, k + 1)):
                                x, y, w = positions[b], positions[b + 1], positions[b + 2]
                                if x < y < w:
                                    ordered = True
                                    if w - x == 2 and who[w] - who[x] == 2:
                                        exact = True
                                if w < y < x:
                                    rev = True
                            row[5] += ordered
                            row[6] += exact
                            row[7] += rev
                            row[8] += left > 0 and right > 0
                            row[14] += who[positions[stop - 1]] - a + 1 == hits
                    elif hits >= 2:
                        # A coherent group of at least two anchors in a distinct
                        # run can infer a missing song in the template, without
                        # knowing whether that song actually played again.
                        d = 16 if a < i else 40
                        prev, nxt = -1, -1
                        inversions = 0
                        for b in range(start, stop):
                            j = positions[b]
                            if j < p and j > prev:
                                prev = j
                            if j > p and (nxt < 0 or j < nxt):
                                nxt = j
                            if b > start and j < positions[b - 1]:
                                inversions += 1
                        weight = hits / np.sqrt((size + 2.0) * (run_len[run[a]] + 2.0))
                        row[d] += 1
                        row[d + 1] += (prev == p - 1 and prev >= 0) or nxt == p + 1
                        if prev >= 0 and nxt >= 0:
                            row[d + 2] += 1
                            row[d + 3] += who[prev] < who[nxt]
                            row[d + 4] += nxt - prev == 2
                            row[d + 5] += nxt - prev == 2 and who[nxt] - who[prev] == 1
                            row[d + 6] += who[prev] > who[nxt]
                            row[d + 7] += abs(who[nxt] - who[prev]) == 1
                            row[d + 8] = max(
                                row[d + 8], 1.0 / ((nxt - prev - 1) * abs(who[nxt] - who[prev]))
                            )
                            row[d + 18] = max(row[d + 18], 1.0 / (1 + abs(ix[a] - ix[i]) / 50000.0))
                        row[d + 9] = max(row[d + 9], hits)
                        row[d + 10] = max(row[d + 10], hits / size)
                        row[d + 11] = max(row[d + 11], hits / run_len[run[a]])
                        row[d + 12] = max(row[d + 12], weight)
                        row[d + 13] += weight
                        row[d + 14] += entry[i] == entry[a]
                        row[d + 15] += entry[a] == 2 or entry[a] == 3
                        row[d + 16] += entry[p] == entry[a]
                        row[d + 17] = max(row[d + 17], 1.0 / (1 + abs(ix[a] - ix[i]) / 50000.0))
                        row[d + 19] += abs(ix[a] - ix[i]) <= 3500
                        row[d + 20] += prev < 0
                        row[d + 21] += nxt < 0
                        row[d + 22] = max(row[d + 22], inversions / (hits - 1))
                        row[d + 23] += nr >= 3
                    start = stop
    return z


def layout(u, s, e):
    if len(np.unique(u.astype(np.int64) * (int(s.max()) + 1) + s)) != len(s):
        raise ValueError("Expected one row per listener-song pair in each batch")
    ix = np.argsort(u, kind="stable").astype("i")
    inv = np.empty_like(ix)
    inv[ix] = np.arange(len(ix))
    user, song, entry = u[ix], s[ix], e[ix]
    border = np.r_[True, np.diff(user) != 0]
    begin = np.flatnonzero(border).astype("i")
    end = np.r_[begin[1:], len(ix)].astype("i")
    splits = border | np.r_[True, (np.diff(ix) > 3500) | (np.diff(entry) != 0)]
    run = np.cumsum(splits, dtype=np.int32) - 1
    by_song = np.argsort(song, kind="stable").astype("i")
    ptr = np.r_[0, np.cumsum(np.bincount(song))].astype("i")
    sizes = np.bincount(run).astype("i")
    return inv, (ix, user, song, entry, run, begin, end, by_song, ptr, sizes)


def query(c, f):
    edges = json.loads((c / "features.json").read_text())["edges"]

    def get(name):
        if f == 5:
            return np.load(c / f"test_{name}.npy", mmap_mode="r")
        return np.load(c / f"train_{name}.npy", mmap_mode="r")[edges[f] : edges[f + 1]]

    return tuple(map(get, ("msno", "song_id", "source_type")))


def quantize(x):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature")
    x = x.astype("f")
    x -= x.mean(dtype=np.float64)
    x *= 25 / max(0.0001, x.std(dtype=np.float64))
    return np.rint(x).clip(-125, 125).astype(np.int8)


def build(c, out, f):
    t0 = time.monotonic()
    u, s, e = query(c, f)
    inv, inputs = layout(u, s, e)
    z = matches(*inputs, 3)
    print("intersections", f, round(time.monotonic() - t0, 1), flush=True)
    run = inputs[4][inv]
    del inputs
    stats = dict(rows=len(s), segments=int(run.max() + 1))
    flags = []
    for name, k in [
        ("matched", 0),
        ("ordered3", 5),
        ("exact3", 6),
        ("past", 16),
        ("future", 40),
        ("bridge", 42),
        ("direct", 45),
    ]:
        flag = z[inv, k] > 0
        stats[name] = int(flag.sum())
        flags.append(flag)
    np.save(out / f"flags{f}.npy", np.column_stack(flags))
    stats["flag_names"] = ["matched", "ordered3", "exact3", "past", "future", "bridge", "direct"]
    (out / f"coverage{f}.json").write_text(json.dumps(stats, indent=2))
    cols, vec = [], []

    def put(name, x):
        cols.append(name)
        vec.append(quantize(x))

    for k, name in enumerate(NAMES):
        v = np.log1p(z[inv, k] * 3)
        put(name, v)
        if k in (0, 5, 6, 16, 18, 40, 42, 45, 52):
            for key, group in [("segment", run), ("song", s)]:
                mean = (np.bincount(group, weights=v) / np.maximum(np.bincount(group), 1))[group]
                put(name + "_" + key, mean)
    np.save(out / f"playlist{f}.npy", np.column_stack(vec))
    (out / "playlist_columns.json").write_text(json.dumps(cols, indent=2))
    print("playlist", f, len(cols), stats, round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for f in args.folds:
        build(args.cache, args.out, f)

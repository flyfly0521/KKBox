"""Reconstruct alternative paths between the same two playlist anchors.

Each query run contributes adjacent anchor pairs A,C. Candidate paths A,...,C
of length <= 12 come from other users. For each internal B which the listener
also heard, estimate how likely it is to occupy the gap, whether alternative
paths skip B, and how much of the surrounding context supports the alignment.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit
from playlist import layout, quantize, query

FIELDS = [
    "gaps",
    "votes",
    "prob",
    "adjacent",
    "exact",
    "short",
    "lead",
    "lag",
    "pre",
    "post",
    "aligned",
    "context",
    "max_span",
    "length",
    "entry",
    "local",
    "skip_votes",
    "skip_ratio",
    "alternative",
    "gap_distance",
    "confidence",
    "agreement",
    "same_source",
    "share",
    "unique",
    "gap_close",
    "within",
    "suffix",
    "common",
    "excess",
]


@njit
def alternatives(ix, user, song, entry, run, begin, end, by_song, ptr, sizes, limit):
    n = len(song)
    out = np.zeros((n, 2, 30), np.float32)
    # For each left anchor, keep a map of right anchors for which a query
    # actually exists. Use a linked list of all candidate paths for each gap.
    marked = np.full(len(ptr), -1, np.int32)
    head = np.full(len(ptr), -1, np.int32)
    qsong = np.full(len(ptr), -1, np.int32)
    owner = np.empty(n, np.int32)
    for h in range(len(begin)):
        for i in range(begin[h], end[h]):
            owner[i] = h
    capacity = (ptr[1:] - ptr[:-1]).max() * limit + 1
    origin = np.empty(capacity, np.int32)
    distance = np.empty(capacity, np.int32)
    link = np.empty(capacity, np.int32)
    vals = np.zeros((len(ptr), 10), np.float32)
    hit = np.empty(len(ptr), np.int32)
    for s in range(len(ptr) - 1):
        if ptr[s + 1] - ptr[s] < 2:
            continue
        for j in range(ptr[s], ptr[s + 1]):
            a = by_song[j]
            if a + 1 < n and run[a] == run[a + 1]:
                t = song[a + 1]
                marked[t] = s
                head[t] = -1
        m = 0
        for j in range(ptr[s], ptr[s + 1]):
            p = by_song[j]
            for q in range(p + 1, min(p + limit + 1, n)):
                if run[p] != run[q]:
                    break
                t = song[q]
                if marked[t] == s:
                    origin[m] = p
                    distance[m] = q - p
                    link[m] = head[t]
                    head[t] = m
                    m += 1
        for j in range(ptr[s], ptr[s + 1]):
            a = by_song[j]
            if a + 1 == n or run[a] != run[a + 1]:
                continue
            t = song[a + 1]
            first = head[t]
            if first < 0 or link[first] < 0:
                continue
            h = owner[a]
            for r in range(begin[h], end[h]):
                qsong[song[r]] = r
            total, blank, used, missing = 0, 0, 0, 0
            node = first
            while node >= 0:
                p = origin[node]
                span = distance[node]
                q = p + span
                node = link[node]
                if user[p] == user[a]:
                    continue
                total += 1
                if span == 1:
                    blank += 1
                    continue
                missing += span - 1
                before = 0
                while (
                    before < 5
                    and p > before
                    and a > before
                    and run[p - before - 1] == run[p]
                    and run[a - before - 1] == run[a]
                    and song[p - before - 1] == song[a - before - 1]
                ):
                    before += 1
                after = 0
                while (
                    after < 5
                    and q + after + 1 < n
                    and a + after + 2 < n
                    and run[q + after + 1] == run[q]
                    and run[a + after + 2] == run[a]
                    and song[q + after + 1] == song[a + after + 2]
                ):
                    after += 1
                for b in range(p + 1, q):
                    candidate = song[b]
                    i = qsong[candidate]
                    if i < begin[h] or i >= end[h]:
                        continue
                    val = vals[candidate]
                    if val[0] == 0:
                        hit[used] = candidate
                        used += 1
                    val[0] += 1
                    val[1] += span == 2
                    val[2] += span <= 4
                    val[3] += b - p == 1
                    val[4] += q - b == 1
                    val[5] = max(val[5], before)
                    val[6] = max(val[6], after)
                    val[7] += before + after > 0
                    val[8] += 1.0 / (span - 1)
                    val[9] += entry[p] == entry[a]
            for k in range(used):
                candidate = hit[k]
                i = qsong[candidate]
                v = vals[candidate]
                votes = v[0]
                row = out[i, 1 if i < a else 0]
                row[0] += 1
                row[1] += votes
                row[2] = max(row[2], votes / (total + 2.0))
                row[3] += v[1]
                row[4] = max(row[4], v[1] / (total + 1.0))
                row[5] += v[2]
                row[6] += v[3]
                row[7] += v[4]
                row[8] = max(row[8], v[5])
                row[9] = max(row[9], v[6])
                row[10] += v[7]
                row[11] = max(row[11], v[7] / (total + 1.0))
                row[12] = max(row[12], v[5] + v[6])
                row[13] = max(row[13], sizes[run[a]])
                row[14] += v[9]
                row[15] += entry[a] == 2 or entry[a] == 3
                row[16] += blank
                row[17] = max(row[17], blank / (total + 1.0))
                row[18] += total - votes
                row[19] = max(row[19], 1.0 / (1.0 + abs(ix[i] - ix[a]) / 50000.0))
                row[20] = max(row[20], v[8] / (total + 2.0))
                row[21] = max(row[21], votes / (total - blank + 1.0))
                row[22] += entry[i] == entry[a]
                row[23] = max(row[23], votes / (missing + 2.0))
                row[24] += total == votes
                row[25] += abs(ix[i] - ix[a]) < 3500
                row[26] += run[a] == run[i]
                row[27] += a + 2 == n or run[a + 2] != run[a]
                row[28] = max(row[28], votes / (ptr[candidate + 1] - ptr[candidate] + 2.0))
                row[29] = max(row[29], votes / (1.0 + total - votes))
                for l in range(10):
                    v[l] = 0
            # Clear lookups even if the next query has a smaller user index.
            for r in range(begin[h], end[h]):
                qsong[song[r]] = -1
    return out


def build(c, out, f):
    t = time.monotonic()
    u, s, e = query(c, f)
    inv, inputs = layout(u, s, e)
    z = alternatives(*inputs, 12)
    cols, vec = [], []
    stats = dict(rows=len(u))
    for d, side in enumerate(("before", "after")):
        for k, name in enumerate(FIELDS):
            cols.append("gap_" + side + "_" + name)
            vec.append(quantize(np.log1p(4 * z[inv, d, k])))
        for j in (0, 3, 10, 26):
            stats[side + "_" + FIELDS[j]] = int(np.count_nonzero(z[:, d, j]))
    np.save(out / f"gap{f}.npy", np.column_stack(vec))
    np.save(out / f"path{f}.npy", z[inv, 1][:, [0, 1, 2, 3, 10, 16, 26]])
    (out / f"gap_stats{f}.json").write_text(json.dumps(stats, indent=2))
    (out / "gap_columns.json").write_text(json.dumps(cols, indent=2))
    print("alternatives", f, stats, round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for f in args.folds:
        build(args.cache, args.out, f)

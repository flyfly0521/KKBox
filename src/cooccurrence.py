"""Leave-one-listener-out local co-play graph and historical behavior changes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit


@njit
def edge_slot(keys, a, b):
    # IDs are positive int32. Linear probing resolves all collisions exactly.
    key = (np.int64(min(a, b)) << 32) + max(a, b)
    mask = len(keys) - 1
    j = ((min(a, b) * 73856093) ^ (max(a, b) * 19349663)) & mask
    while keys[j] != 0 and keys[j] != key:
        j = (j + 1) & mask
    keys[j] = key
    return j


EDGE = [
    "support",
    "familiar",
    "strong",
    "mean_log",
    "mean_cos",
    "peak_cos",
    "peak_log",
    "other_artist",
    "across_entry",
    "adjacent",
    "recent",
    "later",
    "isolated",
    "common_order",
    "reverse_order",
    "confidence",
]


@njit
def graph(ix, u, s, artist, entry, degree, radius=10, max_gap=15000):
    # Within each query table a listener can contribute at most once per unordered
    # song pair. The caller verifies uniqueness before running this kernel.
    n = len(ix)
    count = 0
    for t in range(n):
        i = ix[t]
        for r in range(t + 1, min(n, t + radius + 1)):
            j = ix[r]
            if u[i] != u[j] or j - i > max_gap:
                break
            count += 1
    size = 2
    while size < count * 1.55:
        size *= 2
    table = np.zeros(size, np.int64)
    freq = np.zeros((size, 2), np.int32)
    z = np.zeros((n, 16), np.float32)
    for step in range(2):
        for t in range(n):
            i = ix[t]
            for r in range(t + 1, min(n, t + radius + 1)):
                j = ix[r]
                if u[i] != u[j] or j - i > max_gap:
                    break
                a, b = s[i], s[j]
                h = edge_slot(table, a, b)
                direction = 1 if a > b else 0
                if step == 0:
                    freq[h, direction] += 1
                    continue
                aligned = freq[h, direction] - 1
                flipped = freq[h, 1 - direction]
                others = aligned + flipped
                match = others / np.sqrt((degree[a] + 2.0) * (degree[b] + 2.0))
                strength = np.log1p(others)
                for row in (i, j):
                    z[row, 0] += 1
                    if others == 0:
                        continue
                    z[row, 1] += 1
                    z[row, 2] += others >= 3
                    z[row, 3] += strength
                    z[row, 4] += match
                    z[row, 5] = max(z[row, 5], match)
                    z[row, 6] = max(z[row, 6], strength)
                    if artist[a] != artist[b]:
                        z[row, 7] += match
                    if entry[i] != entry[j]:
                        z[row, 8] += match
                    if r == t + 1:
                        z[row, 9] += match
                    z[row, 10 if row == j else 11] += match
                    z[row, 13] += np.log1p(aligned)
                    z[row, 14] += np.log1p(flipped)
                    z[row, 15] = max(z[row, 15], others / (degree[s[row]] + 2.0))
    for i in range(n):
        if z[i, 0] > 0:
            z[i, 12] = z[i, 1] == 0
            for k in (1, 2, 3, 4, 7, 8, 10, 11, 13, 14):
                z[i, k] /= z[i, 0]
    return z


def recent(key, past_key, y, source, cut, put, name):
    # Deviations from the contemporaneous rate within a playback source.
    bin_id = (np.arange(cut, dtype=np.int32) // 100000) * 32 + source
    expected = (np.bincount(bin_id, weights=y) + 50) / (np.bincount(bin_id) + 100)
    ix = np.argsort(past_key, kind="stable")
    residual = y[ix] - expected[bin_id[ix]]
    counts = np.bincount(past_key, minlength=int(key.max()) + 1)
    end = counts.cumsum()
    start = end - counts
    for label, values in [("adjusted", residual), ("raw", y[ix])]:
        sums = np.r_[0.0, np.cumsum(values, dtype=np.float64)]
        for width in [4, 20, 80]:
            left = np.maximum(start, end - width)
            rate = (sums[end] - sums[left]) / (end - left + 2)
            put(f"history_{name}_{label}_{width}", rate[key])
            if label == "adjusted":
                before = (sums[left] - sums[start]) / (left - start + 12)
                put(f"history_{name}_shift_{width}", (rate - before)[key])
    for width in (1, 5, 20):
        valid = counts >= width
        age = np.where(valid, cut - ix[np.maximum(end - width, 0)], cut + 1)
        put(f"history_{name}_age_{width}", np.log1p(age[key]))


def make(cache, fold, put):
    edges = json.loads((cache / "features.json").read_text())["edges"]
    cut = edges[fold]

    def field(k):
        return np.load(cache / (k + ".npy"), mmap_mode="r")

    def query(k):
        return field("test_" + k) if fold == 5 else field("train_" + k)[cut : edges[fold + 1]]

    u, s, e = map(query, ("msno", "song_id", "source_type"))
    artist = field("artist")
    if len(np.unique(u.astype(np.int64) * len(artist) + s)) != len(s):
        raise ValueError("Local pair subtraction requires unique listener-song pairs")
    ix = np.argsort(u, kind="stable").astype(np.int32)
    degree = np.bincount(s)
    z = graph(ix, u, s, artist, e, degree)
    for j, label in enumerate(EDGE):
        put("edge_" + label, z[:, j])
    visit = np.empty_like(ix)
    visit[ix] = np.cumsum(np.r_[True, (np.diff(u[ix]) != 0) | (np.diff(ix) > 3500)])
    for unit, key in [("visit", visit), ("user", u), ("song", s)]:
        n = np.bincount(key)[key]
        for j in [1, 3, 4, 5, 7, 12, 13, 14]:
            value = z[:, j]
            avg = np.bincount(key, weights=value)[key] / n
            put("edge_" + unit + "_" + EDGE[j], avg)
            if j in (1, 3, 4, 5):
                put("edge_relative_" + unit + "_" + EDGE[j], value - avg)
    del z
    y = field("train_target")[:cut]
    hu, he = field("train_msno")[:cut], field("train_source_type")[:cut]
    recent(u, hu, y, he, cut, put, "user")
    recent(u * 32 + e, hu * 32 + he, y, he, cut, put, "entry")


def build(cache, out, fold):
    t = time.monotonic()
    columns = []
    vectors = []

    def put(name, x):
        x = x.astype(np.float32)
        if name in columns or not np.isfinite(x).all():
            raise ValueError(name)
        columns.append(name)
        x -= x.mean(dtype=np.float64)
        x *= 25 / max(0.0001, x.std(dtype=np.float64))
        vectors.append(np.clip(np.rint(x), -125, 125).astype(np.int8))

    make(cache, fold, put)
    schema = out / "extra_columns.json"
    if schema.exists() and json.loads(schema.read_text()) != columns:
        raise ValueError("Unexpected feature column order")
    schema.write_text(json.dumps(columns, indent=2))
    np.save(out / f"extra{fold}.npy", np.column_stack(vectors))
    print(
        "graph & history",
        fold,
        len(vectors[0]),
        len(columns),
        round(time.monotonic() - t, 1),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for f in args.folds:
        build(args.cache, args.out, f)

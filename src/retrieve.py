"""Recover per-listener memory slots using other listeners' within-run transitions.
This module never reads the target column. No edges join distinct evaluation blocks.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit, prange, set_num_threads
from playlist import layout, query

PAIR = [
    "side",
    "far",
    "same_source",
    "local",
    "row_distance",
    "song_distance",
    "artist_count",
    "genre_share",
    "language_share",
    "linked_count",
    "peak",
    "mass",
    "left",
    "right",
    "bridge",
    "exact_bridge",
]


@njit(parallel=True)
def retrieve(ix, song, entry, run, begin, end, by_song, ptr, sizes, artist, genre, language, workers):
    # Slots 0,1 are earlier and 2,3 later. Top match plus the best distant alternative
    # on that side, falling back to second closest match if there is no distant one.
    n = len(ix)
    owner = np.empty(n, np.int32)
    for h in range(len(begin)):
        owner[begin[h] : end[h]] = h
    ids = np.zeros((n, 4), np.int32)
    fields = np.zeros((n, 4, 16), np.int8)
    deg = np.diff(ptr)
    scale = 1.0 / np.sqrt(deg.astype(np.float32) + 5.0)
    for worker in prange(workers):
        stamps = np.full(len(ptr), -1, np.int32)
        counts = np.zeros((len(ptr), 4), np.int32)
        for b in range(worker, len(ptr) - 1, workers):
            if deg[b] == 0:
                continue
            # For candidate B, index how often A precedes B or C follows B (radii 1 and 4).
            # The only copy of B for this listener is in the excluded run.
            for k in range(ptr[b], ptr[b + 1]):
                i = by_song[k]
                for j in range(max(0, i - 4), min(n, i + 5)):
                    if i == j or run[i] != run[j]:
                        continue
                    t = song[j]
                    if stamps[t] != b:
                        stamps[t] = b
                        for d in range(4):
                            counts[t, d] = 0
                    side = int(j > i)
                    counts[t, side] += 1
                    if abs(j - i) == 1:
                        counts[t, side + 2] += 1
            for k in range(ptr[b], ptr[b + 1]):
                i = by_song[k]
                h = owner[i]
                row = ix[i]
                top0 = -1.0
                top1 = -1.0
                alt0 = -1.0
                alt1 = -1.0
                a = begin[h]
                while a < end[h]:
                    r = run[a]
                    z = a + sizes[r]
                    if r == run[i]:
                        a = z
                        continue
                    side = int(a > i)
                    distance = a - i if side else i - z + 1
                    dt = abs(ix[a] - row) if side else abs(ix[z - 1] - row)
                    same_artist = 0
                    same_genre = 0
                    same_lang = 0
                    hits = 0
                    peak = 0.0
                    mass = 0.0
                    prev_left = 0.0
                    prev_exact = 0.0
                    bridge = 0.0
                    exact = 0.0
                    left = 0.0
                    right = 0.0
                    for j in range(a, z):
                        t = song[j]
                        same_artist += int(artist[b] > 0 and artist[b] == artist[t])
                        same_genre += int(genre[b] > 0 and genre[b] == genre[t])
                        same_lang += int(language[b] > 0 and language[b] == language[t])
                        if stamps[t] != b:
                            prev_left = 0.0
                            prev_exact = 0.0
                            continue
                        hits += 1
                        norm = scale[b] * scale[t]
                        l = counts[t, 0] * norm
                        m = counts[t, 1] * norm
                        el = counts[t, 2] * norm
                        er = counts[t, 3] * norm
                        bridge = max(bridge, min(prev_left, m))
                        exact = max(exact, min(prev_exact, er))
                        prev_left = l
                        prev_exact = el
                        left = max(left, l)
                        right = max(right, m)
                        peak = max(peak, l + m)
                        mass += l + m
                    length = z - a
                    same_source = entry[a] == entry[i]
                    rank = (
                        peak * 12
                        + mass * 4 / np.sqrt(length)
                        + 28 * bridge
                        + 45 * exact
                        + 0.12 * min(2, same_artist)
                        + (0.055 * same_genre + 0.025 * same_lang) / length
                        + 0.055 * same_source
                        + 0.022 / (1.0 + dt / 100000.0)
                    )
                    # Fixed bonus to the secondary slot only. Never replace a stronger primary.
                    far = distance >= 48
                    p = 2 * side
                    best = top1 if side else top0
                    second = alt1 if side else alt0
                    if rank > best:
                        old_priority = best + 10000.0 * (fields[row, p, 1] > 0)
                        if best >= 0.0 and old_priority > second:
                            ids[row, p + 1] = ids[row, p]
                            for j in range(16):
                                fields[row, p + 1, j] = fields[row, p, j]
                            second = old_priority
                        best = rank
                    elif rank + 10000.0 * far > second:
                        second = rank + 10000.0 * far
                        p += 1
                    else:
                        a = z
                        continue
                    if side:
                        top1, alt1 = best, second
                    else:
                        top0, alt0 = best, second
                    # Store IDs one-based so zero is a universal empty slot.
                    ids[row, p] = r + 1
                    fields[row, p, 0] = 32 if side else -32
                    fields[row, p, 1] = 32 * far
                    fields[row, p, 2] = 32 * same_source
                    fields[row, p, 3] = 32 * (entry[a] == 2 or entry[a] == 3)
                    fields[row, p, 4] = int(8 * np.log1p(dt))
                    fields[row, p, 5] = int(15 * np.log1p(distance))
                    fields[row, p, 6] = int(min(125.0, 40 * np.log1p(same_artist)))
                    fields[row, p, 7] = int(48 * same_genre / length)
                    fields[row, p, 8] = int(48 * same_lang / length)
                    fields[row, p, 9] = int(min(125.0, 20 * np.log1p(hits)))
                    fields[row, p, 10] = int(min(125.0, 20 * np.log1p(500 * peak)))
                    fields[row, p, 11] = int(min(125.0, 16 * np.log1p(500 * mass)))
                    fields[row, p, 12] = int(min(125.0, 20 * np.log1p(500 * left)))
                    fields[row, p, 13] = int(min(125.0, 20 * np.log1p(500 * right)))
                    fields[row, p, 14] = int(min(125.0, 20 * np.log1p(1000 * bridge)))
                    fields[row, p, 15] = int(min(125.0, 20 * np.log1p(1000 * exact)))
                    a = z
    return ids, fields


def check_slots(ix, run, inv, user, ids, pair):
    starts = np.flatnonzero(np.r_[True, np.diff(run) != 0])
    ends = np.r_[starts[1:], len(run)] - 1
    for h in range(4):
        valid = ids[:, h] > 0
        row = np.flatnonzero(valid)
        selected = ids[row, h] - 1
        if not (
            np.all(user[starts[selected]] == user[inv[row]])
            and np.all(selected != run[inv[row]])
            and np.all((selected > run[inv[row]]) == (h >= 2))
            and np.all(pair[~valid, h] == 0)
        ):
            raise ValueError("Invalid user, run, direction or empty edge")
        dist = starts[selected] - inv[row] if h >= 2 else inv[row] - ends[selected]
        if not np.all((pair[row, h, 1] > 0) == (dist >= 48)):
            raise ValueError("Incorrect long-range mask")
        if h % 2 and np.any(ids[row, h - 1] == ids[row, h]):
            raise ValueError("Repeated slot")


def build(cache, out, f, workers):
    t = time.monotonic()
    u, s, e = query(cache, f)
    inv, (ix, user, song, entry, run, begin, end, by_song, ptr, sizes) = layout(u, s, e)
    meta = [np.load(cache / (k + ".npy")) for k in ("artist", "genre", "language")]
    ids, pair = retrieve(ix, song, entry, run, begin, end, by_song, ptr, sizes, *meta, workers)
    check_slots(ix, run, inv, user, ids, pair)
    nz = ids > 0
    far = pair[:, :, 1] > 0
    stats = {
        "block": f,
        "rows": len(ix),
        "runs": len(sizes),
        "with_memory": int(nz.any(1).sum()),
        "mean_slots": float(nz.sum() / len(ix)),
        "with_distant": int(far.any(1).sum()),
        "bridge": int((pair[:, :, 14] > 0).any(1).sum()),
        "exact_bridge": int((pair[:, :, 15] > 0).any(1).sum()),
    }
    for name, x in [("slot", ids), ("edge", pair), ("run", run[inv])]:
        np.save(out / f"{name}{f}.npy", x)
    (out / f"coverage{f}.json").write_text(json.dumps(stats, indent=2))
    print("retrieval", stats, "seconds", round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    set_num_threads(a.workers)
    (a.out / "pair_columns.json").write_text(json.dumps(PAIR, indent=2))
    for f in a.folds:
        build(a.cache, a.out, f, a.workers)

"""Additional experiment: shrink personal taste and measure relative song popularity."""

import argparse
import json
from pathlib import Path

import numpy as np
from features import ALL

EXTRA = [
    "ua_history",
    "ua_lift",
    "language_history",
    "language_lift",
    "genre_history",
    "genre_lift",
    "artist_user_share",
    "artist_user_excess",
    "user_mean_pop",
    "user_pop_gap",
    "user_pop_sd",
    "user_mean_seconds",
    "duration_gap",
    "entry_pop_gap",
    "user_entry_pop_gap",
    "user_entry_pop_shift",
    "entry_share_excess",
    "song_share_excess",
]


def lookup(h, q, y):
    # Sparse join without allocating an array with users * artists entries.
    keys, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
    hits = np.bincount(inv, weights=y)
    loc = np.searchsorted(keys, q).clip(0, len(keys) - 1)
    return np.where(keys[loc] == q, cnt[loc], 0), np.where(keys[loc] == q, hits[loc], 0)


def mean_for(k, x):
    return (np.bincount(k, weights=x)[k] / np.bincount(k)[k]).astype(np.float32)


def extra_features(cache, blocks=range(1, 6)):
    meta = json.loads((cache / "features.json").read_text())
    edges = meta["edges"]

    def get(name):
        return np.load(cache / (name + ".npy"), mmap_mode="r")

    for i in blocks:
        cut = edges[i]
        u, s = [
            get("test_" + f) if i == 5 else get("train_" + f)[cut : edges[i + 1]]
            for f in ("msno", "song_id")
        ]
        hu, hs, y = [get("train_" + f)[:cut] for f in ("msno", "song_id", "target")]
        x = get(f"x{i}")
        z = np.lib.format.open_memmap(
            cache / f"taste{i}.npy", mode="w+", dtype="float32", shape=(len(u), len(EXTRA))
        )

        def col(f):
            return x[:, ALL.index(f)]

        for j, (key, lam) in enumerate([("artist", 6), ("language", 15), ("genre", 12)]):
            codes = get(key)
            span = int(codes.max()) + 1
            # Separate missing metadata from observed tastes.
            h = hu.astype(np.int64) * span + codes[hs]
            q = u.astype(np.int64) * span + codes[s]
            n, pos = lookup(h, q, y)
            ok = codes[s] != 0
            z[:, 2 * j] = np.where(ok, n, 0)
            z[:, 2 * j + 1] = np.where(ok, (pos - n * col("user_p")) / (n + lam), 0)
            del h, q, n, pos
        z[:, 6] = z[:, 0] / (col("user_n") + 1)
        z[:, 7] = col("batch_ua_share") - z[:, 6]
        pop = np.log1p(col("batch_song_n"))
        z[:, 8] = mean_for(u, pop)
        z[:, 9] = pop - z[:, 8]
        z[:, 10] = np.sqrt(mean_for(u, z[:, 9] ** 2))
        seconds = np.clip(col("seconds"), 0, 900)
        z[:, 11] = mean_for(u, seconds)
        z[:, 12] = seconds - z[:, 11]
        e = col("source").astype(np.int32)
        ue = u * (int(e.max()) + 1) + e
        z[:, 13] = pop - mean_for(e, pop)
        n = np.bincount(ue)[ue]
        mu = mean_for(ue, pop)
        z[:, 14] = pop - mu
        # Relative to the listener's own taste, does this entry favor popular music?
        z[:, 15] = (mu - z[:, 8]) * n / (n + 6)
        z[:, 16] = col("batch_user_entry_share") - col("user_entry_share")
        z[:, 17] = col("batch_song_entry_share") - col("song_entry_share")
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite taste features")
        z.flush()
        print("taste", i, z.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--blocks", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    args = p.parse_args()
    extra_features(args.cache, args.blocks)

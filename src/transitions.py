"""Playlist transition and local contrast features."""

import argparse
import json
from pathlib import Path

import numpy as np
from features import ALL
from listening_context import AUDIENCE, RHYTHM
from taste import mean_for

FLOW = [
    "edge_before",
    "edge_after",
    "pair_lift_before",
    "pair_lift_after",
    "pair_lift_burst",
    "same_entry_frac",
    "same_artist_frac",
    "same_language_frac",
    "user_bursts",
    "user_median_proxy",
    "uninterrupted",
    "next_uninterrupted",
    "entry_burst_weight",
    "u_10k",
    "u_500k",
    "e_100k",
    "song_100k",
    "edge_ratio",
    "activity_rank",
    "local_repeat_shift",
    "catalog_repeat_shift",
    "local_collab_shift",
    "local_pop_z",
    "source_pop_z",
    "mean_artist_depth",
    "local_artist_depth",
    "peer_premium",
    "listener_premium",
    "entry_alignment",
    "song_peer_gap",
    "local_discovery",
    "user_last_active",
    "song_late_capture",
    "activity_drift",
]


def freq(v):
    _, j, n = np.unique(v, return_inverse=True, return_counts=True)
    return n[j].astype(np.float32)


def rolling_count(key, radius):
    t = np.arange(len(key))
    labels = key.astype(np.int64) * (len(key) + 2 * radius + 1) + t
    ordered = np.sort(labels)
    return (
        np.searchsorted(ordered, labels + radius, side="right")
        - np.searchsorted(ordered, labels - radius)
    ).astype(np.float32)


def build(cache, i):
    edges = json.loads((cache / "features.json").read_text())["edges"]

    def load(k):
        return np.load(cache / (k + ".npy"), mmap_mode="r")

    def q(k):
        return load("test_" + k) if i == 5 else load("train_" + k)[edges[i] : edges[i + 1]]

    u, s, e = q("msno"), q("song_id"), q("source_type").astype(np.int32)
    a = load("artist")[s]
    n = len(u)
    x, r, b, g = [load(k + str(i)) for k in ["x", "rhythm", "audience", "graph"]]

    def old(f):
        return x[:, ALL.index(f)]

    def time(f):
        return r[:, RHYTHM.index(f)]

    def adj(f):
        return b[:, AUDIENCE.index(f)]

    data = np.lib.format.open_memmap(
        cache / f"flow{i}.npy", mode="w+", dtype="float32", shape=(n, len(FLOW))
    )
    done = set()

    def put(name, v):
        if name in done or not np.isfinite(v).all():
            raise ValueError(name)
        data[:, FLOW.index(name)] = v
        done.add(name)

    seq = np.argsort(u, kind="stable").astype(np.int32)
    inv = np.empty_like(seq)
    inv[seq] = np.arange(n)
    boundary = np.r_[True, (np.diff(u[seq]) != 0) | (np.diff(seq) > 200)]
    burst = np.cumsum(boundary, dtype=np.int32)[inv]
    ia, ib = seq[:-1][~boundary[1:]], seq[1:][~boundary[1:]]
    # Count transitions in either direction. Each user-song pair is unique within a batch.
    lo, hi = np.minimum(s[ia], s[ib]), np.maximum(s[ia], s[ib])
    pair = freq(lo.astype(np.int64) * (int(s.max()) + 1) + hi) - 1
    deg = old("batch_song_n")
    lift = pair / np.sqrt((deg[ia] + 3) * (deg[ib] + 3))
    before = np.zeros(n, np.float32)
    after = before.copy()
    before[ib] = pair
    after[ia] = pair
    put("edge_before", before)
    put("edge_after", after)
    put("edge_ratio", (before + after) / (deg + 1))
    before[ib] = lift
    after[ia] = lift
    put("pair_lift_before", before)
    put("pair_lift_after", after)
    put("pair_lift_burst", mean_for(burst, before + after))
    bl = time("burst_size")
    for k, v in [("entry", e), ("artist", a), ("language", old("language").astype(np.int32))]:
        count = freq(burst.astype(np.int64) * (int(v.max()) + 1) + v)
        put("same_" + k + "_frac", count / bl)
    starts = (time("burst_before") == 0).astype(np.float32)
    nbursts = np.bincount(u, weights=starts)[u]
    put("user_bursts", nbursts)
    put("user_median_proxy", np.expm1(mean_for(u, np.log1p(bl))))
    put("uninterrupted", (old("prev_gap") == 1).astype(np.float32))
    put("next_uninterrupted", (old("next_gap") == 1).astype(np.float32))
    ue = u * (int(e.max()) + 1) + e
    put("entry_burst_weight", bl / (mean_for(ue, bl) + 1))
    narrow = rolling_count(u, 10000)
    broad = rolling_count(u, 500000)
    put("u_10k", narrow)
    put("u_500k", broad)
    put("e_100k", rolling_count(ue, 100000))
    put("song_100k", rolling_count(s, 100000))
    put("activity_rank", narrow / (broad + 2))
    strength = adj("double_adjustment")
    put("local_repeat_shift", strength - mean_for(burst, strength))
    put("catalog_repeat_shift", strength - mean_for(u, strength))
    put("local_collab_shift", g[:, 12] - mean_for(burst, g[:, 12]))
    pop = np.log1p(deg)
    for key, grp in [("local_pop_z", burst), ("source_pop_z", ue)]:
        d = pop - mean_for(grp, pop)
        put(key, d / np.sqrt(mean_for(grp, d * d) + 0.2))
    depth = np.log1p(old("batch_ua_n"))
    put("mean_artist_depth", mean_for(u, depth))
    put("local_artist_depth", depth - mean_for(burst, depth))
    put("peer_premium", strength - mean_for(s, strength))
    put("listener_premium", strength - mean_for(ue, strength))
    put("entry_alignment", g[:, 12] * old("user_lift"))
    put("song_peer_gap", g[:, 12] - mean_for(s, g[:, 12]))
    put("local_discovery", mean_for(burst, (old("song_n") == 0).astype(np.float32)))
    put("user_last_active", time("u_to_end") / np.maximum(1, n - np.arange(n)))
    put("song_late_capture", time("s_to_end") / np.maximum(1, n - np.arange(n)))
    put("activity_drift", np.log((narrow + 1) / (bl + 1)))
    assert done == set(FLOW)
    data.flush()
    print("flow", i, data.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--blocks", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = p.parse_args()
    for i in args.blocks:
        build(args.cache, i)
    (args.cache / "flow_columns.json").write_text(json.dumps(FLOW))

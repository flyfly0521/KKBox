"""Exposure density, multi-scale listening context and audience-corrected rates."""

import argparse
import json
from pathlib import Path

import numpy as np
from features import ALL, group, local_count
from taste import mean_for

RHYTHM = [
    "position",
    "u_since",
    "s_since",
    "u_history_gap",
    "s_history_gap",
    "u_to_end",
    "s_to_end",
    "u_activity",
    "s_activity",
    "u_before_2k",
    "u_after_2k",
    "u_before_100k",
    "u_after_100k",
    "s_before_20k",
    "s_after_20k",
    "s_before_300k",
    "s_after_300k",
    "u_accel",
    "s_accel",
    "u_density_ratio",
    "s_density_ratio",
    "u_gap_minus4",
    "u_gap_plus4",
    "u_gap_minus16",
    "u_gap_plus16",
    "s_gap_minus1",
    "s_gap_plus1",
    "s_gap_minus8",
    "s_gap_plus8",
    "burst_before",
    "burst_after",
    "burst_size",
    "burst_share",
    "burst_percent",
    "prev_source",
    "next_source",
    "prev_screen",
    "next_screen",
    "prev_pop_delta",
    "next_pop_delta",
    "burst_pop_gap",
    "burst_quality_gap",
    "short_vs_long_user",
    "short_vs_long_song",
    "slot_near_pop",
    "slot_near_quality",
]
AUDIENCE = [
    f"{g}_{e}_{k}"
    for e in ["screen", "tab"]
    for g in ["user", "song"]
    for k in ["mix", "posterior", "offset"]
] + [
    "history_local_share",
    "history_radio_share",
    "song_local_share",
    "song_radio_share",
    "listener_mix",
    "song_mix",
    "entry_user_advantage",
    "entry_song_advantage",
    "song_audience",
    "song_audience_gap",
    "listener_catalog",
    "listener_catalog_gap",
    "reach_past_fans",
    "user_familiarity",
    "discovery_share",
    "first_contact",
    "short_entry_user",
    "short_entry_song",
    "artist_entry_p",
    "artist_entry_mix",
    "resid_user",
    "resid_song",
    "resid_user_entry",
    "resid_song_entry",
    "song_entry_quality",
    "user_adjusted_repeat",
    "double_adjustment",
]


def density(ids, label, windows, steps, put):
    n = len(ids)
    order = np.argsort(ids, kind="stable").astype(np.int32)
    pos = np.arange(n, dtype=np.int32)
    rev = np.empty_like(order)
    rev[order] = pos
    k = ids[order]
    packed = k.astype(np.int64) * (n + 2 * windows[-1][0] + 1) + order
    count = local_count(ids)
    end = np.maximum.reduceat(order, np.r_[0, np.flatnonzero(np.diff(k)) + 1])
    last = np.zeros(ids.max() + 1, np.int32)
    last[k[np.r_[True, k[:-1] != k[1:]]]] = end
    put(label + "_to_end", last[ids] - pos)
    stats = []
    for w, token in windows:
        before = (pos - np.searchsorted(packed, packed - w))[rev].astype(np.float32)
        after = (np.searchsorted(packed, packed + w, side="right") - pos - 1)[rev].astype(np.float32)
        put(label + "_before_" + token, before)
        put(label + "_after_" + token, after)
        stats.append((before, after))
    lo, hi = stats[1]
    put(label + "_accel", np.log((hi + 2) / (lo + 2)))
    put(label + "_density_ratio", (stats[0][0] + stats[0][1] + 1) / (lo + hi + 2))
    put(label + "_activity", (lo + hi + 1) / count)
    for step in steps:
        for direction in [-1, 1]:
            target = np.clip(rev + direction * step, 0, n - 1)
            ok = (k[target] == ids) & (np.abs(target - rev) == step)
            put(
                label + "_gap_" + ("minus" if direction < 0 else "plus") + str(step),
                np.where(ok, np.abs(order[target] - pos), -1),
            )
    if label == "u":
        return order, rev


def burst(u, src, screen, order, rev, pop, score, put):
    # The threshold is in event rows, not seconds. Each run contains only one listener.
    uid = u[order]
    pos = np.arange(len(order), dtype=np.int32)
    step = (uid[1:] != uid[:-1]) | (np.diff(order) > 200)
    boundary = np.r_[True, step]
    code = np.cumsum(boundary, dtype=np.int32)[rev]
    length = local_count(code)
    begin = np.maximum.accumulate(np.where(boundary, pos, 0))
    before = (pos - begin)[rev]
    put("burst_before", before)
    put("burst_after", length - 1 - before)
    put("burst_size", length)
    put("burst_share", length / local_count(u))
    put("burst_percent", (before + 1) / (length + 1))
    for d, key in [(-1, "prev"), (1, "next")]:
        near = order[np.clip(rev + d, 0, len(u) - 1)]
        ok = (u == u[near]) & (pos != near)
        put(key + "_source", np.where(ok, src[near], -1))
        put(key + "_screen", np.where(ok, screen[near], -1))
        put(key + "_pop_delta", np.where(ok, pop - pop[near], 0))
    for v, name in [(pop, "pop"), (score, "quality")]:
        put("burst_" + name + "_gap", v - mean_for(code, v))
        # A listener's nearest four observations on either side, excluding the row itself.
        c = np.r_[0, np.cumsum(v[order], dtype=np.float64)]
        stop = np.minimum.accumulate(np.where(np.r_[step, True], pos, len(pos))[::-1])[::-1]
        left, right = np.maximum(begin, pos - 4), np.minimum(stop, pos + 4) + 1
        value = (c[right] - c[left] - v[order]) / np.maximum(1, right - left - 1)
        put("slot_near_" + name, np.where(right - left > 1, value, 0)[rev])


def generate(cache, i, groups):
    def load(k):
        return np.load(cache / (k + ".npy"), mmap_mode="r")

    edges = json.loads((cache / "features.json").read_text())["edges"]
    cut = edges[i]

    def q(key):
        return load("test_" + key) if i == 5 else load("train_" + key)[cut : edges[i + 1]]

    def past(key):
        return load("train_" + key)[:cut]

    keys = ["msno", "song_id", "source_type", "source_screen_name", "source_system_tab"]
    u, s, e, screen, tab = map(q, keys)
    hu, hs, he, hsc, ht = map(past, keys)
    y = past("target")
    x = load("x" + str(i))

    def col(name):
        return x[:, ALL.index(name)]

    def writer(kind, names):
        result = np.lib.format.open_memmap(
            cache / f"{kind}{i}.npy", mode="w+", dtype=np.float32, shape=(len(u), len(names))
        )
        seen = set()

        def put(name, value):
            if name in seen or not np.isfinite(value).all():
                raise ValueError(name)
            result[:, names.index(name)] = value
            seen.add(name)

        def end():
            assert set(names) == seen, set(names) - seen
            result.flush()
            print(kind, i, result.shape, flush=True)

        return put, end

    nu, ns = len(load("city")), len(load("artist"))
    if "rhythm" in groups:
        put, finish = writer("rhythm", RHYTHM)
        pos = np.arange(len(u), dtype=np.int32)
        put("position", pos / len(u))
        for label, h, b, card in [("u", hu, u, nu), ("s", hs, s, ns)]:
            first = np.full(card, cut + len(u), np.int32)
            first[b[::-1]] = pos[::-1] + cut
            t = np.arange(cut, dtype=np.int32)
            first[h[::-1]] = t[::-1]
            last = np.full(card, -1, np.int32)
            last[h] = t
            put(label + "_since", pos + cut - first[b])
            put(label + "_history_gap", np.where(last[b] >= 0, cut - last[b], -1))
        order, rev = density(u, "u", [(2000, "2k"), (100000, "100k")], [4, 16], put)
        density(s, "s", [(20000, "20k"), (300000, "300k")], [1, 8], put)
        burst(u, e, screen, order, rev, np.log1p(col("batch_song_n")), col("song_entry_p"), put)
        for key in ("user", "song"):
            put("short_vs_long_" + key, np.log((col(key + "_recent_n") + 2) / (col(key + "_n") + 4)))
        finish()
    if "audience" not in groups:
        return
    put, finish = writer("audience", AUDIENCE)
    mu = float(y.mean())
    for typ, hk, key in [("screen", hsc, screen), ("tab", ht, tab)]:
        d = int(max(hk.max(), key.max())) + 1
        _, ep = group(hk, y, key, d, mu, 150)
        for g, h, qry, card, lam in [("user", hu, u, nu, 12), ("song", hs, s, ns, 18)]:
            base = col(g + "_p")
            prior = np.clip(base + ep - mu, 0.01, 0.99)
            ids = qry * d + key
            _, post = group(h * d + hk, y, ids, card * d, prior, lam)
            put(g + "_" + typ + "_posterior", post)
            put(g + "_" + typ + "_offset", post - prior)
            put(g + "_" + typ + "_mix", local_count(ids) / local_count(qry))
    code = json.loads((cache / "dataset.json").read_text())["context_codes"]["source_type"]
    for g, h, qry, card in [("history", hu, u, nu), ("song", hs, s, ns)]:
        for name, entries in [("local", ["local-playlist", "local-library"]), ("radio", ["radio"])]:
            mask = np.isin(he, [code[k] for k in entries if k in code])
            put(
                g + "_" + name + "_share",
                np.bincount(h[mask], minlength=card)[qry] / (np.bincount(h, minlength=card)[qry] + 1),
            )
    for g, ids, field in [
        ("listener", u, "batch_user_entry_share"),
        ("song", s, "batch_song_entry_share"),
    ]:
        put(g + "_mix", mean_for(ids, col(field)))
    pu, ps = col("user_entry_p"), col("song_entry_p")
    put("entry_user_advantage", pu - col("user_p"))
    put("entry_song_advantage", ps - col("song_p"))
    for g, ids, v in [("song_audience", s, pu), ("listener_catalog", u, ps)]:
        m = mean_for(ids, v)
        put(g, m)
        put(g + "_gap", v - m)
    ua = load(f"taste{i}")[:, 0]
    put("reach_past_fans", mean_for(s, (ua > 0).astype(np.float32)))
    put("user_familiarity", mean_for(u, np.log1p(ua)))
    put("discovery_share", mean_for(u, (col("song_n") == 0).astype(np.float32)))
    put("first_contact", mean_for(s, (col("user_n") == 0).astype(np.float32)))
    depth = int(max(e.max(), he.max())) + 1
    for g, h, v, card, p in [("user", hu, u, nu, pu), ("song", hs, s, ns, ps)]:
        start = max(0, cut - 800000)
        _, recent = group(h[start:] * depth + he[start:], y[start:], v * depth + e, card * depth, p, 7)
        put("short_entry_" + g, recent)
    artist = load("artist")
    a = artist[s]
    _, ap = group(
        artist[hs] * depth + he,
        y,
        a * depth + e,
        (int(artist.max()) + 1) * depth,
        np.clip(col("artist_p") + col("entry_p") - mu, 0.01, 0.99),
        25,
    )
    put("artist_entry_p", ap)
    put("artist_entry_mix", local_count(a * depth + e) / local_count(a))
    # Center prefix labels against their listeners or songs within the entry.
    # Exclude each observation from its own reference mean via count-minus-one.
    ref = np.bincount(he, weights=y, minlength=depth) / (np.bincount(he, minlength=depth) + 1)

    def residual(ids):
        k = ids * depth + he
        n = np.bincount(k)[k].astype(np.float32)
        total = np.bincount(k, weights=y)[k].astype(np.float32)
        return y - (total - y + 10 * ref[he]) / (n + 9)

    offsets = []
    for g, h, qry, card, other in [("song", hs, s, ns, hu), ("user", hu, u, nu, hs)]:
        diff = residual(other)
        _, v = group(h, diff, qry, card, 0, 18)
        _, entry_offset = group(h * depth + he, diff, qry * depth + e, card * depth, v, 12)
        put("resid_" + g, v)
        put("resid_" + g + "_entry", entry_offset)
        offsets.append(entry_offset)
    put("song_entry_quality", pu + offsets[0])
    put("user_adjusted_repeat", ps + offsets[1])
    put("double_adjustment", col("entry_p") + offsets[0] + offsets[1])
    finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--blocks", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--groups", nargs="+", default=["rhythm", "audience"])
    args = ap.parse_args()
    for i in args.blocks:
        generate(args.cache, i, args.groups)

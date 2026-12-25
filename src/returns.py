"""Unlabeled artist revisits, source switches and user listening tempo per batch."""

import argparse
import json
from pathlib import Path

import numpy as np


def by_key(key):
    ix = np.argsort(key, kind="stable").astype(np.int32)
    rank = np.arange(len(ix), dtype=np.int32)
    rev = np.empty_like(ix)
    rev[ix] = rank
    different = np.diff(key[ix]) != 0
    first = np.maximum.accumulate(np.where(np.r_[True, different], rank, 0))
    last = np.minimum.accumulate(np.where(np.r_[different, True], rank, len(ix))[::-1])[::-1]
    return ix, rev, first, last


def mean(key, values):
    return (np.bincount(key, weights=values)[key] / np.bincount(key)[key]).astype("f")


def make(u, artist, entry, screen, tab, song, length, put):
    # All input fields come from the visible, unlabeled candidate batch.
    n = len(u)
    t = np.arange(n, dtype=np.int32)
    ix, rev, first, last = by_key(u)
    gaps = np.where(t > first, np.diff(ix, prepend=0), 0).astype(np.int32)
    # Multiple songs close together by row distance form a local visit.
    border = (t == first) | (gaps > 3500)
    visit = np.cumsum(border, dtype=np.int32)[rev]
    start = np.maximum.accumulate(np.where(border, t, 0))
    stop = np.minimum.accumulate(np.where(np.r_[border[1:], True], t, n)[::-1])[::-1]
    size = (stop - start + 1)[rev]
    before = (t - start)[rev]
    put("visit_size", size)
    put("visit_progress", (before + 1) / (size + 1))
    put("visit_duration", (ix[stop] - ix[start])[rev])
    put("visit_before", gaps[start][rev])
    put("visit_after", np.r_[gaps, 0][stop + 1][rev])
    put("visit_entry_share", mean(visit, (entry == entry[ix[start][rev]]).astype("f")))
    put("visit_album", mean(visit, entry == 5))
    unique = np.bincount(u, weights=border[rev])[u]
    put("visit_count", unique)
    put("visit_density", np.bincount(u)[u] / unique)
    put("visit_typical", mean(u, np.log1p(size)))
    put("new_visit_share", mean(u, (size <= 2)))
    put("user_order", (t - first)[rev])
    put("user_left", (last - t)[rev])
    put("user_center", (t - mean(u, t)) / n)
    # A regular gap of roughly 1,000 global events is common but varies with traffic.
    # Estimate the local scale from other adjacent plays within 8k-row bins.
    pace = (gaps > 120) & (gaps < 1900)
    bucket = ix // 8000
    scale = (
        (np.bincount(bucket, weights=pace * gaps) + 10000) / (np.bincount(bucket, weights=pace) + 10)
    )[bucket]
    length = np.clip(length, 30, 900)
    for direction, gap, dur in [
        ("before", gaps, np.roll(length[ix], 1)),
        ("after", np.r_[gaps[1:], 0], length[ix]),
    ]:
        z = gap / scale
        put("tempo_" + direction, z[rev])
        put("duration_ratio_" + direction, (z * 230 / dur)[rev])
        put("pace_error_" + direction, np.abs(z - 1)[rev])
        put("typical_gap_" + direction, mean(u, ((z > 0.55) & (z < 1.45))[rev]))
    for distance in (2, 6, 12):
        lo = np.maximum(first, t - distance)
        hi = np.minimum(last, t + distance)
        put(f"local_span_{distance}", (ix[hi] - ix[lo])[rev])
        put(f"local_skew_{distance}", (np.log1p(ix - ix[lo]) - np.log1p(ix[hi] - ix))[rev])
    # For the same artist, distinguish a contiguous run from a return via
    # another entry. Count the number of distinct visits without target data.
    for name, value in [("artist", artist), ("entry", entry), ("screen", screen)]:
        key = u.astype(np.int64) * (int(value.max()) + 1) + value
        order, inv, lo, hi = by_key(key)
        known = value > 0
        gap = np.where(t == lo, 0, np.diff(order, prepend=0)).astype(np.int32)
        visit_restart = (t == lo) | (np.diff(visit[order], prepend=-1) != 0)
        counts = np.cumsum(visit_restart, dtype=np.int32)
        visits = counts[hi] - counts[lo] + 1
        put(name + "_visits", np.where(known, visits[inv], 0))
        put(name + "_coverage", np.where(known, visits[inv] / unique, 0))
        put(name + "_visit_depth", np.where(known, ((hi - lo + 1) / visits)[inv], 0))
        for sign, dst in [("prev", np.maximum(lo, t - 1)), ("next", np.minimum(hi, t + 1))]:
            other = order[dst][inv]
            safe = known & (other != t)
            prefix = name + "_" + sign + "_"
            put(prefix + "gap", np.where(safe, np.abs(other - t), 0))
            put(prefix + "events", np.where(safe, np.abs(rev[other] - rev), 0))
            put(prefix + "return", safe & (visit[other] != visit))
            if name == "artist":
                put(prefix + "source", np.where(safe, entry[other], 0))
                put(prefix + "switch", safe & (entry[other] != entry))
                put(prefix + "library", safe & (tab[other] == 2))
                put(prefix + "other_size", np.where(safe, size[other], 0))
        put(name + "_prior_visits", np.where(known, (counts - counts[lo])[inv], 0))
        put(name + "_later_visits", np.where(known, (counts[hi] - counts)[inv], 0))
        if name == "artist":
            prior = np.maximum.accumulate(np.where(visit_restart, t, 0))
            tail = np.minimum.accumulate(np.where(np.r_[visit_restart[1:], True], t, n)[::-1])[::-1]
            put("artist_in_visit", np.where(known, (tail - prior + 1)[inv] / size, 0))
            put("artist_return_gap", np.where(known, gap[prior][inv], 0))
            put("artist_next_visit_gap", np.where(known, np.r_[gap, 0][tail + 1][inv], 0))
            put("artist_outside", np.where(known, (hi - tail + prior - lo)[inv], 0))
    # Other listeners' behavior for this song. Avoid coding raw user IDs.
    for name, v in [
        ("visit", np.log1p(size)),
        ("library", tab == 2),
        ("search", tab == 3),
        ("radio", tab == 5),
        ("album", entry == 5),
    ]:
        put("song_avg_" + name, mean(song, v))
        put("user_avg_" + name, mean(u, v))


def build(cache, fold):
    def get(name):
        return np.load(cache / (name + ".npy"), mmap_mode="r")

    edges = json.loads((cache / "features.json").read_text())["edges"]
    codes = json.loads((cache / "dataset.json").read_text())["context_codes"]
    if codes["source_type"].get("album") != 5 or [
        codes["source_system_tab"].get(x) for x in ("my library", "search", "radio")
    ] != [2, 3, 5]:
        raise ValueError(
            "Unexpected source codes. Use the original KKBox row order and categorical encoding."
        )

    def query(name):
        if fold == 5:
            return get("test_" + name)
        return get("train_" + name)[edges[fold] : edges[fold + 1]]

    u, s, entry, screen, tab = map(
        query, ["msno", "song_id", "source_type", "source_screen_name", "source_system_tab"]
    )
    args = u, get("artist")[s], entry, screen, tab, s, get("length")[s]
    columns = []
    make(*(v[:10] for v in args), lambda name, _: columns.append(name))
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicate feature")
    z = np.lib.format.open_memmap(
        cache / f"revisit{fold}.npy", mode="w+", dtype="float32", shape=(len(u), len(columns))
    )

    def put(name, value):
        if not np.isfinite(value).all():
            raise ValueError(name)
        z[:, columns.index(name)] = value

    make(*args, put)
    z.flush()
    (cache / "revisit_columns.json").write_text(json.dumps(columns, indent=2))
    print("revisit", fold, z.shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    for i in args.folds:
        build(args.cache, i)

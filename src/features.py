"""Blocked feature generation. No labels inside a query block enter its features."""

import argparse
import json
from pathlib import Path

import numpy as np

BASE = [
    "tab",
    "screen",
    "source",
    "city",
    "age",
    "gender",
    "via",
    "registered",
    "genre",
    "language",
    "seconds",
    "isrc_year",
    "country",
    "user_n",
    "user_p",
    "song_n",
    "song_p",
    "artist_n",
    "artist_p",
    "batch_user_n",
    "batch_song_n",
    "batch_artist_n",
    "batch_ua_n",
    "batch_ua_share",
    "batch_user_language_share",
    "batch_user_genre_share",
    "user_recent_n",
    "user_recent_p",
    "song_recent_n",
    "song_recent_p",
]
CONTEXT = [
    "entry_p",
    "user_entry_n",
    "song_entry_n",
    "user_entry_share",
    "song_entry_share",
    "user_entry_p",
    "song_entry_p",
    "user_lift",
    "song_lift",
    "entry_agreement",
    "entry_gap",
    "batch_user_entry_share",
    "batch_song_entry_share",
]
SEQUENCE = [
    "prev_gap",
    "next_gap",
    "user_progress",
    "prev_same_entry",
    "next_same_entry",
    "prev_same_artist",
    "next_same_artist",
    "prev_same_lang",
    "next_same_lang",
    "prev_same_screen",
    "next_same_screen",
    "run_before",
    "run_after",
]
ALL = BASE + CONTEXT + SEQUENCE
CATEGORICAL = ["tab", "screen", "source", "city", "gender", "via", "genre", "language", "country"]


def smoothed(n, hits, prior, strength):
    return ((hits + strength * prior) / (n + strength)).astype(np.float32)


def group(history, labels, query, cardinality, prior, strength):
    n = np.bincount(history, minlength=cardinality)[query].astype(np.float32)
    pos = np.bincount(history, weights=labels, minlength=cardinality)[query].astype(np.float32)
    return n, smoothed(n, pos, prior, strength)


def local_count(keys):
    return np.bincount(keys)[keys].astype(np.float32)


def sparse_count(keys):
    _, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
    return count[inverse].astype(np.float32)


def entry_adjustment(hist, query, source0, source, labels, card, depth, mean, base, entry, strength):
    # Center on the user's (or song's) usual rate plus the source-wide shift.
    # Shrink uncertain departures from this additive expectation towards zero.
    prior = np.clip(base + entry - mean, 0.01, 0.99)
    h = hist * depth + source0
    q = query * depth + source
    n, p = group(h, labels, q, card * depth, prior, strength)
    return n, p, p - prior


def sequence_features(u, s, screen, artists, languages, put):
    # Stable sort retains original row order inside each user's query block.
    order = np.argsort(u, kind="stable").astype(np.int32)
    reverse = np.empty_like(order)
    t = np.arange(len(u), dtype=np.int32)
    reverse[order] = t
    uid, src = u[order], s[order]
    boundary = np.r_[True, uid[1:] != uid[:-1]]
    end = np.r_[boundary[1:], True]
    start_i = np.maximum.accumulate(np.where(boundary, t, 0))
    end_i = np.minimum.accumulate(np.where(end, t, len(t))[::-1])[::-1]
    put("user_progress", ((t - start_i + 1) / (end_i - start_i + 2))[reverse])
    gaps = np.diff(order)
    put("prev_gap", np.where(boundary, -1, np.r_[0, gaps])[reverse])
    put("next_gap", np.where(end, -1, np.r_[gaps, 0])[reverse])
    for name, v in [
        ("entry", src),
        ("artist", artists[order]),
        ("lang", languages[order]),
        ("screen", screen[order]),
    ]:
        same = (v[1:] == v[:-1]) & ~boundary[1:] & (v[1:] != 0)
        put("prev_same_" + name, np.r_[False, same][reverse])
        put("next_same_" + name, np.r_[same, False][reverse])
    change = boundary | np.r_[True, src[1:] != src[:-1]]
    put("run_before", (t - np.maximum.accumulate(np.where(change, t, 0)))[reverse])
    stop = np.r_[change[1:], True]
    put("run_after", (np.minimum.accumulate(np.where(stop, t, len(t))[::-1])[::-1] - t)[reverse])


def block(cache, cut, stop, test, path):
    def load(name):
        return np.load(cache / (name + ".npy"), mmap_mode="r")

    def query(f):
        return load("test_" + f) if test else load("train_" + f)[cut:stop]

    # A fixed feature matrix on disk avoids keeping all blocks in memory.
    u, song, src = map(query, ["msno", "song_id", "source_type"])
    tab, screen = query("source_system_tab"), query("source_screen_name")
    hu, hs, he, y = [load("train_" + f)[:cut] for f in ["msno", "song_id", "source_type", "target"]]
    X = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(len(u), len(ALL)))
    done = set()

    def put(name, values):
        if name in done or not np.isfinite(values).all():
            raise ValueError(name)
        X[:, ALL.index(name)] = values
        done.add(name)

    for name, v in [("tab", tab), ("screen", screen), ("source", src)]:
        put(name, v)
    for name, f in zip(
        ["city", "age", "gender", "via", "registered"],
        ["city", "bd", "gender", "registered_via", "registration_init_time"],
    ):
        put(name, load(f)[u])
    for name, f in zip(
        ["genre", "language", "seconds", "isrc_year", "country"],
        ["genre", "language", "length", "year", "country"],
    ):
        put(name, load(f)[song])
    artist = load("artist")
    a, g, lang = artist[song], load("genre")[song], load("language")[song]
    nc, ns, na = len(load("city")), len(artist), int(artist.max()) + 1
    mean = float(y.mean())
    base = {}
    for key, h, q, card, strength in [
        ("user", hu, u, nc, 15),
        ("song", hs, song, ns, 25),
        ("artist", artist[hs], a, na, 50),
    ]:
        n, p = group(h, y, q, card, mean, strength)
        put(key + "_n", n)
        put(key + "_p", p)
        put("batch_" + key + "_n", local_count(q))
        if key != "artist":
            base[key] = n, p
            span = min(len(y), 500_000)
            nr, pr = group(h[-span:], y[-span:], q, card, p, 8)
            put(key + "_recent_n", nr)
            put(key + "_recent_p", pr)
    un, sn = local_count(u), local_count(song)
    ua = sparse_count(u.astype(np.int64) * na + a)
    put("batch_ua_n", ua)
    put("batch_ua_share", ua / un)
    for name, vec in [("genre", g), ("language", lang)]:
        put(
            "batch_user_" + name + "_share",
            sparse_count(u.astype(np.int64) * (int(vec.max()) + 1) + vec) / un,
        )
    # Count features use only the public, unlabeled query batch. Entry lifts use prefix labels only.
    depth = max(int(he.max()), int(src.max())) + 1
    _, pe = group(he, y, src, depth, mean, 100)
    put("entry_p", pe)
    lifts = []
    for name, h, q, card, count, lam in [("user", hu, u, nc, un, 12), ("song", hs, song, ns, sn, 20)]:
        total, marginal = base[name]
        n, p, lift = entry_adjustment(h, q, he, src, y, card, depth, mean, marginal, pe, lam)
        put(name + "_entry_n", n)
        put(name + "_entry_p", p)
        put(name + "_entry_share", n / (total + 1))
        put("batch_" + name + "_entry_share", local_count(q * depth + src) / count)
        put(name + "_lift", lift)
        lifts.append(lift)
    put("entry_agreement", lifts[0] * lifts[1])
    put("entry_gap", np.abs(lifts[0] - lifts[1]))
    sequence_features(u, src, screen, a, lang, put)
    if done != set(ALL):
        raise RuntimeError(set(ALL) - done)
    X.flush()
    print(path.name, X.shape, "history", cut, "rate", round(mean, 5), flush=True)


def build(cache, blocks=range(1, 6)):
    meta = json.loads((cache / "dataset.json").read_text(encoding="utf-8"))
    edges = np.linspace(0, meta["train"], 6, dtype=int)
    for i in blocks:
        block(cache, edges[i], edges[i + 1] if i < 5 else None, i == 5, cache / f"x{i}.npy")
    (cache / "features.json").write_text(json.dumps({"edges": edges.tolist(), "columns": ALL}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--blocks", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    args = p.parse_args()
    build(args.cache, args.blocks)

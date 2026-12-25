"""Make one compact, fixed summary for each same-source listening run."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from playlist import query

CATS = [
    "tab",
    "source",
    "screen",
    "prev_source",
    "next_source",
    "prev_screen",
    "next_screen",
    "genre",
    "language",
    "country",
    "gender",
    "city",
    "via",
]
KEEP = {
    "base": [
        "song_p",
        "artist_p",
        "batch_song_n",
        "batch_ua_n",
        "batch_user_language_share",
        "song_recent_p",
        "user_entry_p",
        "song_entry_p",
        "user_lift",
        "song_lift",
        "batch_song_entry_share",
        "prev_gap",
        "next_gap",
        "ua_history",
        "ua_lift",
        "artist_user_share",
        "user_pop_gap",
        "song_cos",
        "song_signal",
        "repeat_cos",
        "skip_cos",
        "batch_center_cos",
        "short_vs_long_user",
        "user_screen_posterior",
        "song_screen_posterior",
        "song_entry_quality",
        "listener_premium",
        "visit_size",
        "visit_progress",
        "artist_visits",
        "artist_prior_visits",
        "artist_later_visits",
    ],
    "cross": [
        "cross_total",
        "cross_shared",
        "cross_near",
        "cross_far",
        "cross_cos_max",
        "cross_library",
    ],
    "playlist": [
        "fragment_templates",
        "fragment_exact3",
        "fragment_match_weight",
        "past_votes",
        "future_votes",
        "future_direct",
    ],
    "gap": ["gap_before_prob", "gap_after_prob", "gap_before_confidence", "gap_after_confidence"],
}


def schema(c, aux, context):
    groups = json.loads((c / "base_columns.json").read_text())
    fields = sum(groups.values(), [])
    for name in ["flow", "revisit"]:
        fields += json.loads((c / (name + "_columns.json")).read_text())
    keys = {"base": CATS + [k for k in fields if k not in CATS]}
    for prefix, folder in [("cross", aux), ("playlist", context), ("gap", context)]:
        keys[prefix] = json.loads((folder / (prefix + "_columns.json")).read_text())
    indices = {k: [keys[k].index(x) for x in keep] for k, keep in KEEP.items()}
    return indices


def pool(c, aux, context, out, f):
    t = time.monotonic()
    ix = np.load(out / f"run{f}.npy", mmap_mode="r")
    n = int(ix.max()) + 1
    keys = schema(c, aux, context)
    u, s, e = query(c, f)
    count = np.bincount(ix)
    if len(s) != len(ix) or np.any(count == 0):
        raise ValueError("Incorrect segment layout")
    first = np.full(n, len(u), dtype="i")
    last = np.zeros(n, dtype="i")
    row = np.arange(len(u), dtype="i")
    np.minimum.at(first, ix, row)
    np.maximum.at(last, ix, row)
    assert np.all(u[first[ix]] == u) and np.all(e[first[ix]] == e) and 0 <= e.min() and e.max() < 13
    names = ["source_" + str(i) for i in range(13)] + ["num_songs", "relative_row", "span"]
    z = np.zeros((n, 64), dtype=np.int8)
    z[np.arange(n), e[first]] = 50
    z[:, 13] = np.minimum(125, 18 * np.log1p(count)).round()
    z[:, 14] = np.round((first.astype(float) + last) / len(ix) * 35 - 35)
    z[:, 15] = np.round(9 * np.log1p(last - first)).clip(0, 125)
    j = 16
    for family, path in [("base", context), ("cross", aux), ("playlist", context), ("gap", context)]:
        x = np.load(path / f"{family}{f}.npy", mmap_mode="r")
        if family == "base":
            x = x[1:]
        assert x.dtype == np.int8 and len(x) == len(ix)
        # Take all columns in a single pass over each large file.
        cols = np.ascontiguousarray(x[:, keys[family]])
        for k, name in enumerate(KEEP[family]):
            z[:, j] = np.rint(np.bincount(ix, weights=cols[:, k]) / count).clip(-125, 125)
            names.append(name)
            j += 1
        del cols, x
    assert j == 64
    np.save(out / f"pool{f}.npy", z)
    (out / "pool_columns.json").write_text(json.dumps(names, indent=2))
    print("pooled", f, z.shape, round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ["cache", "aux", "context", "out"]:
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    for f in a.folds:
        pool(a.cache, a.aux, a.context, a.out, f)

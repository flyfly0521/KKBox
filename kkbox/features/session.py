"""Membership, listening-pace and habit features from the visible, unlabelled batch."""

import numpy as np

from kkbox.config import EDGES
from kkbox.data.loader import batch, load


def chronology(cache, k):
    u, song, src = batch(cache, k)
    # A listener must have registered by the approximate day of their play.
    # A running maximum is a noisy calendar proxy, not an event timestamp.
    reg = load(cache, "reg")
    past = load(cache, "train_user")[: EDGES[k]]
    days = np.maximum.accumulate(np.maximum(reg[u], reg[past].max()))
    # Typical row span between nearby bursts varies with site traffic.
    order = np.argsort(u, kind="stable").astype(np.int32)
    uid = u[order]
    nxt = np.r_[np.diff(order), 0]
    idx = order[(nxt > 55) & (nxt < 4000) & (uid == np.roll(uid, -1))]
    span = nxt[(nxt > 55) & (nxt < 4000) & (uid == np.roll(uid, -1))]
    cuts = np.arange(0, len(u), 512)
    bins = np.clip((np.log(span / 50.0) * 20).astype(int), 0, 99)
    counts = np.bincount((idx // 512) * 100 + bins, minlength=len(cuts) * 100).reshape(-1, 100)
    padded = np.pad(counts, ((1, 1), (0, 0)))
    smoothed = padded[:-2] + padded[1:-1] * 2 + padded[2:]
    cdf = np.cumsum(smoothed, axis=1)
    # Lower quantile to reduce the effect of multi-burst interruptions.
    typical = 50 * np.exp((np.argmax(cdf >= 0.38 * cdf[:, -1:], axis=1) + 0.5) / 20)
    density = np.interp(np.arange(len(u)), cuts + 256, typical.clip(140, 3200))
    clock = np.cumsum(1 / density)
    return u, song, src, order, days, clock


def temporal(cache, k, p):
    u, song, _src, order, day, clock = chronology(cache, k)
    expiry = load(cache, "expiry")[u]
    reg = load(cache, "reg")[u]
    uid = u[order]
    rev = np.empty_like(order)
    r = np.arange(len(u), dtype=np.int32)
    rev[order] = r
    first = np.r_[True, np.diff(uid) != 0]
    a = np.flatnonzero(first)
    n = np.diff(np.r_[a, len(u)])
    last = np.repeat(order[a + n - 1], n)[rev]
    begin = np.repeat(order[a], n)[rev]
    out = {}

    def put(name, val):
        out[name] = np.asarray(val, dtype=np.float32)

    put("mem_remaining", (expiry - day).clip(-15, 70))
    put("mem_at_end", (expiry - day[-1]).clip(-25, 60))
    put("mem_last", (expiry - day[last]).clip(-30, 65))
    put("mem_term", (expiry - reg).clip(0, 120))
    put("mem_age", (day - reg).clip(0, 100))
    put("mem_recent", (expiry - day <= 35) * (day[-1] - day[last]))
    put("mem_last_gap", (expiry - day <= 35) * np.log1p(clock[last] - clock))
    put("mem_post", (expiry - day <= 35) * np.log1p(clock[-1] - clock[last]))
    put("mem_tail", (expiry - day <= 35) * (day[-1] - day))
    put("mem_trial", (expiry - day <= 35) * p)

    t = clock[order]
    dif = np.diff(order)
    # Entries close together in row order, even when interleaved with another user.
    head = np.flatnonzero(first | np.r_[False, dif > 55])
    size = np.diff(np.r_[head, len(u)])
    b = np.repeat(np.arange(len(head)), size)
    starts = first[head]
    slot = t[head]
    gap = np.where(starts, 1e4, np.diff(slot, prepend=0))
    after = np.roll(gap, -1)
    seconds = load(cache, "song_length")[song[order]].clip(20, 900)
    dur = np.add.reduceat(seconds, head)
    cum = np.r_[0, seconds.cumsum(dtype=np.float64)]
    before = cum[r] - cum[head[b]]
    left = dur[b] - before - seconds

    def seq(name, val):
        put(name, val[rev])

    def burst(name, val):
        seq(name, val[b])

    burst("pace_total", dur)
    seq("pace_before", before)
    seq("pace_after", left)
    burst("pace_count", size)
    burst("pace_prev_gap", gap)
    burst("pace_next_gap", after)
    # Subtract a boundary song, whose play can extend beyond the burst.
    for name, span in (
        ("minusfirst", dur - seconds[head]),
        ("minuslast", dur - seconds[head + size - 1]),
    ):
        burst("pace_" + name, span)
    for direction, offset, space in (("left", 1, gap), ("right", -1, after)):
        delta = np.roll(dur, offset)
        burst("pace_" + direction + "_duration", np.where(space < 3, delta, 0))
        burst(
            "pace_" + direction + "_load",
            np.where(space < 3, (dur + delta) / np.maximum(space + 1, 1), 0),
        )
        burst("pace_" + direction + "_size", np.where(space < 3, np.roll(size, offset), 0))
    seq("pace_song", seconds)
    seq("pace_others", dur[b] - seconds)
    seq("pace_next", np.where(r < head[b] + size[b] - 1, np.roll(order, -1) - order, 0))
    seq("pace_prev", np.where(r > head[b], order - np.roll(order, 1), 0))
    burst("pace_interleave", order[head + size - 1] - order[head] + 1 - size)
    # Context from uninterrupted listening sessions, including adjacent bursts.
    for token, threshold in (("short", 1.55), ("long", 5.5)):
        start = np.flatnonzero(gap > threshold)
        count = np.diff(np.r_[start, len(head)])
        group = np.repeat(np.arange(len(start)), count)
        end = start + count - 1
        total = np.add.reduceat(dur, start)
        interval = slot[end] - slot[start] + 1
        burst("pace_" + token + "_count", count[group])
        burst("pace_" + token + "_density", (total / interval)[group])
        burst("pace_" + token + "_left", slot - slot[start[group]])
        burst("pace_" + token + "_right", slot[end[group]] - slot)
    # Aggregate patterns per listener over the visible batch.
    starts = np.flatnonzero(starts)
    repeat = lambda vals: np.repeat(vals, n)[rev]
    m = np.diff(np.r_[starts, len(head)])

    def average(name, x):
        put("habit_" + name, repeat(np.add.reduceat(x, starts) / m))

    for name, values in (
        ("fast", dur > 1300),
        ("slow", dur < 400),
        ("continuous", gap < 1.5),
        ("sessions", gap > 6),
        ("isolated", (gap > 5) & (after > 5)),
        ("size", np.log(size)),
        ("dur", np.log1p(dur)),
        ("density", np.minimum(dur, 1200)),
        ("long", size >= 9),
    ):
        average(name, values.astype(float))
    put("habit_active", repeat(m))
    put("habit_span", clock[last] - clock[begin])
    put("habit_fraction", repeat(m) / (1 + clock[last] - clock[begin]))
    put(
        "habit_days",
        repeat(np.add.reduceat((first | np.r_[False, np.diff(day[order]) != 0]).astype(int), a)),
    )
    put("habit_regularity", out["habit_days"] / (day[last] - day[begin] + 1))
    put("habit_speed", out["pace_total"] / out["habit_density"])
    put("habit_streak", out["pace_short_density"] / out["habit_density"])
    return out

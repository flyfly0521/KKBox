"""Split listening histories into visits and count neighbouring songs."""

import numpy as np
from numba import njit


def sequences(u, s, e):
    i = np.argsort(u, kind="stable").astype(np.int32)
    a = u[i]
    cut = np.r_[True, (np.diff(a) != 0) | (np.diff(i) > 3500) | (np.diff(e[i]) != 0)]
    return i, a, s[i], e[i], np.cumsum(cut, dtype=np.int32)


def index(song, size):
    return (
        np.argsort(song, kind="stable").astype(np.int32),
        np.r_[0, np.bincount(song, minlength=size).cumsum()].astype(np.int32),
    )


@njit
def update(x, s, row, songs, seg, scale):
    # An occurrence contributes one vote per neighbour, within 24 tracks.
    for j in range(max(0, row - 24), min(row + 25, len(songs))):
        if j == row or seg[j] != seg[row]:
            continue
        t = songs[j]
        if x[t, 0] != s:
            x[t, 0] = s
            for c in range(1, 6):
                x[t, c] = 0
        d = j - row
        x[t, 1] += scale
        x[t, 2 if d < 0 else 3] += scale / (abs(d) ** 0.75)
        if abs(d) == 1:
            x[t, 4 if d < 0 else 5] += scale

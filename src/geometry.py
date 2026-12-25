"""Low-rank co-listening geometry. Fit each graph up to its query boundary."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

GRAPH = [
    "song_cos",
    "song_signal",
    "song_agreement",
    "song_peer_strength",
    "artist_cos",
    "artist_signal",
    "artist_agreement",
    "artist_peer_strength",
    "past_taste_cos",
    "repeat_cos",
    "skip_cos",
    "contrast",
    "shrunk_contrast",
    "positive_concentration",
    "negative_concentration",
    "batch_center_cos",
    "peer_context_delta",
    "taste_persistence",
]


def norm(a):
    return np.sqrt(np.maximum(0, np.einsum("ij,ij->i", a, a)))


def unit(a):
    return a / (norm(a)[:, None] + 1e-7)


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def basis(m, dim, seed):
    # Compute the left singular subspace with sparse products. Never form M M.T.
    a = m.copy()
    a.data = np.log1p(a.data)
    r = np.asarray(a.sum(axis=1)).ravel()
    c = np.asarray(a.sum(axis=0)).ravel()
    a.data *= np.repeat((r + 10) ** (-0.45), np.diff(a.indptr))
    a.data *= ((c + 4) ** (-0.39))[a.indices]
    d = min(dim + 10, min(a.shape) - 1)
    q = np.random.default_rng(seed).standard_normal((a.shape[0], d), dtype=np.float32)
    at = a.T.tocsr()
    for _ in range(5):
        q = np.linalg.qr(a @ (at @ q), mode="reduced")[0]
    t = at @ q
    _, rot = np.linalg.eigh(t.T @ t)
    return unit(q @ rot[:, -2 : -dim - 2 : -1])


def peer_geometry(m, u, item, z, offset, seed, dim):
    user = basis(m, dim, seed)
    peers = m.T @ user
    totals = np.asarray(m.sum(axis=0)).ravel()
    nrm = norm(peers)
    for a in range(0, len(u), 65536):
        sl = slice(a, a + 65536)
        v, k = u[sl], item[sl]
        # Remove the query listener's own weight from the peer vector.
        own = np.asarray(m[v, k]).ravel()
        other = totals[k] - own
        vec = peers[k] - own[:, None] * user[v]
        match = dot(user[v], vec)
        z[sl, offset] = np.where(other > 0, match / (norm(vec) + 1e-6), 0)
        z[sl, offset + 1] = match / np.sqrt(other + 4)
        z[sl, offset + 2] = norm(vec) / (other + 2)
        z[sl, offset + 3] = nrm[k] / np.sqrt(totals[k] + 1)
    return unit(peers)


def make_graph(cache, i, dim=48):
    def load(k):
        return np.load(cache / (k + ".npy"), mmap_mode="r")

    edges = json.loads((cache / "features.json").read_text())["edges"]
    cut = edges[i]

    def both(f):
        if i == 5:
            return np.concatenate((load("train_" + f), load("test_" + f)))
        return load("train_" + f)[: edges[i + 1]]

    users, songs = both("msno"), both("song_id")
    u, s = users[cut:], songs[cut:]
    shape = (len(load("city")), len(load("artist")))
    z = np.lib.format.open_memmap(
        cache / f"graph{i}.npy", mode="w+", dtype=np.float32, shape=(len(u), len(GRAPH))
    )

    def matrix(row, col, values, sz=shape):
        return csr_matrix((values, (row, col)), shape=sz, dtype=np.float32)

    m = matrix(users, songs, np.ones(len(users), np.float32))
    m.data[:] = 1
    song_vec = peer_geometry(m, u, s, z, 0, 2025, dim)
    # A listener's positive/negative preference profiles are based only on prefix labels.
    y = load("train_target")[:cut].astype(np.float32)
    prefixes = []
    for weights in [y, 1 - y]:
        w = matrix(users[:cut], songs[:cut], weights)
        w.eliminate_zeros()
        vec = w @ song_vec
        prefixes.append((vec, np.asarray(w.sum(axis=1)).ravel()))
        del w
    (pos, np_), (neg, nn) = prefixes
    profile, pv, nv = unit(pos + neg), unit(pos), unit(neg)
    query_center = matrix(u, s, np.ones(len(u), np.float32)) @ song_vec
    balance = np_ * nn / (np_ + nn + 1)
    pc = norm(pos) / (np_ + 3)
    nc = norm(neg) / (nn + 3)
    for a in range(0, len(u), 65536):
        sl = slice(a, a + 65536)
        v, k = u[sl], s[sl]
        target = song_vec[k]
        within = unit(query_center[v] - target)
        general = dot(profile[v], target)
        liked, skipped = dot(pv[v], target), dot(nv[v], target)
        delta = liked - skipped
        current = dot(within, target)
        z[sl, 8:] = np.column_stack(
            (
                general,
                liked,
                skipped,
                delta,
                delta * balance[v] / (balance[v] + 8),
                pc[v],
                nc[v],
                current,
                current - general,
                dot(within, profile[v]),
            )
        )
    del song_vec
    artist = load("artist")
    # Artist multiplicities count distinct songs, including at the competition boundary.
    r, c = m.nonzero()
    good = artist[c] > 0
    artist_mat = matrix(
        r[good], artist[c[good]], np.ones(good.sum(), np.float32), (shape[0], int(artist.max()) + 1)
    )
    del r, c, good, m
    peer_geometry(artist_mat, u, artist[s], z, 4, 2026, dim)
    if not np.isfinite(z).all():
        raise ValueError("Invalid graph features")
    z.flush()
    print("graph", i, z.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--blocks", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = p.parse_args()
    with threadpool_limits(limits=3):
        for i in args.blocks:
            make_graph(args.cache, i)

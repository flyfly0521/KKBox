"""Compact credit, recording and release-group identifiers for songs in the event tables."""

import re
import unicodedata

import numpy as np
import pandas as pd

from kkbox.config import CACHE, RAW, WORK
from kkbox.data.loader import load


def canonical(text):
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", text).lower())


def prepare_catalog(data=RAW, cache=CACHE, work=WORK):
    path = work / "catalog.npy"
    if path.exists():
        return np.load(path)
    book = {"": 0}
    for split in ("train", "test"):
        ref = load(cache, split + "_song")
        start = 0
        for chunk in pd.read_csv(
            data / (split + ".csv"), usecols=["song_id"], chunksize=300000, keep_default_na=False
        ):
            ix, keys = pd.factorize(chunk.song_id, sort=False)
            ids = np.array([book.setdefault(key, len(book)) for key in keys], dtype="i")
            assert np.array_equal(ids[ix], ref[start : start + len(ix)])
            start += len(ix)
    meta = np.zeros((len(book), 10), dtype="i")
    tokens = {"": 0, "variousartists": 0, "anonymous": 0, "unknown": 0, "佚名": 0, "traditional": 0}

    def code(k):
        return tokens.setdefault(k, len(tokens))

    def relevant(name, columns):
        for frame in pd.read_csv(
            data / name,
            usecols=["song_id", *columns],
            dtype=str,
            keep_default_na=False,
            chunksize=200000,
        ):
            ids = frame.song_id.map(book).fillna(0).to_numpy(dtype="i")
            keep = ids > 0
            yield from zip(ids[keep], frame.loc[keep, columns].itertuples(index=False, name=None))

    print("matched", len(book) - 1, flush=True)
    for i, row in relevant("songs.csv", ["artist_name", "composer", "lyricist"]):
        for j, raw in enumerate(row):
            names = re.split(r"[|;、/&]", raw)
            if j == 0:
                names[0] = names[0].split("(")[0].strip() or names[0]
            for a, name in enumerate(names[:2]):
                meta[i, 2 * j + a] = code(canonical(name))
    for i, (title, isrc) in relevant("song_extra_info.csv", ["name", "isrc"]):
        name = canonical(re.split(r"[|(（\[]", title)[0])
        if len(name) >= 2:
            meta[i, 6] = code("title:" + name)
        tag = canonical(isrc)
        if len(tag) == 12 and tag[7:].isdigit():
            meta[i, 7] = code("isrc:" + tag)
            meta[i, 8] = code("release:" + tag[:7])
            meta[i, 9] = int(tag[7:]) + 1
    np.save(path, meta)
    print("covered", np.sum(meta > 0, axis=0), flush=True)
    return meta

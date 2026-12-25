"""Encode the raw CSV files as compact arrays sharing one listener and song dictionary."""

import json

import numpy as np
import pandas as pd

from kkbox.config import TEST_ROWS, TRAIN_ROWS

FIELDS = {
    "user": "msno",
    "song": "song_id",
    "source": "source_type",
    "screen": "source_screen_name",
    "tab": "source_system_tab",
}


def encode(values, book):
    codes, keys = pd.factorize(values, sort=False)
    if (codes < 0).any():
        raise ValueError("Unexpected missing categorical value")
    lookup = np.fromiter(
        (book.setdefault(key, len(book)) for key in keys), dtype=np.int32, count=len(keys)
    )
    return lookup[codes]


def cache_events(data, out, split, rows, books):
    last = "target" if split == "train" else "id"
    columns = {**FIELDS, last: last}
    dtypes = {key: "string" for key in FIELDS.values()}
    dtypes[last] = "int32"
    arrays = {
        key: np.lib.format.open_memmap(
            out / f"{split}_{key}.npy",
            mode="w+",
            dtype=(np.uint8 if key == "target" else np.int32),
            shape=(rows,),
        )
        for key in columns
    }
    start = 0
    reader = pd.read_csv(
        data / f"{split}.csv",
        usecols=list(columns.values()),
        dtype=dtypes,
        keep_default_na=False,
        chunksize=150_000,
    )
    for chunk in reader:
        end = start + len(chunk)
        values = chunk[last].to_numpy()
        if last == "target" and not np.isin(values, [0, 1]).all():
            raise ValueError("Expected binary targets")
        arrays[last][start:end] = values
        for key, column in FIELDS.items():
            arrays[key][start:end] = encode(chunk[column], books[key])
        start = end
    if start != rows:
        raise ValueError(f"Expected {rows} {split} rows, received {start}")
    for arr in arrays.values():
        arr.flush()
    print(f"{split}: {rows:,} rows", flush=True)


def cache_catalog(data, out, song_book):
    groups = {"artist_name": {"": 0}, "genre_ids": {"": 0}, "language": {"": 0}}
    count = len(song_book)
    meta = {key: np.zeros(count, np.int32) for key in groups}
    meta["song_length"] = np.zeros(count, np.float32)
    fields = ["song_id", *meta]
    reader = pd.read_csv(
        data / "songs.csv",
        usecols=fields,
        dtype="string",
        keep_default_na=False,
        chunksize=150_000,
    )
    for chunk in reader:
        idx = chunk["song_id"].map(song_book).fillna(0).to_numpy(dtype=np.int32)
        keep = idx != 0
        idx = idx[keep]
        for key, book in groups.items():
            value = chunk.loc[keep, key]
            if key == "genre_ids":
                value = value.str.partition("|")[0]
            meta[key][idx] = encode(value, book)
        duration = pd.to_numeric(chunk.loc[keep, "song_length"], errors="coerce")
        meta["song_length"][idx] = duration.fillna(0).to_numpy(dtype=np.float32) / 1000
    for key, values in meta.items():
        np.save(out / f"{key}.npy", values, allow_pickle=False)


def cache_members(data, out, book):
    table = pd.read_csv(data / "members.csv", dtype=str).set_index("msno")
    if not table.index.is_unique:
        raise ValueError("Duplicate member IDs")
    table = table.reindex(list(book)[1:])
    for key, field in (("reg", "registration_init_time"), ("expiry", "expiration_date")):
        day = (pd.to_datetime(table[field], format="%Y%m%d") - pd.Timestamp("2017-01-01")).dt.days
        if day.isna().any():
            raise ValueError("Unmatched listener or missing date in members.csv")
        np.save(out / f"{key}.npy", np.r_[-30000, day.to_numpy(dtype=np.int32)])


def stamp(data):
    files = ("train.csv", "test.csv", "songs.csv", "members.csv")
    return {
        name: [str(data / name), (data / name).stat().st_size, (data / name).stat().st_mtime_ns]
        for name in files
    }


def prepare(data, cache):
    data = data.resolve()
    manifest = cache / "cache.json"
    raw = stamp(data)
    if manifest.is_file():
        if json.loads(manifest.read_text(encoding="utf-8"))["inputs"] != raw:
            raise ValueError(
                "Cached tables come from different inputs. Choose a new cache directory."
            )
        return
    cache.mkdir(parents=True, exist_ok=True)
    books = {key: {"": 0} for key in FIELDS}
    cache_events(data, cache, "train", TRAIN_ROWS, books)
    cache_events(data, cache, "test", TEST_ROWS, books)
    cache_members(data, cache, books["user"])
    cache_catalog(data, cache, books["song"])
    counts = {key: len(book) for key, book in books.items()}
    small_books = {key: books[key] for key in ("source", "screen", "tab")}
    manifest.write_text(
        json.dumps({"inputs": raw, "counts": counts, "categories": small_books}, indent=2),
        encoding="utf-8",
    )

"""Encode the KKBox CSVs in input order. Only small integer arrays survive on disk."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv


def batches(path, columns):
    if not path.exists():
        raise FileNotFoundError(f"Extract {path.name} first, including nested .7z files.")
    return csv.open_csv(
        path,
        read_options=csv.ReadOptions(block_size=8 * 1024**2),
        parse_options=csv.ParseOptions(newlines_in_values=True),
        convert_options=csv.ConvertOptions(
            include_columns=columns,
            column_types={c: pa.string() for c in columns},
            strings_can_be_null=False,
            check_utf8=True,
        ),
    )


def encode(values, table, dtype=np.int32):
    # Map batch-local dictionaries to stable, global codes. Zero means missing.
    d = pc.dictionary_encode(values)
    ids = np.asarray(
        [table.setdefault(key, len(table)) for key in d.dictionary.to_pylist()], dtype=dtype
    )
    return ids[d.indices.to_numpy()]


def number(values, dtype=np.int32):
    return pc.cast(pc.if_else(pc.equal(values, ""), "0", values), pa.from_numpy_dtype(dtype)).to_numpy()


def prepare(data, cache):
    cache.mkdir(exist_ok=True, parents=True)
    fields = ["msno", "song_id", "source_system_tab", "source_screen_name", "source_type"]
    books = {f: {"": 0} for f in fields}
    counts = {}
    for split, last in [("train", "target"), ("test", "id")]:
        cols = {f: [] for f in fields + [last]}
        for batch in batches(data / f"{split}.csv", list(cols)):
            for f in fields:
                v = encode(batch[f], books[f], np.int32 if f in fields[:2] else np.int16)
                if f in fields[:2] and not v.all():
                    raise ValueError(f"Empty {f} in {split}")
                cols[f].append(v)
            if not pc.all(
                pc.match_substring_regex(batch[last], "^[01]$" if last == "target" else "^[0-9]+$")
            ).as_py():
                raise ValueError(f"Invalid {last}")
            cols[last].append(number(batch[last], np.uint8 if last == "target" else np.int32))
        for f in list(cols):
            a = np.concatenate(cols.pop(f))
            np.save(cache / f"{split}_{f}.npy", a)
        counts[split] = len(a)
        if last == "id" and len(np.unique(a)) != len(a):
            raise ValueError("Duplicate IDs")
        if last == "target":
            counts["positive_rate"] = float(a.mean())
        print(split, counts, flush=True)
    users, songs = books["msno"], books["song_id"]
    counts.update(users=len(users) - 1, songs=len(songs) - 1)
    members = dict.fromkeys(["city", "bd", "gender", "registered_via", "registration_init_time"])
    for f in members:
        members[f] = np.zeros(len(users), dtype=np.int32)
    for b in batches(data / "members.csv", ["msno", *members]):
        idx = np.array([users.get(k, 0) for k in b["msno"].to_pylist()])
        for f in members:
            v = b[f]
            if f == "gender":
                v = np.array([{"female": 1, "male": 2}.get(s, 0) for s in v.to_pylist()])
            else:
                v = number(v)
                if f == "bd":
                    v = np.where((v >= 8) & (v <= 85), v, 0)
            members[f][idx] = v
    meta = {
        f: np.zeros(len(songs), dtype=np.int32)
        for f in ["artist", "genre", "length", "language", "year", "country"]
    }
    artist, genre, country = ({"": 0} for _ in range(3))
    for b in batches(
        data / "songs.csv", ["song_id", "artist_name", "genre_ids", "song_length", "language"]
    ):
        idx = np.array([songs.get(k, 0) for k in b["song_id"].to_pylist()])
        use = idx > 0
        idx = idx[use]
        b = b.filter(pa.array(use))
        meta["artist"][idx] = encode(b["artist_name"], artist)
        genres = pa.array([g.split("|")[0] for g in b["genre_ids"].to_pylist()], type=pa.string())
        meta["genre"][idx] = encode(genres, genre)
        meta["length"][idx] = number(b["song_length"]) // 1000
        meta["language"][idx] = number(b["language"], np.float64).astype(np.int32) + 2
    extra = data / "song_extra_info.csv"
    if extra.exists():
        for b in batches(extra, ["song_id", "isrc"]):
            idx = np.array([songs.get(k, 0) for k in b["song_id"].to_pylist()])
            use = idx > 0
            codes = b["isrc"].filter(pa.array(use)).to_pylist()
            years = np.array(
                [int(s[5:7]) if len(s) == 12 and s[5:7].isdecimal() else -1 for s in codes],
                dtype=np.int32,
            )
            meta["year"][idx[use]] = np.where(years < 0, 0, years + np.where(years <= 17, 2000, 1900))
            meta["country"][idx[use]] = encode(
                pa.array([s[:2] for s in codes], type=pa.string()), country
            )
    for f, values in {**meta, **members}.items():
        values[0] = 0
        np.save(cache / f"{f}.npy", values)
    counts.update(
        artists=len(artist) - 1,
        genres=len(genre) - 1,
        missing_song_info=int((meta["artist"][1:] == 0).sum()),
        context_codes={f: books[f] for f in fields[2:]},
    )
    (cache / "dataset.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    args = p.parse_args()
    prepare(args.data, args.cache)

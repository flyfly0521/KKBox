"""Stream a prediction file and the reference CSV side by side, tracking unique IDs."""

import argparse
import csv
import hashlib
import math
from itertools import zip_longest
from pathlib import Path


def verify(file, reference):
    seen = set()
    with (
        file.open(encoding="utf-8-sig", newline="") as fs,
        reference.open(encoding="utf-8-sig", newline="") as fr,
    ):
        sub, ref = csv.reader(fs), csv.reader(fr)
        if next(sub) != ["id", "target"]:
            raise ValueError("Expected id,target")
        j = next(ref).index("id")
        for k, (a, b) in enumerate(zip_longest(sub, ref), start=2):
            if a is None or b is None or len(a) != 2 or a[0] != b[j]:
                raise ValueError(f"Invalid columns, length or test order at line {k}")
            code, value = int(a[0]), float(a[1])
            if code in seen or not math.isfinite(value) or not (0 <= value <= 1):
                raise ValueError(f"Repeated ID or invalid probability at line {k}")
            seen.add(code)
    if not seen:
        raise ValueError("Empty predictions")
    with file.open("rb") as fp:
        print("OK", len(seen), "unique ids. SHA256", hashlib.file_digest(fp, "sha256").hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("submission", type=Path)
    p.add_argument("reference", type=Path, help="sample_submission.csv or test.csv")
    args = p.parse_args()
    verify(args.submission, args.reference)

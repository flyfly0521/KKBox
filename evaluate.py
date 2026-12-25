"""Recompute held-out metrics from the original train.csv and saved predictions (no GPU)."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pyarrow.csv as arrow
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=["development", "validation"], default="validation"
    )
    parser.add_argument(
        "--predictions", type=Path, help="Optional probabilities.npy from run.py"
    )
    args = parser.parse_args()
    source = args.predictions or ROOT / "results" / (args.split + ".npy")
    scores = np.load(source, allow_pickle=False)
    raw = arrow.read_csv(
        ROOT / "data/train.csv",
        convert_options=arrow.ConvertOptions(include_columns=["target"]),
    )
    if raw.num_rows != 7377418:
        raise ValueError("Expected the original training table in input order")
    k = 3 if args.split == "development" else 4
    edges = np.linspace(0, raw.num_rows, 6, dtype=int)
    target = raw["target"].to_numpy()[edges[k] : edges[k + 1]]
    if target.shape != scores.shape or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError("Invalid score vector")
    auc = roc_auc_score(target, scores)
    loss = log_loss(target, scores)
    print(f"{args.split}: {len(target):,} rows | AUC {auc:.9f} | Log loss {loss:.9f}")
    if args.predictions is None:
        with (ROOT / "results/metrics.csv").open(newline="") as fp:
            ref = next(r for r in csv.DictReader(fp) if r["split"] == args.split)
        np.testing.assert_allclose(
            [auc, loss], [float(ref["auc"]), float(ref["logloss"])], atol=1e-8, rtol=0
        )
        print("Verified against results/metrics.csv")


if __name__ == "__main__":
    main()

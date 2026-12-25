"""Command line entry point: check, score, replay or train the replay-prediction model."""

import argparse
import json
from pathlib import Path

from kkbox.config import CACHE, RAW, RESULTS, STAGE1, STAGE2, TEST, VALIDATION
from kkbox.evaluation.submission import verify
from kkbox.utils import digest, read_json, write_json


def check():
    """Verify checksum, format and row IDs of the submission. Standard library only."""
    path = RESULTS / "submission.csv"
    if digest(path) != read_json(RESULTS / "submission_check.json")["sha256"]:
        raise ValueError("Submission checksum mismatch")
    reference = RAW / "test.csv"
    verify(path, reference if reference.is_file() else STAGE1 / "submission.csv")


def score():
    """Recompute the validation metrics from saved predictions."""
    import numpy as np

    from kkbox.evaluation.report import evaluate

    report = evaluate(np.load(RESULTS / "validation.npy"))
    saved = read_json(RESULTS / "metrics.json")["final"]["auc"]
    np.testing.assert_allclose(report["final"]["auc"], saved, rtol=0, atol=1e-12)
    print(json.dumps(report, indent=2))


def replay():
    """Recompute predictions from saved models and compare them with the saved results."""
    import numpy as np
    import pandas as pd

    from kkbox.models.stage2 import apply

    for k in (VALIDATION, TEST):
        if k == VALIDATION:
            saved = np.load(RESULTS / "validation.npy")
        else:
            saved = pd.read_csv(RESULTS / "submission.csv").target.to_numpy()
        np.testing.assert_allclose(apply(k, STAGE2)[0], saved, rtol=0, atol=1e-10)
        print("Replay verified on partition", k, flush=True)


def train(stage, out):
    """Retrain one stage into an empty directory. Stage 2 builds on models/stage1."""
    import numpy as np

    from kkbox.evaluation.report import evaluate, export
    from kkbox.models import stage1, stage2

    if stage == 1:
        stage1.fit(out)
        stage1.save_predictions(out)
        return
    stage1.recover_development_scores()
    stage2.fit(out)
    r, change, parts = stage2.apply(VALIDATION, out)
    np.save(out / "validation.npy", r)
    report = evaluate(r, change, parts)
    write_json(out / "metrics.json", report)
    print(json.dumps(report, indent=2))
    export(stage2.apply(TEST, out)[0], out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for func in (check, score, replay):
        commands.add_parser(func.__name__, help=func.__doc__)
    sub = commands.add_parser("train", help=train.__doc__)
    sub.add_argument("--stage", type=int, choices=(1, 2), default=2)
    sub.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    args = parser.parse_args()
    if args.command == "check":
        check()
        return
    if args.command == "train":
        if args.out.exists() and any(args.out.iterdir()):
            parser.error("Choose a new or empty output directory")
        args.out.mkdir(parents=True, exist_ok=True)

    from kkbox.data.prepare import prepare

    prepare(RAW, CACHE)
    if args.command == "train":
        train(args.stage, args.out)
    else:
        {"score": score, "replay": replay}[args.command]()


if __name__ == "__main__":
    main()

"""KKBox cross-episode recommendation. All paths are relative to this project by default."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from check_submission import verify

SEEDS = (2041, 2042, 2043)
SPLIT = {"development": 3, "validation": 4, "test": 5}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finish(out, data, cache, network, split, mode):
    import numpy as np

    f = SPLIT[split]
    p = np.mean([np.load(network / f"memory_full_{f}_{s}.npy") for s in SEEDS], dtype=np.float64, axis=0)
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Invalid probabilities")
    result = dict(split=split, rows=len(p), mean=float(p.mean()), seeds=SEEDS)
    if f < 5:
        from sklearn.metrics import log_loss, roc_auc_score

        edges = json.loads((cache / "features.json").read_text())["edges"]
        y = np.load(cache / "train_target.npy", mmap_mode="r")[edges[f] : edges[f + 1]]
        result.update(auc=float(roc_auc_score(y, p)), logloss=float(log_loss(y, p)))
        np.save(out / "probabilities.npy", p)
    else:
        ids = np.load(cache / "test_id.npy")
        if ids.shape != p.shape:
            raise ValueError("Unaligned test IDs")
        tmp = out / "submission.tmp"
        with tmp.open("w", encoding="ascii", newline="") as fp:
            fp.write("id,target\n")
            for i, x in zip(ids, p):
                fp.write(f"{i},{x:.8f}\n")
        verify(tmp, data / "test.csv")
        tmp.replace(out / "submission.csv")
        result["sha256"] = digest(out / "submission.csv")
        if mode == "replay":
            result["identical_to_reference"] = result["sha256"] == digest(
                ROOT / "results/submission.csv"
            )
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["verify", "replay", "train"], default="verify")
    parser.add_argument("--split", choices=SPLIT, default="test")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--torch-python", default=sys.executable)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = args.data.resolve()
    if args.mode == "verify":
        if args.split != "test":
            parser.error("Use --mode replay or train for a held-out split.")
        result = ROOT / "results/submission.csv"
        verify(result, data / "test.csv")
        if digest(result) != json.loads((ROOT / "results/score.json").read_text())["sha256"]:
            raise ValueError("Submission checksum mismatch")
        return
    f = SPLIT[args.split]
    replay = args.mode == "replay"
    folds = [f] if replay else list(range(1, f + 1))
    out = (args.out or ROOT / "runs" / (args.mode + "_" + args.split)).resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Choose an empty output directory with --out.")
    for name in ("train", "test", "songs", "song_extra_info", "members"):
        if not (data / (name + ".csv")).is_file():
            raise FileNotFoundError(data / (name + ".csv"))
    cache, features, network = [out / name for name in ("cache", "features", "network")]
    network.mkdir(parents=True, exist_ok=True)

    def run(script, *opts, gpu=False):
        print(">>", script, flush=True)
        cmd = [
            args.torch_python if gpu else sys.executable,
            "-B",
            "-u",
            ROOT / "src" / (script + ".py"),
            "--cache",
            cache,
            *opts,
        ]
        subprocess.run(list(map(str, cmd)), check=True)

    run("prepare", "--data", data)
    for script in ("features", "taste", "geometry", "listening_context", "transitions"):
        run(script, "--blocks", *folds)
    shutil.copyfile(ROOT / "schema/base_columns.json", cache / "base_columns.json")
    run("returns", "--folds", *folds)
    for script in ("cooccurrence", "cross_run", "order", "playlist", "gap"):
        run(script, "--out", features, "--folds", *folds)
    net = ["--aux", features, "--context", features, "--out", network]
    run("network", *net, "--encode-only", "--folds", *folds, gpu=True)
    run("retrieve", "--out", network, "--folds", *folds, "--workers", args.workers)
    run("pool", *net, "--folds", *folds)
    for folder, keys in [
        (cache, ["base", "flow", "revisit"]),
        (features, ["extra", "cross", "order", "playlist", "gap"]),
        (network, ["pair", "pool"]),
    ]:
        for key in keys:
            name = key + "_columns.json"
            if json.loads((folder / name).read_text()) != json.loads(
                (ROOT / "schema" / name).read_text()
            ):
                raise ValueError("Unexpected schema " + key)
    if replay:
        for seed in SEEDS:
            name = f"memory_{f}_{seed}.pt"
            shutil.copyfile(ROOT / "weights" / name, network / name)
    run("network", *net, "--folds", f, "--seeds", *SEEDS, *(["--replay"] if replay else []), gpu=True)
    finish(out, data, cache, network, args.split, args.mode)


if __name__ == "__main__":
    main()

import json

import numpy as np
import torch
from sequence import prepare


def load_matrix(args, folds, mask):
    # Keep the query off GPU until fitting ends. Each feature batch is transformed
    # independently. A disk cache avoids repeated normalization in ablations.
    src, out = args.aux, args.out
    columns = []
    for kind in args.groups:
        columns.extend(json.loads((out / (kind + "_columns.json")).read_text()))
    selected = [
        j for j, name in enumerate(columns) if any(name.startswith(prefix + "_") for prefix in mask)
    ]
    if mask and not selected:
        raise ValueError("Empty mask")
    width = 294 + 52 + 56 + 64 + len(columns)
    users = []
    edges = json.loads((args.cache / "features.json").read_text())["edges"]

    def get(name):
        return np.load(args.cache / (name + ".npy"), mmap_mode="r")

    for f in folds:
        u = get("test_msno") if f == 5 else get("train_msno")[edges[f] : edges[f + 1]]
        users.append(u)
        base = out / f"base{f}.npy"
        if not base.exists():
            x, _, _ = prepare(args.cache, f, args.device, "revisit", True)
            np.save(out / f"base{f}.partial.npy", x.cpu().numpy())
            (out / f"base{f}.partial.npy").replace(base)
            del x
    torch.cuda.empty_cache()
    data = torch.empty((sum(map(len, users)) + 1, width), device=args.device, dtype=torch.int8)
    data[0] = 0
    offset = 1
    if json.loads((src / "extra_columns.json").read_text())[52] != "history_user_adjusted_4":
        raise ValueError("Unexpected auxiliary feature order")
    for f, u in zip(folds, users):
        x = np.load(out / f"base{f}.npy", mmap_mode="r")
        data[0, :294] = torch.from_numpy(x[0].copy()).to(args.device)
        blocks = [x[1:]]
        for kind in ("extra", "cross", "order", *args.groups):
            path = src if kind in ("extra", "cross", "order") else out
            arr = np.load(path / f"{kind}{f}.npy", mmap_mode="r")
            blocks.append(arr[:, :52] if kind == "extra" else arr)
        if (
            any(len(q) != len(u) or q.dtype != np.int8 for q in blocks)
            or sum(q.shape[1] for q in blocks) != width
        ):
            raise ValueError(f"Misaligned input in block {f}")
        for a in range(0, len(u), 32768):
            buf = np.concatenate([q[a : a + 32768] for q in blocks], axis=1)
            if selected:
                buf[:, np.array(selected) + 466] = 0
            data[offset + a : offset + a + len(buf)] = torch.from_numpy(buf).to(args.device)
        offset += len(u)
    return data, users

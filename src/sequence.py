import json

import numpy as np
import torch
from encoding import TOKENS, arrange
from torch import nn


def windows(users, width, offset=0):
    """Each valid index occurs once. Row -1 is padding, never another user's event."""
    if not 0 <= offset < width or len(users) == 0:
        raise ValueError("Invalid window size, offset or empty user vector")
    order = np.argsort(users, kind="stable").astype(np.int32)
    start = np.r_[0, 1 + np.flatnonzero(np.diff(users[order]))].astype(np.int32)
    size = np.diff(np.r_[start, len(users)]).astype(np.int32)
    # Only long histories need shifted boundaries. Keep short histories together.
    pad = np.where(size > width, offset, 0).astype(np.int32)
    nwin = (size + pad + width - 1) // width
    base = np.cumsum(nwin, dtype=np.int32) - nwin
    slot = np.arange(len(order), dtype=np.int32) + np.repeat(base * width + pad - start, size)
    matrix = np.full(int(nwin.sum()) * width, -1, dtype=np.int32)
    matrix[slot] = order
    return matrix.reshape(-1, width)


class SequenceNet(nn.Module):
    def __init__(self, width, local=False):
        super().__init__()
        self.local = local
        self.k = len(TOKENS)
        self.register_buffer("offsets", torch.tensor([0] + list(np.cumsum(list(TOKENS.values())))[:-1]))
        self.emb = nn.Embedding(sum(TOKENS.values()), 6)
        self.encode = nn.Sequential(
            nn.Linear(width + 5 * self.k, 160, bias=False),
            nn.BatchNorm1d(160),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.seq = nn.GRU(160, 64, batch_first=True, bidirectional=True)
        self.fuse = nn.Sequential(
            nn.Linear(160 + 128, 128, bias=False), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.20)
        )
        self.skip = nn.Linear(160, 128, bias=False)
        self.head = nn.Linear(128, 1)


def prepare(c, fold, device, extra, replay=False):
    cols = json.loads((c / "base_columns.json").read_text())
    cols["flow"] = json.loads((c / "flow_columns.json").read_text())
    if extra:
        cols[extra] = json.loads((c / (extra + "_columns.json")).read_text())
    edges = json.loads((c / "features.json").read_text())["edges"]
    width = sum(map(len, cols.values()))
    y = (
        np.empty(0, np.uint8)
        if replay
        else np.load(c / "train_target.npy", mmap_mode="r")[edges[1] : edges[fold]].copy()
    )
    train = torch.as_tensor(np.r_[0, y], dtype=torch.float32, device=device)
    m = len(np.load(c / f"x{fold}.npy", mmap_mode="r"))
    # Signed 8-bit storage for clipped numbers. Shift categorical codes by -128.
    data = torch.zeros((len(y) + m + 1, width), device=device, dtype=torch.int8)
    data[0, : len(TOKENS)] = -128
    groups = []
    for i in range(fold if replay else 1, fold + 1):
        u = (
            np.load(c / "test_msno.npy")
            if i == 5
            else np.load(c / "train_msno.npy", mmap_mode="r")[edges[i] : edges[i + 1]]
        )
        groups.append(u)
        lo = 1 if replay else edges[i] - edges[1] + 1
        block = torch.empty((len(u), width), device=device, dtype=torch.float16)
        arrange(c, cols, i, block, "scaled")
        k = len(TOKENS)
        if block[:, :k].max() > 255:
            raise ValueError("Category exceeds uint8 capacity")
        for a in range(0, len(u), 65536):
            b = block[a : a + 65536]
            b[:, :k] -= 128
            b[:, k:] = (b[:, k:] * 25).round()
            data[lo + a : lo + a + len(b)] = b
        del block, b
    return data, train, groups


def index(groups, width, shift, device, start=1):
    all_ids = []
    for group in groups:
        ids = windows(group, width, shift)
        ids = np.where(ids >= 0, ids + start, 0)
        all_ids.append(ids)
        start += len(group)
    return torch.from_numpy(np.concatenate(all_ids)).to(device)

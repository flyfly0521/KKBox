"""Train and run the cross-episode listener memory network."""

import argparse
import gc
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from attention import Hybrid, predict
from matrix import load_matrix
from sequence import index, prepare
from torch import nn
from torch.nn import functional as F


def memory(folder, folds, groups, device, host_edges=False):
    # Concatenate independent blocks. Index zero always denotes an absent episode.
    sizes = [len(np.load(folder / f"pool{f}.npy", mmap_mode="r")) for f in folds]
    total = 1 + sum(map(len, groups))
    slots = torch.zeros((total, 4), dtype=torch.int32, device=device)
    pair = torch.zeros((total, 4, 16), dtype=torch.int8, device="cpu" if host_edges else device)
    summary = torch.zeros((1 + sum(sizes), 64), dtype=torch.int8, device=device)
    i = j = 1
    for f, g, count in zip(folds, groups, sizes):

        def fetch(key):
            return np.load(folder / f"{key}{f}.npy", mmap_mode="r")

        n = len(g)
        ids = fetch("slot")
        vals = fetch("edge")
        if ids.shape != (n, 4) or vals.shape != (n, 4, 16) or ids.min() < 0 or ids.max() > count:
            raise ValueError("Invalid slots")
        for lo in range(0, n, 65536):
            hi = min(lo + 65536, n)
            block = ids[lo:hi]
            slots[i + lo : i + hi] = torch.from_numpy(np.where(block, block + (j - 1), 0)).to(device)
            pair[i + lo : i + hi] = torch.from_numpy(vals[lo:hi].copy()).to(pair.device)
        summary[j : j + count] = torch.from_numpy(fetch("pool").copy()).to(device)
        i += n
        j += count
    return slots, pair, summary


class MemoryHybrid(Hybrid):
    """Two learned attention heads read a few candidate-dependent episode slots."""

    def __init__(self, width, bank, mode="full"):
        super().__init__(width)
        self.bank = bank
        self.mode = mode
        self.keyval = nn.Sequential(nn.Linear(80, 64), nn.SiLU(), nn.Linear(64, 66))
        self.query = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 32))
        self.readout = nn.Sequential(nn.Linear(32, 48), nn.SiLU(), nn.Dropout(0.16), nn.Linear(48, 32))
        self.match = nn.Linear(128, 32)
        self.update = nn.Sequential(
            nn.Linear(64, 32), nn.SiLU(), nn.Dropout(0.15), nn.Linear(32, 1, bias=False)
        )
        self.confidence = nn.Linear(128, 1)

    def read(self, ids, subject, edges=None):
        slots, pair, summary = self.bank
        slot = slots.index_select(0, ids)
        rel = pair.index_select(0, ids) if edges is None else edges
        valid = slot != 0
        features = summary.index_select(0, slot.flatten()).view(-1, 4, 64)
        z = self.keyval(torch.cat((features.float() / 25, rel.float() / 32), dim=2))
        k, v, bias = z.split([32, 32, 2], dim=-1)
        q = self.query(subject).view(-1, 1, 2, 16)
        scores = (q * k.reshape(-1, 4, 2, 16)).sum(-1) * 0.25 + bias
        # A zero-value null slot handles empty memory and weak matches.
        scores = scores.masked_fill(~valid.unsqueeze(2), -1.0e4)
        attention = F.pad(scores, (0, 0, 0, 1)).softmax(dim=1)[:, :4]
        context = (attention.unsqueeze(-1) * v.reshape(-1, 4, 2, 16)).sum(1).reshape(-1, 32)
        read = self.readout(context)
        output = self.update(torch.cat([read, read * self.match(subject)], 1))
        return (output * self.confidence(subject).sigmoid()).flatten() * valid.any(dim=1)

    def forward(self, data, ids, edges=None):
        b, l = ids.shape
        rows = ids.flatten()
        x = data.index_select(0, rows)
        cat = self.emb(x[:, : self.k].long() + 128 + self.offsets).flatten(1)
        h = self.encode(torch.cat([x[:, self.k :].float() / 25.0, cat], 1))
        mask = ids > 0
        ctx, _ = self.seq(h.view(b, l, -1) * mask.unsqueeze(-1))
        joint = torch.cat([h, ctx.reshape(-1, 128)], dim=1)
        short = self.skip(h)
        local = self.fuse(joint) + short
        x = local.view(b, l, 128)
        q, k, v = self.qkv(self.norm(x)).view(b, l, 3, 4, 32).permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        z = x + self.out(z.transpose(1, 2).reshape(b, l, 128))
        z = (z + self.ff(z)).flatten(0, 1)
        logits = torch.cat([self.expert(short), self.head(local), self.global_head(z)], 1)
        base = (logits * self.gate(joint).softmax(-1)).sum(1)
        return (base + self.read(rows, z, edges)).view(b, l)


def batch_data(a, folds, host_edges=False):
    opts = SimpleNamespace(
        cache=a.cache, aux=a.aux, out=a.context, groups=["playlist", "gap"], device=a.device
    )
    data, groups = load_matrix(opts, folds, [])
    return data, groups, memory(a.out, folds, groups, a.device, host_edges)


def train(a, f):
    dev, bs, w = a.device, a.batch, 48
    t = time.monotonic()
    # On 6 GB cards keep the full-training edge table and window indices in host
    # memory. Transfer the identical selected rows, in the same random order.
    host = f == 5 and dev == "cuda"
    data, groups, bank = batch_data(a, range(1, f), host)
    edges = json.loads((a.cache / "features.json").read_text())["edges"]
    y = np.load(a.cache / "train_target.npy", mmap_mode="r")[edges[1] : edges[f]]
    target = torch.as_tensor(np.r_[0, y], dtype=torch.float32, device=dev)
    assert len(data) == len(target)
    window_device = "cpu" if host else dev
    windows = [index(groups, w, s, window_device) for s in (0, w // 2, w // 4, 3 * w // 4)]
    print("train", a.tag, f, tuple(data.shape), flush=True)
    steps = sum((len(windows[ep % 4]) + bs - 1) // bs for ep in range(5))
    for seed in a.seeds:
        torch.manual_seed(seed)
        model = MemoryHybrid(data.shape[1], bank, a.fit_mode).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.015, fused=dev == "cuda")
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=0.003, total_steps=steps, pct_start=0.12, div_factor=8
        )
        for ep in range(5):
            ids = windows[ep % 4]
            total = torch.zeros((), device=dev)
            for chunk in torch.randperm(len(ids), device=dev).to(window_device).split(bs):
                batch = ids.index_select(0, chunk)
                edges = None
                if host:
                    edges = bank[1].index_select(0, batch.flatten()).to(dev, non_blocking=True)
                    batch = batch.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                pred = model(data, batch, edges)
                raw = F.binary_cross_entropy_with_logits(pred, target[batch.long()], reduction="none")
                mask = batch > 0
                loss = (raw * mask).sum() / mask.sum()
                loss.backward()
                opt.step()
                sched.step()
                total += (raw.detach() * mask).sum()
            peak = round(torch.cuda.max_memory_allocated() / 1.0e6) if dev == "cuda" else 0
            print(
                a.tag,
                f,
                seed,
                ep + 1,
                round(total.item() / len(y), 6),
                peak,
                "MB",
                round(time.monotonic() - t, 1),
                flush=True,
            )
        torch.save(model.state_dict(), a.out / f"{a.tag}_{f}_{seed}.pt")
        del model, opt, sched


def inference(a, f):
    t = time.monotonic()
    data, groups, bank = batch_data(a, [f])
    windows = [index(groups, 48, s, a.device) for s in (0, 24)]
    for seed in a.seeds:
        model = MemoryHybrid(data.shape[1], bank).to(a.device)
        state = torch.load(a.out / f"{a.tag}_{f}_{seed}.pt", map_location=a.device, weights_only=True)
        model.load_state_dict(state)
        for mode in a.modes:
            model.mode = mode
            q = np.mean([predict(model, data, ids, 0, a.batch * 2, None) for ids in windows], axis=0)
            if not np.isfinite(q).all() or q.min() <= 0 or q.max() >= 1:
                raise ValueError("Invalid predictions or incomplete coverage")
            name = f"{a.tag}_{mode}_{f}_{seed}"
            np.save(a.out / (name + ".npy"), q)
            print(name, "mean", float(q.mean()), "seconds", round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ["cache", "aux", "context", "out"]:
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[2041, 2042, 2043])
    ap.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[3])
    ap.add_argument("--encode-only", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--tag", default="memory")
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--fit-mode", choices=["full"], default="full")
    ap.add_argument("--modes", nargs="+", choices=["full"], default=["full"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    for fold in args.folds:
        if args.encode_only:
            x, _, _ = prepare(args.cache, fold, args.device, "revisit", True)
            np.save(args.context / f"base{fold}.npy", x.cpu().numpy())
            del x
            torch.cuda.empty_cache()
            continue
        if fold not in (3, 4, 5):
            ap.error("Training or predicting requires fold 3, 4 or 5")
        if not args.replay:
            train(args, fold)
            gc.collect()
            torch.cuda.empty_cache()
        inference(args, fold)
        gc.collect()
        torch.cuda.empty_cache()

import numpy as np
import torch

TOKENS = {
    "tab": 16,
    "source": 16,
    "screen": 32,
    "prev_source": 16,
    "next_source": 16,
    "prev_screen": 32,
    "next_screen": 32,
    "genre": 256,
    "language": 256,
    "country": 512,
    "gender": 8,
    "city": 64,
    "via": 32,
}


def arrange(cache, columns, i, dest, transform):
    """Normalize within a visible unlabeled batch. No query labels are used."""
    src = [np.load(cache / f"{key}{i}.npy", mmap_mode="r") for key in columns]
    names = sum(columns.values(), [])
    num = [j for j, key in enumerate(names) if key not in TOKENS]
    cat = [names.index(key) for key in TOKENS]
    device = dest.device
    n = len(dest)
    limits = torch.tensor(list(TOKENS.values()), device=device)
    ncat = len(cat)
    mu = torch.zeros(len(num), device=device)
    ms = torch.zeros_like(mu)
    for start in range(0, n, 65536):
        sl = slice(start, min(n, start + 65536))
        x = torch.from_numpy(np.concatenate([v[sl] for v in src], axis=1)).to(device)
        codes = x[:, cat] + 1
        if codes.min() < 0 or (codes >= limits).any():
            raise ValueError("Category outside the embedding dictionary")
        z = x[:, num]
        if transform == "log":
            z = torch.asinh(z)
        else:
            z = torch.sign(z) * torch.log1p(z.abs() * 4)
        dest[sl, :ncat] = codes
        dest[sl, ncat:] = z
        mu += z.sum(dim=0)
        ms += (z * z).sum(dim=0)
    mu /= n
    sd = (ms / n - mu.square()).clamp_min(0.0001).sqrt()
    for start in range(0, n, 65536):
        z = dest[start : start + 65536, ncat:]
        z.copy_(((z.float() - mu) / sd).clamp(-5, 5))

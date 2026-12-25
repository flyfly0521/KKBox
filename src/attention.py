import torch
from sequence import SequenceNet
from torch import nn


class Hybrid(SequenceNet):
    """Local recurrence followed by one masked Transformer layer and per-row expert weights."""

    def __init__(self, width):
        super().__init__(width)
        self.norm = nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 384, bias=False)
        self.out = nn.Linear(128, 128, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 192), nn.SiLU(), nn.Dropout(0.18), nn.Linear(192, 128)
        )
        self.gate = nn.Sequential(nn.Linear(288, 48), nn.SiLU(), nn.Linear(48, 3))
        self.expert = nn.Linear(128, 1)
        self.global_head = nn.Sequential(nn.LayerNorm(128), nn.Dropout(0.15), nn.Linear(128, 1))


@torch.no_grad()
def predict(net, data, valid, n, batch, bias):
    net.eval()
    pred = torch.zeros(len(data) - n, device=data.device)
    for ids in valid.split(batch):
        logits = net(data, ids)
        if bias is not None:
            logits = logits + bias[ids.long()]
        pred[(ids - n).clamp_min(0).long()] = logits.sigmoid()
    return pred[1:].cpu().numpy()

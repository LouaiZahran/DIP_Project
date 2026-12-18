"""Single-factor DehazeXL experiments for the pinned FP32 mini training protocol."""
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

TRIALS = ("haze-steering", "dual-scale", "boundary-loss")
PATCH = 256
BAND = 4


def seam_errors(prediction, target):
    """Per-image RGB MAE in the union of internal boundary bands and across-seam gradient MAE."""
    error = prediction - target
    bands, jumps = [], []
    for axis in (-1, -2):
        x = error.transpose(axis, -1)
        cuts = torch.arange(PATCH, x.size(-1), PATCH, device=x.device)
        if cuts.numel() == 0:
            raise ValueError("Expected at least two patches per axis")
        jumps.append((x.index_select(-1, cuts) - x.index_select(-1, cuts - 1)).abs().mean((1, 2, 3)))
        bands.append((cuts[:, None] + torch.arange(-BAND, BAND, device=x.device)).flatten())
    columns, rows = bands
    vertical = error.index_select(-1, columns).abs()
    horizontal = error.index_select(-2, rows).abs()
    overlap = vertical.index_select(-2, rows)
    count = vertical[0].numel() + horizontal[0].numel() - overlap[0].numel()
    mae = (vertical.sum((1, 2, 3)) + horizontal.sum((1, 2, 3)) - overlap.sum((1, 2, 3))) / count
    return mae, (jumps[0] + jumps[1]) / 2


class GlobalAttention(nn.Module):
    """Use the original projections with exact attention on the mini crop's 32x32 grid."""
    def __init__(self, original, steering):
        super().__init__()
        self.qkv, self.proj = original.qkv, original.proj
        self.heads = original.num_heads
        self.steering = steering
        if steering:
            dim = self.qkv.in_features
            self.head = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1), nn.Sigmoid())
            self.gate = nn.Linear(dim, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        b, length, dim = x.shape
        side = isqrt(length)
        if side * side != length or side % 2:
            raise ValueError("Expected an even square grid")
        q, k, v = self.qkv(x).reshape(b, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if self.steering:
            self.scores = self.head(x).squeeze(-1)
            # Gate the change in logits, preserving baseline attention for a closed gate.
            strength = 2 * self.scores * self.gate(x).squeeze(-1).sigmoid()
            bias = strength[:, None, :, None] * (1 - self.scores[:, None, None, :])
        else:
            def extend(t):
                grid = t.reshape(b, self.heads, side // 2, 2, side // 2, 2, -1)
                pooled = grid.mean((3, 5)).flatten(2, 3)
                return torch.cat((t, pooled), dim=2)
            k, v = extend(k), extend(v)
            bias = None
        logits = (q @ k.transpose(-1, -2)) * (q.size(-1) ** -0.5)
        if bias is not None:
            logits = logits + bias
        output = logits.softmax(-1) @ v
        return self.proj(output.transpose(1, 2).reshape(b, length, dim))


def configure(model, variant, lr, architecture):
    if variant not in TRIALS:
        raise ValueError(variant)
    layers = model.bottleneck.layers
    if variant != "boundary-loss":
        with torch.random.fork_rng(devices=[]):
            for layer in layers:
                layer.attn = GlobalAttention(layer.attn, variant == "haze-steering").cuda()
    architecture["trial"] = variant
    architecture["parameters"] = sum(p.numel() for p in model.parameters())
    architecture["intervention"] = {
        "haze-steering": "2 * sigmoid(gate) * s_i * (1-s_j), residual MAE / 0.25, auxiliary L1 weight 0.05",
        "dual-scale": "append 2x2 mean-pooled keys and values in both layers",
        "boundary-loss": "0.1 * (4px each side band MAE + target-relative seam gradient MAE) / 2",
    }[variant]

    def objective(hazy, clear):
        prediction = model(hazy)
        loss = F.l1_loss(prediction, clear)
        if variant == "haze-steering":
            side = isqrt(layers[0].attn.scores.size(1))
            residual = (hazy - clear).abs().mean(1, keepdim=True)
            target = F.adaptive_avg_pool2d(residual, side).flatten(1).div(0.25).clamp_max(1)
            auxiliary = torch.stack([F.l1_loss(layer.attn.scores, target) for layer in layers])
            loss = loss + 0.05 * auxiliary.mean()
        elif variant == "boundary-loss":
            band, jump = seam_errors(prediction, clear)
            loss = loss + 0.05 * (band + jump).mean()
        return prediction, loss

    return model, torch.optim.Adam(model.parameters(), lr=lr), objective, architecture

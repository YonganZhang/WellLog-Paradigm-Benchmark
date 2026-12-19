# Attention blocks from phase2/backbones.py, no legacy model or feature adapter.
"""Encoder adaptations for log windows; all arms use a scalar RHOB readout."""
import math

import torch
from torch import nn
from torch.nn import functional as F

NAMES = ("RNN", "GRU", "LSTM", "BiLSTM", "Transformer", "Informer", "Reformer")
ARMS = ("Reg-Terminal", "Reg-Center", "Reg-Seq2Seq", "Imp-Masked")


class ProbSparse(nn.Module):
    """Sample keys, select high-sparsity queries, use global mean for the others."""
    def __init__(self, width, heads, factor=3, maximum=512):
        super().__init__()
        self.h, self.factor = heads, factor
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.register_buffer("uniform", torch.rand(maximum, math.ceil(factor*math.log(maximum))))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        n = min(t, math.ceil(self.factor*math.log(t)))
        sample = (self.uniform[:t, :n] * t).long()
        approx = (q.unsqueeze(-2) * k[:, :, sample, :]).sum(-1)
        rank = approx.amax(-1) - approx.mean(-1)
        ix = rank.topk(n, dim=-1).indices[..., None].expand(-1, -1, -1, d//self.h)
        scores = q.gather(2, ix) @ k.transpose(-1, -2) / math.sqrt(d//self.h)
        ctx = v.mean(2, keepdim=True).expand_as(v).scatter(2, ix, scores.softmax(-1) @ v)
        return self.out(ctx.transpose(1, 2).reshape(b, t, d))


class LSH(nn.Module):
    """Multi-round signed projections and sorted bucket-local attention."""
    def __init__(self, width, heads, rounds=4, buckets=8, chunk=16):
        super().__init__()
        self.h, self.chunk = heads, chunk
        self.qk = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.register_buffer("rotation", torch.randn(rounds, heads, width//heads, buckets//2))

    def forward(self, x):
        b, t, d = x.shape
        h, dim, c = self.h, d // self.h, min(self.chunk, t)
        q = self.qk(x).reshape(b, t, h, dim).transpose(1, 2)
        v = self.value(x).reshape(b, t, h, dim).transpose(1, 2)
        rot = torch.einsum("bhtd,rhdk->rbhtk", q.detach(), self.rotation)
        hashes = torch.cat((rot, -rot), -1).argmax(-1)
        pad = (-t) % c
        outputs, norms = [], []
        for buckets in hashes:
            order = buckets.argsort(stable=True)
            inverse = order.argsort()
            def sort_chunks(z):
                z = z.gather(2, order[..., None].expand_as(z))
                return F.pad(z, (0, 0, 0, pad)).view(b, h, -1, c, dim)
            def neighbors(z):
                return torch.cat((z.roll(1, 2), z), dim=3)
            q_sorted, v_sorted = sort_chunks(q), sort_chunks(v)
            ids = F.pad(buckets.gather(2, order), (0, pad), value=-1).view(b, h, -1, c)
            keys = F.normalize(neighbors(q_sorted), dim=-1)
            scores = (q_sorted @ keys.transpose(-1, -2)) / math.sqrt(dim)
            same = ids[..., None] == neighbors(ids).unsqueeze(-2)
            # Fall back to self if a bucket contains just one query.
            pos = F.pad(order, (0, pad), value=-1).view_as(ids)
            self_pair = pos[..., None] == neighbors(pos).unsqueeze(-2)
            scores = scores.masked_fill(self_pair, -1e4).masked_fill(~same, -1e9)
            val = (scores.softmax(-1) @ neighbors(v_sorted)).reshape(b, h, -1, dim)[:, :, :t]
            outputs.append(val.gather(2, inverse[..., None].expand_as(val)))
            norm = scores.logsumexp(-1).reshape(b, h, -1)[:, :, :t]
            norms.append(norm.gather(2, inverse))
        weights = torch.stack(norms).softmax(0)
        y = (weights[..., None] * torch.stack(outputs)).sum(0)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Reversible(nn.Module):
    """Deterministic additive coupling. Autograd retains activations for backward."""
    def __init__(self, d, heads):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d), LSH(d, heads))
        self.g = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d*4), nn.GELU(), nn.Linear(d*4, d))

    def forward(self, a, b):
        y = a + self.f(b)
        return y, b + self.g(y)

    def inverse(self, y, z):
        b = z - self.g(y)
        return y - self.f(b), b


class Encoder(nn.Module):
    def __init__(self, name, d, heads, dropout):
        super().__init__()
        self.attn = (ProbSparse(d, heads) if name == "Informer"
                     else nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True))
        self.ln = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4*d), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(4*d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.ln(x)
        a = self.attn(z, z, z, need_weights=False)[0] if isinstance(
            self.attn, nn.MultiheadAttention) else self.attn(z)
        x = x + self.drop(a)
        return x + self.drop(self.ff(x))

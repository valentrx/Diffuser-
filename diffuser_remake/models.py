"""Networks: the temporal U-Net ε_θ (Figure A1) and the return model J_φ (Appendix C.3).

Both take a batch of trajectories x of shape (B, H, C) and the diffusion step k of shape (B,).
In the code k = i - 1 ∈ {0, ..., N-1}, where i ∈ {1, ..., N} is the step index of the paper.
The layout follows the official implementation (jannerm/diffuser, models/temporal.py).
"""

import math

import torch
from torch import nn


class SinusoidalEmbedding(nn.Module):
    """k (B,) -> (B, dim) vector [sin(k f_j), cos(k f_j)], like the positional encoding of Transformers."""

    def __init__(self, dim):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(-math.log(10000) / (half - 1) * torch.arange(half))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, k):
        angles = k.float()[:, None] * self.freqs[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


def conv_block(c_in, c_out, kernel_size):
    """Temporal convolution -> GroupNorm -> Mish. The length H is preserved."""
    return nn.Sequential(nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                         nn.GroupNorm(8, c_out), nn.Mish())


class ResidualBlock(nn.Module):
    """Two conv blocks with a residual connection; the step embedding is added in between.

    The paper adds the embedding right after the first convolution; like the official code,
    we add it after the whole first block (conv, norm, Mish).
    """

    def __init__(self, c_in, c_out, emb_dim, kernel_size):
        super().__init__()
        self.block1 = conv_block(c_in, c_out, kernel_size)
        self.block2 = conv_block(c_out, c_out, kernel_size)
        self.time = nn.Sequential(nn.Mish(), nn.Linear(emb_dim, c_out))
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.block1(x) + self.time(emb)[:, :, None]  # same shift at every time step
        return self.block2(h) + self.skip(x)


def time_mlp(dim):
    return nn.Sequential(SinusoidalEmbedding(dim), nn.Linear(dim, 4 * dim), nn.Mish(), nn.Linear(4 * dim, dim))


class TemporalUnet(nn.Module):
    """U-Net over the time axis. Fully convolutional: H only has to be divisible by 2^(levels - 1).

    Example (C = 14, dim = 32, dim_mults = (1, 2, 4), H = 32):
        down  14->32 (H 32) | 32->64 (H 16) | 64->128 (H 8)
        mid   128->128 (H 8)
        up    256->64 (H 16) | 128->32 (H 32)   then a 1x1 conv back to 14 channels
    """

    def __init__(self, transition_dim, dim=32, dim_mults=(1, 2, 4), kernel_size=5):
        super().__init__()
        channels = [transition_dim] + [dim * m for m in dim_mults]
        pairs = list(zip(channels[:-1], channels[1:]))
        self.horizon_multiple = 2 ** (len(dim_mults) - 1)
        self.time_mlp = time_mlp(dim)

        self.downs = nn.ModuleList()
        for level, (c_in, c_out) in enumerate(pairs):
            last = level == len(pairs) - 1
            self.downs.append(nn.ModuleList([
                ResidualBlock(c_in, c_out, dim, kernel_size),
                ResidualBlock(c_out, c_out, dim, kernel_size),
                nn.Identity() if last else nn.Conv1d(c_out, c_out, 3, stride=2, padding=1),  # H -> H/2
            ]))

        mid = channels[-1]
        self.mid = nn.ModuleList([ResidualBlock(mid, mid, dim, kernel_size),
                                  ResidualBlock(mid, mid, dim, kernel_size)])

        # As in the official code, the skip connection of the first (full resolution) level is unused.
        self.ups = nn.ModuleList()
        for c_in, c_out in reversed(pairs[1:]):
            self.ups.append(nn.ModuleList([
                ResidualBlock(2 * c_out, c_in, dim, kernel_size),
                ResidualBlock(c_in, c_in, dim, kernel_size),
                nn.ConvTranspose1d(c_in, c_in, 4, stride=2, padding=1),  # H -> 2H
            ]))

        self.final = nn.Sequential(conv_block(dim, dim, kernel_size), nn.Conv1d(dim, transition_dim, 1))

    def forward(self, x, k):
        if x.shape[1] % self.horizon_multiple:
            raise ValueError(f"horizon {x.shape[1]} must be divisible by {self.horizon_multiple}")
        x = x.transpose(1, 2)  # (B, H, C) -> (B, C, H) for Conv1d
        emb = self.time_mlp(k)
        skips = []
        for block1, block2, down in self.downs:
            x = block2(block1(x, emb), emb)
            skips.append(x)
            x = down(x)
        for block in self.mid:
            x = block(x, emb)
        for block1, block2, up in self.ups:
            x = torch.cat([x, skips.pop()], dim=1)
            x = up(block2(block1(x, emb), emb))
        return self.final(x).transpose(1, 2)


class ValueNet(nn.Module):
    """J_φ: the first half of the U-Net followed by a linear layer (Appendix C.3). Output (B,).

    The linear layer fixes the horizon at construction time.
    """

    def __init__(self, transition_dim, horizon, dim=32, dim_mults=(1, 2, 4), kernel_size=5):
        super().__init__()
        channels = [transition_dim] + [dim * m for m in dim_mults]
        pairs = list(zip(channels[:-1], channels[1:]))
        self.horizon = horizon
        self.time_mlp = time_mlp(dim)
        self.downs = nn.ModuleList()
        length = horizon
        for level, (c_in, c_out) in enumerate(pairs):
            last = level == len(pairs) - 1
            self.downs.append(nn.ModuleList([
                ResidualBlock(c_in, c_out, dim, kernel_size),
                ResidualBlock(c_out, c_out, dim, kernel_size),
                nn.Identity() if last else nn.Conv1d(c_out, c_out, 3, stride=2, padding=1),
            ]))
            if not last:
                length = (length + 1) // 2
        self.final = nn.Linear(channels[-1] * length, 1)

    def forward(self, x, k):
        x = x.transpose(1, 2)
        emb = self.time_mlp(k)
        for block1, block2, down in self.downs:
            x = down(block2(block1(x, emb), emb))
        return self.final(x.flatten(1)).squeeze(-1)

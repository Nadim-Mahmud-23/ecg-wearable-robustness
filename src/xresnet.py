"""xresnet1d50 (He et al. 2019 "bag of tricks" ResNet, 1-D), the strongest
supervised architecture in the PTB-XL benchmark (Strodthoff et al. 2021).
Plain-PyTorch re-implementation of the fastai-based reference model."""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv(ni, nf, ks=5, stride=1, act=True, zero_bn=False):
    bn = nn.BatchNorm1d(nf)
    nn.init.constant_(bn.weight, 0.0 if zero_bn else 1.0)
    layers = [nn.Conv1d(ni, nf, ks, stride=stride, padding=ks // 2, bias=False), bn]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    def __init__(self, expansion, ni, nh, stride=1, ks=5):
        super().__init__()
        nf, ni = nh * expansion, ni * expansion
        self.convs = nn.Sequential(_conv(ni, nh, 1), _conv(nh, nh, ks, stride),
                                   _conv(nh, nf, 1, act=False, zero_bn=True))
        self.idconv = nn.Identity() if ni == nf else _conv(ni, nf, 1, act=False)
        self.pool = nn.Identity() if stride == 1 else nn.AvgPool1d(2, ceil_mode=True)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.idconv(self.pool(x)))


class XResNet1d(nn.Module):
    def __init__(self, expansion, layers, c_in=12, n_out=5, ks=5):
        super().__init__()
        stem = [32, 32, 64]
        self.stem = nn.Sequential(_conv(c_in, stem[0], ks, stride=2), _conv(stem[0], stem[1], ks),
                                  _conv(stem[1], stem[2], ks), nn.MaxPool1d(3, 2, 1))
        block_szs = [64 // expansion, 64, 128, 256, 512]
        blocks = []
        for i, n in enumerate(layers):
            for j in range(n):
                ni = block_szs[i] if j == 0 else block_szs[i + 1]
                blocks.append(ResBlock(expansion, ni, block_szs[i + 1],
                                       stride=1 if (j > 0 or i == 0) else 2, ks=ks))
        self.blocks = nn.Sequential(*blocks)
        self.out_dim = block_szs[-1] * expansion
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(2 * self.out_dim, n_out))

    def pooled(self, x):
        h = self.blocks(self.stem(x))
        return torch.cat([h.mean(-1), h.amax(-1)], -1)

    def features(self, x):
        """Frozen embedding: concat average+max pooled final-stage features."""
        return self.pooled(x)

    def forward(self, x):
        return self.head(self.pooled(x))


def xresnet1d50(c_in=12, n_out=5):
    return XResNet1d(4, [3, 4, 6, 3], c_in=c_in, n_out=n_out)

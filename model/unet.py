"""JEDNA klasa U-Net (M1) dla obu torów — detektora (S) i dyfuzora (D).

Szkielet: 3 piętra (32/64/128 kanałów), skip connections, GroupNorm(8)+SiLU,
bez self-attention (przy 1×32×W to same parametry bez zysku). ~1.0M
parametrów (~4 MB fp32) — celowo mały model. Jeśli po pełnym treningu
próbki pozostaną rozmyte, podnieś base do 48, nie od razu do 128.

Warunkowanie czasem (tylko dyfuzor): emb z model/time_embed.py — t jest
globalne per obrazek (jeden wektor 128 na linię, „ta linia jest zaszumiona
do stadium t"), pozycję w siatce kodują konwolucje. Wstrzyknięcie w bloku:
modulacja x·(1+scale)+shift po GN, przed SiLU — kolejność obowiązkowa, GN
po modulacji zjadłby ustawienia t z powrotem. Detektor woła bez emb
(emb_dim=0) — projekcje wtedy w ogóle nie powstają.

Przelotowość: W zmienna per linia — wnętrze paddinguje do wielokrotności
2^levels = 8, wyjście jest docinane z powrotem (kontrakt sekcji 1: ta sama
W na wyjściu). Zakres: wnętrze dyfuzyjne [-1,1], ale konwersje [0,1]↔[-1,1]
siedzą w pętli treningowej (train_unet.py), nie w sieci; wyjście bez
aktywacji — ε-prediction potrzebuje surowych wartości (sigmoid dołoży
sobie detektor w S1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class Block(nn.Module):
    """Conv→GN→[t: scale/shift]→SiLU→Conv→GN→SiLU + per-blokowa projekcja emb.

    Projekcja Linear(emb_dim -> 2·ch_out): emb 128 liczb jest jeden dla całej
    sieci, ale każdy poziom piramidy ma inną liczbę kanałów — mapowanie idzie
    z embeddingu do przestrzeni cech obrazka, nigdy odwrotnie.
    """

    def __init__(self, ch_in: int, ch_out: int, emb_dim: int = 128,
                 num_groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(ch_in, ch_out, 3, padding=1)
        self.gn1 = nn.GroupNorm(num_groups, ch_out)
        self.conv2 = nn.Conv2d(ch_out, ch_out, 3, padding=1)
        self.gn2 = nn.GroupNorm(num_groups, ch_out)
        self.emb_proj = (nn.Linear(emb_dim, 2 * ch_out)
                         if emb_dim > 0 else nn.Identity())

    def forward(self, x: Tensor, emb: Tensor | None = None) -> Tensor:
        h = self.gn1(self.conv1(x))
        if emb is not None:      # jedyne miejsce kontaktu t z pikselami:
            scale, shift = self.emb_proj(emb)[:, :, None, None].chunk(2, dim=1)
            h = h * (1 + scale) + shift   # modulacja po GN, przed SiLU
        h = F.silu(h)
        return F.silu(self.gn2(self.conv2(h)))


class UNet(nn.Module):
    """M1: 3 piętra (32/64/128), skip connections, GN(8)+SiLU.

    forward(x: (B,1,H,W), emb: (B,128)|None) -> (B,out_ch,H,W) — ta sama
    geometria (H, W), dowolne W. emb=None = tor detektora (S1).
    """

    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 32,
                 levels: int = 3, emb_dim: int = 128, num_groups: int = 8):
        super().__init__()
        chs = [base * 2 ** i for i in range(levels)]        # 32, 64, 128
        self.levels = levels
        self.pool = nn.MaxPool2d(2)
        self.enc = nn.ModuleList([
            Block(in_ch, chs[0], emb_dim, num_groups),
            *[Block(chs[i], chs[i + 1], emb_dim, num_groups)
              for i in range(levels - 1)],
        ])
        self.mid = Block(chs[-1], chs[-1], emb_dim, num_groups)
        self.dec = nn.ModuleList([                       # skip concat: 2x kanałów
            Block(2 * chs[j], chs[j - 1] if j > 0 else base, emb_dim, num_groups)
            for j in range(levels - 1, -1, -1)
        ])
        self.head = nn.Conv2d(base, out_ch, 3, padding=1)

    def forward(self, x: Tensor, emb: Tensor | None = None) -> Tensor:
        h_in, w_in = x.shape[-2:]
        div = 2 ** self.levels                 # padding do wielokrotności 8
        pad_h = (-h_in) % div
        pad_w = (-w_in) % div
        h = F.pad(x, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x

        skips = []
        for blk in self.enc:                   # piramida w dół
            h = blk(h, emb)
            skips.append(h)
            h = self.pool(h)
        h = self.mid(h, emb)                   # bottleneck, bez attention
        for blk, skip in zip(self.dec, reversed(skips), strict=True):
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = blk(torch.cat([h, skip], dim=1), emb)
        return self.head(h)[..., :h_in, :w_in]  # crop z powrotem: W przelotowa

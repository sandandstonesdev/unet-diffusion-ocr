"""JEDNA klasa U-Net (M1) dla obu torów — detektora (S) i dyfuzora (D).

Szkielet 3 piętra, base 32, skip connections, GroupNorm(8)+SiLU — wg kontraktu
(docs/contracts.md, sekcja 5a) i notatki wzorcowej D1. Bez self-attention:
przy 1×32×W to same parametry bez zysku (bottleneck 128 kanałów wystarcza).

Rozmiar: ~1.0M parametrów (sam UNet 0.97M + SinEmb 0.03M, checkpoint
~4 MB fp32) — celowo mały; obrazy są
trywialne jak na dyfuzję (1 kanał, H=32, linia tekstu). Jeśli po pełnym
treningu próbki pozostają rozmyte, podnieś base do 48 — nie skacz do 128
(koszt rośnie kwadratowo).

Warunkowanie czasem: embedding t NIE jest częścią backbone'a — dostarcza go
model/time_embed.py i używa tylko dyfuzor. t jest GLOBALNE per obrazek:
jeden wektor 128 na linię („ta linia jest zaszumiona do stadium t"), nie
pozycja w siatce (y,x) — piksel o swojej pozycji dowiaduje się z konwolucji.
Bloki przyjmują emb opcjonalnie: dyfuzor (D1) podaje SinEmb(t_frac), detektor
(S1) woła forward bez emb i projekcje w ogóle nie powstają (emb_dim=0).

Wstrzyknięcie t do cech — modulacja, po GN, przed SiLU:
    x = x * (1 + scale) + shift
Konkretnie na piętrze 1: Linear(128→64) wyciąga z t_emb 64 liczby —
32 mnożniki (scale) i 32 przesunięcia (shift), po jednej NA KANAŁ.
Kanał to detektor jednego wzorca (pionowa kreska, łuk litery, tło);
cała mapa 32×W tego kanału dostaje JEDNĄ liczbę — bo t jest globalne
dla linii: mówi „jak mocno zaszumiona", nie „gdzie". Przy małym t
wyuczone mnożniki podkręcają kanały detali (w obrazku siedzą litery —
ufaj kreskom i łukom); przy dużym t te same kanały idą w dół, a w górę
kanały zgrubnych plam (z liter zostały kontury, detale to już głównie
artefakty szumu). Kolejność jest obowiązkowa: gdyby modulacja stała
przed GN, normalizacja ustawiłaby średnią i wariancję z powrotem i
zjadła ustawienia t.

Przelotowość: W zmienna per linia. Sieć paddinguje wnętrze do wielokrotności
2^levels = 8 (downsampling nie gubi pikseli), a wyjście jest docinane z
powrotem — kontrakt sekcji 1: (1, 1, 32, W) na wejściu = ta sama W na wyjściu.

Zakres: wnętrze dyfuzora pracuje w [-1,1]; konwersje [0,1]↔[-1,1] na brzegach
pętli treningowej (train_unet.py), nie w sieci. Wyjście bez aktywacji —
ε-prediction potrzebuje surowych wartości (sigmoid dołoży detektor w S1).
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

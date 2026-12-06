"""Sinusoidalny embedding czasu t — warunkowanie tylko dyfuzora (D-tor).

Idea: embedding to zegar z 64 wskazówkami — paramom sin/cos rośnie prędkość,
więc każde t ma unikalny „odcisk palca", ale BLISKIE t dają podobne wektory.
Dzięki temu jeden model obsługuje wszystkie kroki harmonogramu zamiast
uczyć się każdego z osobna.

Właściwości (sprawdzone w tests/test_model.py):
- wektor ma STAŁĄ normę √64 = 8 dla każdego t (każda para sin²+cos² = 1) —
  MLP dostaje sygnał o stałej skali; same sinusy miałyby normę fluktuującą,
- para (sin, cos) = PEŁNA faza wskazówki (punkt na okręgu) — sąsiednie
  kroki są od siebie RÓWNO odległe, odległe są daleko: jednolicie
  rozstawione etykiety „stadium szumu"; same cos przy t=0 jest ślepe
  (czułość dopiero kwadratowa), sin niesie część liniową,
- czysta funkcja, zero parametrów — policzy się dla dowolnego t (siatka
  300 to konwencja, nie limit; DDIM w D2 chodzi po podzbiorze kroków).

Kontrakty (docs/contracts.md, sekcje 2 i 5a):
- t do embeddingu idzie WYŁĄCZNIE jako ułamek [0,1] — nigdy indeks,
- t jest globalne per obrazek: jeden wektor na linię („ta linia jest
  zaszumiona do stadium t"), nie per piksel — pozycję w siatce kodują
  konwolucje U-Netu (to odwrotność PE z Transformerów, który koduje
  pozycję per token; my tylko stadium szumu),
- rdzeń: dim=128 = 4·base 32; layout to sklejane połówki [sin×64 | cos×64].

Drabina częstotliwości: geometryczna od π do π·T. Wersja notebookowa 2^k·π
przy half=64 wychodziła poza dokładność float32 (najwyższa ~2^63·π) i
łamała własność „bliskie t → podobne wektory".
"""

import math

import torch
import torch.nn as nn
from torch import Tensor


def sinusoidal_embedding(t: Tensor, dim: int = 128, T: int = 300) -> Tensor:
    """t: (B,) float [0,1] -> (B, dim); rdzeń sinusoidalny bez MLP.

    Czysta funkcja: ten sam t -> ten sam wektor, bajtowo (kontrakt sekcji 2:
    do embeddingu idzie ułamek, nie indeks).
    """
    if t.dim() != 1:
        raise ValueError(f"t musi być (B,), dostałem {tuple(t.shape)}")
    half = dim // 2
    if half < 1:
        raise ValueError(f"dim musi być >= 2, dostałem {dim}")
    k = torch.arange(half, dtype=t.dtype, device=t.device)
    freq = math.pi * float(T) ** (k / max(half - 1, 1))   # drabina π..π·T
    ang = t[:, None] * freq[None, :]                       # (B, half) fazy
    return torch.cat([ang.sin(), ang.cos()], dim=1)        # (B, 2*half) = (B, dim)


class SinEmb(nn.Module):
    """Embedding t z MLP: rdzeń sinusoidalny 128 -> Linear/SiLU/Linear -> 128.

    Rdzeń 128 liczb jest JEDEN dla całej sieci — projekcje na liczbę kanałów
    każdego poziomu piramidy (Linear(128 -> 2·ch)) siedzą w blokach U-Net
    (model/unet.py), nie tutaj: mapowanie idzie z embeddingu do przestrzeni
    cech obrazka, nigdy odwrotnie.
    """

    def __init__(self, dim: int = 128, hidden: int = 128, T: int = 300):
        super().__init__()
        self.dim, self.T = dim, T
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, dim),
        )

    def forward(self, t: Tensor) -> Tensor:      # t: (B,) float [0,1] — UŁAMEK
        return self.mlp(sinusoidal_embedding(t, dim=self.dim, T=self.T))

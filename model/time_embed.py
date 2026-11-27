"""Sinusoidalny embedding czasu t — warunkowanie używane tylko przez dyfuzora
(D-tor). Detektor (S-tor) działa bez niego.

Intuicja (notatka wzorcowa D1): embedding to zegar z 64 wskazówkami — każda
para (sin, cos) kręci się z inną prędkością, więc każde t ma unikalny
„odcisk palca", ale BLISKIE t dają podobne wektory — dzięki temu jeden model
generalizuje między wszystkimi T=300 krokami zamiast uczyć się każdego z osobna.

Drabina częstotliwości: geometryczna od π do π·T. Notebook D1 miał `2^k·π`
(k do half−1), ale przy half=64 najwyższe częstotliwości (~2^63·π) tracą
sens w float32 i łamią własność „bliskie t → podobne wektory" (sąsiednie
poziomy szumu dostałyby ortogonalne wektory). Zakres π·T dobrany tak, by
sąsiednie kroki harmonogramu (Δt = 1/(T−1) ≈ 0.0033) różniły się fazą
najwyższej wskazówki o ~π — rozróżnialne, bez aliasingu.

Kontrakty (docs/contracts.md, sekcja 5a; testy: tests/test_model.py):
- t do embeddingu idzie jako UŁAMEK [0,1] — nigdy indeks (sekcja 2),
- rdzeń: dim=128 = 4·base 32 (margines zgodny z base 32),
- determinizm: czysta funkcja, brak stanu losowego.

Uwaga: raise w stubie siedział W FUNKCJI, nie na poziomie modułu — moduł
importuje się gładko; po implementacji podnoszenie niepotrzebne.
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
        raise ValueError(f"t musi być (B,), dostalem {tuple(t.shape)}")
    half = dim // 2
    if half < 1:
        raise ValueError(f"dim musi być >= 2, dostalem {dim}")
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

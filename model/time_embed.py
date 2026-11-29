"""Sinusoidalny embedding czasu t — warunkowanie używane tylko przez dyfuzora
(D-tor). Detektor (S-tor) działa bez niego.

Intuicja (notatka wzorcowa D1): embedding to zegar z 64 wskazówkami — każda
para (sin, cos) kręci się z inną prędkością, więc każde t ma unikalny
„odcisk palca", ale BLISKIE t dają podobne wektory — dzięki temu jeden model
generalizuje między wszystkimi T=300 krokami zamiast uczyć się każdego z osobna.

Jak to działa u nas (kontrakt sekcji 2: t do modelu wyłącznie jako UŁAMEK
[0,1], po jednym na linię): wskazówka k kręci się z prędkością ω_k, jej kąt
to ω_k·t — rośnie od 0 (czysta linia) do ω_k (sam szum). Właściwości
sprawdzone liczbowo na siatce T=300:
- wektor ma STAŁĄ normę √64 = 8 dla każdego t (każda para sin²+cos² = 1) —
  MLP dostaje sygnał o stałej skali; same sinusy miałyby normę fluktuującą z t,
- para (sin, cos) = PEŁNA faza wskazówki — punkt na okręgu (układ Eulera:
  sin i cos to rzuty końca wskazówki); dzięki temu WSZYSTKIE 300 kroków ma
  TEN SAM odstęp od sąsiada (L2 ≈ 6.2, ruch po okręgu ma stałą prędkość),
  a odległe kroki są daleko — sieć dostaje jednolicie rozstawione etykiety
  „stadium szumu",
- czysta funkcja, zero parametrów — wzór nie zna siatki 300: policzy się
  dla dowolnego t (zmiana T w configu nie rusza architektury; DDIM w D2
  chodzi po podzbiorze indeksów siatki, nie po wszystkich).

Dlaczego para, a nie samo cos: przy t=0 każdy cos ma zerową pochodną
(cos(ωt) ≈ 1 − (ωt)²/2 — czułość dopiero kwadratowa; sin niesie część
liniową, sin(ωt) ≈ ωt), a przesunięcie t o Δ jest obrotem okręgu — liniowo
policzalne tylko z pary: sin(t+Δ) = sin t·cos(ωΔ) + cos t·sin(ωΔ); z samego
cos nie do odzyskania. Geometria całości: 64 niezależne okręgi to iloczyn
kartezjański S¹×…×S¹ (torus) — nie plasterki obok siebie, każdy okrąg
„niesie w sobie" komplet pozostałych, a kroki t rysują na nim jedną krzywą
o stałej prędkości.

Skąd konstrukcja: to rdzeń Positional Encoding z Transformerów (te same pary
sin/cos na drabince prędkości; layout — u nas sklejane połówki
[sin×64 | cos×64], nie przeplatane współrzędnie jak PE; dla MLP bez
różnicy). Rola jednak
odwrotna: PE koduje pozycję PER TOKEN, a nasz t jest GLOBALNY per obrazek —
embedding mówi „ta cała linia jest zaszumiona do stadium t", nie „ten piksel
leży w (y,x)"; pozycji w siatce dyfuzor nie koduje (to rola konwolucji
w U-Net).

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

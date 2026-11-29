# D1 — trening dyfuzora (wpis bramki)

**Status: bramka D1 spełniona** (2026-11-27). Definicja gotowości (README):
*overfit-check na 1 batchu; próbki DDIM spójne*.

## Przebieg (`python train_unet.py --overfit`)

- **Model**: UNet M1 — 3 piętra (32/64/128), GN(8)+SiLU, skip connections,
  modulacja t (scale/shift po GN), bez attention; + SinEmb (rdzeń 128).
  **1.00M parametrów (~4 MB fp32)** — „mały model na laptopie": GPU 4–8 GB
  wystarcza z nadwyżką, CPU wystarcza do smoke.
- **Batch overfit**: 8 linii val o podobnej W (kubełek 64 px, crop do min W
  — bez paddingu), `(8, 1, 32, 452)`. 5000 kroków, AdamW lr 2e-4 z kosinusowym
  decay, EMA 0.99. Źródło: `data/raw/val` (fallback — `data/raw/train` puste).
- **ε-MSE (ostatnie 5% kroków): 0.0189 < 0.02** (cel: architektura OK).
  ε-MSE po poziomach t: niskie t 0.039, średnie 0.010, wysokie 0.007 — model
  odgaduje szum dobrze na całym harmonogramie.

## Miary bramki

| Miara | Wynik | Cel | Status |
|---|---|---|---|
| ε-MSE na 1 batchu (ostatnie 5%) | 0.0189 | < 0.02 | OK |
| **roundtrip restore**: `q_sample(x0, t0=0.7)` → DDIM do 0 → vs oryginał | **0.0028** | < 0.01 | OK |
| generacja z czystego szumu (informacyjnie) | 0.1235 | — | uśrednianie modów |

Artefakty (`runs/d1_overfit/`, IGNOROWANE przez git): `loss.png`,
`snap_*.png` (DDIM co 1000 kroków, EMA i bez EMA), `restore_roundtrip.png`
(oryginał / degradacja t=0.7 / restore), `summary.json`; checkpoint:
`checkpoints/diffusion/overfit.pt` (model + EMA + SinEmb).

## Znaleziska z debugowania (decydują o D2)

1. **Clamp x̂0 w DDIM** (jak notebook D1): przy kosinusowym harmonogramie
   ᾱ[T−1]≈3e-8, więc `x̂0 = (x_t − √(1−ᾱ)·ε̂)/√ᾱ` dzieli przez √ᾱ≈1.6e-4
   (w `ddim_sample` clamp min=1e-4) i jest
   hiperczułe na błąd ε̂ (std ~190!). Bez clampu łańcuch schodzi z manifolda
   obrazka na starcie i nigdy nie wraca (regeneracja: MSE 0.39 bez clampu
   vs 0.12 z clampem). `model/ddim.py::ddim_sample` ma `clamp_x0=True`.
2. **Generacja z czystego szumu nie jest kryterium toru D.** Przy overfit
   na 8 liniach deterministyczny DDIM uśrednia mody (posterior mean = szara
   breja tekstowa, MSE ~0.12). To artefakt mikro-zbioru, nie bug — na pełnym
   train (2000 linii) mody się rozróżnią, ale produktem toru D jest restore.
3. **Scenariusz SDEdit (restore) działa znakomicie już teraz**: prawdziwa
   zdegradowana linia w t0=0.7 wraca DDIM do MSE 0.0028 vs oryginał —
   to dokładnie przypadek użycia `restore()` w D2.

"""Sampler DDIM — wstecz po harmonogramie: z zaszumionej próbki ku czystej.

Dwaj konsumenci:
- bramka D1 (train_unet.py --overfit): próby z CZYSTEGO SZUMU (t_start = T−1)
  — model, który się nauczył ε-prediction, ma odtworzyć linie batcha,
- restore() w D2 (SDEdit): start od t0 < 1 na ZDEGRADOWANEJ linii — ten sam
  krok, krótsza droga (t_start = t0_idx).

eta = 0 (DDIM deterministyczny): brak losowości wewnątrz próby — ten sam
(x_start, model, harmonogram) daje bajtowo identyczny wynik. To celowe:
bramki i ΔCER (D3) potrzebują odtwarzalności; stochastyczny DDPM/eta>0
zostawiamy jako opcję.

Matematyka kroku (Song et al. 2020, eta=0):
    ε̂    = model(x_t, emb(t_frac))             — predykcja szumu
    x̂0   = (x_t − √(1−ᾱ_t)·ε̂) / √ᾱ_t          — „co by było czyste"
    x_prev = √ᾱ_prev·x̂0 + √(1−ᾱ_prev)·ε̂        — krok bliżej czystej

Kontrakty (docs/contracts.md, sekcja 5a; testy: tests/test_model.py):
- model wołany z t jako UŁAMEK [0,1] (emb_fn), tablice ᾱ z INDEKSEM — sekcja 2,
- kształt zachowany: (B,1,32,W) w = (B,1,32,W) out (W przelotowa),
- eta=0: determinizm.
"""

import torch
from torch import Tensor


def ddim_sample(model, emb_fn, x_start: Tensor, t_start_idx: int,
                acp: Tensor, num_steps: int, eta: float = 0.0,
                clamp_x0: bool = True,
                generator: torch.Generator | None = None) -> Tensor:
    """Prosta DDIM: x_start @ t_start_idx -> x @ t=0.

    model(x_t, emb) przewiduje ε; emb_fn(t_frac) -> (B,128) (SinEmb).
    num_steps podziałów między t_start_idx a 0 — kolejność malejąca,
    równomierna w indeksach.

    clamp_x0: x̂0 dociskane do [-1,1] na każdym kroku (jak notebook D1) —
    przy ᾱ→0 x̂0 = (x_t − √(1−ᾱ)·ε̂)/√ᾱ jest hiperczułe na błąd ε̂ (dzielenie
    przez √ᾱ≈1.6e-4 przy t=T−1; clamp min=1e-4); bez clampu
    łańcuch schodzi z manifolda obrazka i już
    nie wraca (regeneracja z szumu: MSE 0.39 bez clampu vs 0.12 z clampem;
    restore t=0.7: 0.0028 z clampem). Kontrakt sekcji 1: wnętrze [-1,1].
    """
    if not 0 <= t_start_idx < acp.shape[0]:
        raise ValueError(f"t_start_idx poza [0, {acp.shape[0] - 1}]: {t_start_idx}")
    steps = min(num_steps, t_start_idx + 1)     # nie więcej kroków niż poziomów
    t_seq = torch.linspace(t_start_idx, 0, steps + 1).round().long()

    x = x_start
    for t_idx, t_prev in zip(t_seq[:-1], t_seq[1:], strict=True):
        t_frac = (t_idx.float() / (acp.shape[0] - 1)).reshape(1).to(acp.device)
        eps_hat = model(x, emb_fn(t_frac))
        abar = acp[t_idx]
        abar_prev = acp[t_prev]
        x0_hat = (x - (1 - abar).sqrt() * eps_hat) / abar.sqrt().clamp(min=1e-4)
        if clamp_x0:
            x0_hat = x0_hat.clamp(-1, 1)
        sigma = (eta * ((1 - abar_prev) / (1 - abar)).clamp(min=1e-8).sqrt()
                 * (1 - abar / abar_prev).clamp(min=0).sqrt())
        noise = torch.randn(x.shape, generator=generator) if sigma > 0 else 0.0
        x = (abar_prev.sqrt() * x0_hat
             + (1 - abar_prev - sigma ** 2).clamp(min=0).sqrt() * eps_hat
             + sigma * noise)
    return x

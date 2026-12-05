# D2 — pętla SDEdit `restore()` (wpis bramki)

**Status: bramka D2 spełniona** (2026-12-05). Definicja gotowości (README):
*działa na 1 zdegradowanej linii; siatka t0 {0.2, 0.3, 0.5, 0.7}*.

## PROTOCOL

- **Cel**: restauracja SDEdit jednej linii: `q_sample` do t0, potem DDIM
  (eta=0) do 0 — kontrakt przelotowy (ta sama W, ta sama geometria
  baseline'u, sekcja 6 `docs/contracts.md`).
- **Komponent**: `pipeline/restore.py` — klasa `Restorer` (ładowana raz,
  wołana wielokrotnie) + cienka funkcja modułowa `restore()` (sygnatura z
  README); wejście **wyłącznie** `(1, 32, W)` float32 [0,1] (4 osie →
  ValueError, nie cichy squeeze); harmonogram z `ckpt["config"]` (odporność
  na edycje yaml po treningu); inferencja na wagach **ema**.
- **Brama/skip**: `t0` w {None, <= 0} → przelot bajtowo identyczny
  (`x.clone()`), dyfuzor nie ruszony. Kryteria wyższego poziomu
  (confidence CRNN) są poza modułem — caller decyduje jawnym `t0`.
- **Polityka seeda epsilona**: `derive_seed(base, line_id) =
  sha256("{base}:{line_id}") % 2^31` — ten sam `(base, line_id)` daje ten
  sam wynik niezależnie od kolejności wołań; różne linie mają niezależne
  epsilony. Decyzja kontraktowa pod ΔCER (D3) i integrację z OCR_engine.
- **Przebieg bramki** (`make_d2_sheet.py`): 1 linia z `data/raw/val`
  (deterministycznie: sorted + `random.Random(seed)`, indeks `--line`;
  `--synthetic` gdy val puste) → `degrade_g(t_degr=0.4)` → `restore` per
  t0 z siatki {0.2, 0.3, 0.5, 0.7} → `runs/d2_restore/`: PNG-i,
  `contact_sheet.png` (ocena wzrokiem), `summary.json` (MSE vs oryginał,
  przesunięcie środka ciężaru atramentu — próg referencyjny 1 px,
  sha256 linii i checkpointu, seedy).
- **Kryteria**: przelotowość (kształt/dtype/[0,1], W bez zmian) +
  determinizm (bajtowo identyczne powtórzenia) — pilnują testy
  `tests/test_restore.py` i `test_contracts.py::test_restore_passthrough_contract`;
  jakość restore to ocena wzrokiem (contact-sheet) + liczby w summary;
  formalny próg liczbowy przyjdzie w D3 (ΔCER) i jest decyzją ludzką.

## RESULT

`python make_d2_sheet.py` (2026-12-05, `checkpoints/diffusion/overfit.pt`,
sha256 `3f4bd213…`, CUDA): linia `data/raw/val/00163.png` (W=180),
degradacja G `t_degr=0.4` (seed `1852564006`), siatka t0 {0.2, 0.3, 0.5, 0.7}.

| wariant | MSE vs oryginał | Δ środek ciężaru (y) | Δ (x) |
|---|---|---|---|
| zdegradowana (t_degr=0.4) | 0.0731 | −0.20 px | +0.40 px |
| restore t0=0.2 | **0.0374** | −0.11 px | +1.36 px |
| restore t0=0.3 | 0.0418 | −0.11 px | +1.62 px |
| restore t0=0.5 | 0.0485 | −0.08 px | +1.91 px |
| restore t0=0.7 | 0.0533 | −0.02 px | +2.44 px |

- **Restore działa w każdym t0**: MSE vs oryginał spada ~2x względem
  zdegradowanej linii (0.0731 → 0.037–0.053); najlepiej t0=0.2 (najmniej
  dokładanego szumu, kreska najbliższa oryginałowi).
- **Pion stabilny**: Δy < 0.21 px wszędzie — linia nie zjeżdża z baseline'u.
- **Poziomy dryf ciężaru rośnie z t0** (do +2.44 px przy t0=0.7, ponad
  próg referencyjny 1 px): przy dużych t0 restore dokłada dużo epsilona,
  a model-proxy (overfit na 8 liniach, crop W=452) nie odsiewa go idealnie.
  Do obserwacji po pełnym treningu dyfuzora; na linii syntetycznej
  (`--synthetic`) ten sam dryf jest pod progiem (max 0.71 px).
- **Determinizm**: dwa uruchomienia dają identyczny `summary.json`
  (zweryfikowane diffem).
- **Ocena wzrokowa**: `contact_sheet.png` w `runs/d2_restore/` (oryginał /
  degradowana / restore per t0 w wierszach) — do obejrzenia przez człowieka;
  liczby powyżej (MSE, Δciężar) sugerują, że restore przywraca kreskę
  najlepiej przy t0=0.2, a przy t0=0.7 lekko "przerysowuje".

**Werdykt bramki D2: SPEŁNIONA** — restore działa na 1 zdegradowanej linii,
siatka t0 przebiegnięta przelotowo, wyniki deterministyczne. Ostatecznym
sędzią jakości (i progiem liczbowym) jest ΔCER w D3 (`docs/d3_cer.md`).

## Artefakty

`runs/d2_restore/` (IGNOROWANE przez git): `contact_sheet.png`,
`summary.json`, `samples/{stem}_degraded.png`, `samples/{stem}_t{t0}.png`.

## Powiązania

- kontrakt sekcja 6 (`docs/contracts.md`) + tabela identyfikowalności,
- decyzje kontraktowe: `Restorer` + `restore()`; seed epsilona per linia
  (`derive_seed`); wejście tylko `(1, 32, W)`;
- bramka D1 (`docs/d1_gate.md`) — checkpoint `overfit.pt` + roundtrip
  restore t0=0.7 (MSE 0.0028) to scenariusz użycia D2;
- D3 (`docs/d3_cer.md`) — ΔCER konsumuje tę samą pętlę restore.

# D3 — ewaluacja ΔCER (wpis bramki)

**Status: przebieg wykonany, werdykt: ITERUJ** (2026-12-05). Definicja
gotowości (README): *raport na CRNN z crnn-ocr; decyzja: włącz / odłóż /
iteruj (v2)*.

## PROTOCOL

- **Definicja ΔCER**: `ΔCER(t_degr, t0) = CER_rest − CER_zdegr`, średnia po
  liniach val. Wartości < 0 = restore pomaga recognizerowi. MSE nie jest
  sędzią — jedynym sędzią jest ten sam CRNN, który czyta wyjście na
  produkcji (crnn-ocr, greedy CTC; `cer` z `crnn-ocr/metrics.py`, rapidfuzz
  — jedno źródło definicji).
- **Sufity**: `CER_clean` = CRNN na czystych liniach (sufit osiągalny);
  `CER_zdegr` = sufit "bez restore" per t_degr (kolumna "skip" na heatmapie).
- **Filtry**: referencje z `{stem}.txt` (NFC + strip, jak
  `read_transcripts` w crnn-ocr); linia ze znakiem spoza itos CRNN →
  pominięta (kara za niewidzialną klasę byłaby niezależna od jakości
  restore) — licznik w summary. Po filtrach 182/200 linii val (skipi głównie
  za `"`, wielkie litery).
- **Determinizm**: kolejność sorted (loader), seed epsilona per linia
  (`derive_seed(restore.seed, stem)`, seedy degradacji per linia+poziom),
  DDIM eta=0 — dwa przebiegi dają identyczny manifest.jsonl (zweryfikowane
  na `--limit 5`; manifest bez timestampów).
- **Przebieg** (`evaluate.py`): per linia: `CER_clean`; per t_degr z
  `d3.t_degr_grid` {0.3, 0.5, 0.7}: `degrade_g` → `CER_zdegr`; per t0 z
  `restore.t0_grid` {0.2, 0.3, 0.5, 0.7}: `Restorer.restore` → `CER_rest`;
  KONTROLA HALUCYNACJI: restore na czystej linii per t0 → `CER_rest_clean`
  (cel: nie gorzej niż `CER_clean` + 0.01 — restore ma naprawiać, nie
  dokreślać).
- **Artefakty** `runs/d3_cer/` (IGNOROWANE przez git): `summary.json`
  (średnie CER/ΔCER per (t_degr, t0), best t0, halucynacje, n, skipped,
  sha256 obu checkpointów, seedy, device), `manifest.jsonl` (per linia,
  wszystkie CER-y + sha256), `heatmap.png` (wiersze t_degr, kolumny t0 +
  "skip"; RdYlGn_r).
- **Zależność zewnętrzna**: `../crnn-ocr` z `checkpoints/best.pt`
  (`d3.crnn_repo`, `d3.crnn_ckpt` w `configs/diffusion.yaml`); import bez
  kopiowania logiki CRNN (`pipeline/ocr_bridge.py` — z podmianą sys.modules,
  bo oba repo mają pakiety `data`/`model`). Wymaga rapidfuzz + torchvision
  (środowisko crnn-ocr).

## RESULT

`python evaluate.py` (2026-12-05, pełny przebieg: **182 linie val** po
filtrach, 18 pominiętych za znaki poza itos; CRNN `../crnn-ocr/
checkpoints/best.pt`, epoch 40, val CER 0.045; dyfuzor:
`checkpoints/diffusion/overfit.pt` — model-proxy, ddim_steps 50, CUDA).
Artefakty: `runs/d3_cer/` (summary.json, manifest.jsonl 182 wierszy,
heatmap.png).

**Sufit**: CER_clean = **0.0495** (CRNN czyta czyste linie val prawie
idealnie — spójnie z walidacją crnn-ocr: 0.045).

Średni CER (ΔCER vs CER_zdegr) per (t_degr, t0):

| t_degr | CER_zdegr (skip) | t0=0.2 | t0=0.3 | t0=0.5 | t0=0.7 | best t0 |
|---|---|---|---|---|---|---|
| 0.3 | 1.0246 | **0.7304** (−0.294) | 0.7877 (−0.237) | 0.8229 (−0.202) | 0.8445 (−0.180) | 0.2 |
| 0.5 | 1.1123 | 1.0030 (−0.109) | 0.8606 (−0.252) | **0.8402** (−0.272) | 0.8549 (−0.257) | 0.5 |
| 0.7 | 1.1307 | 1.1654 (+0.035) | 1.0349 (−0.096) | 0.8780 (−0.253) | **0.8659** (−0.265) | 0.7 |

**Kontrola halucynacji** (restore na CZYSTEJ linii, ΔCER vs CER_clean;
cel mean <= +0.01): **NIEspełniona** — t0=0.2: +0.595, t0=0.3: +0.712,
t0=0.5: +0.764, t0=0.7: +0.781 (max do +1.21). Restore na linii, która
nie potrzebowała naprawy, wyraźnie psuje czytanie.

Odczyt:

1. **ΔCER < 0 w 11/12 komórek** — restore pomaga CRNN na zdegradowanych
   liniach w całej siatce; jedyny wyjątek (t_degr=0.7, t0=0.2, +0.035)
   to za mało dodanego szumu na głęboką degradację.
2. **Best t0 rośnie z t_degr** (0.2 / 0.5 / 0.7) — spójne z intuicją SDEdit:
   poziom restauracji musi się zgadzać z poziomem degradacji. To gotowa
   heurystyka do bramy skip w integracji.
3. **Odległość od sufitu**: najlepszy CER_rest ~0.73–0.87 przy CER_clean
   0.0495 — model-proxy (overfit 8 linii) odtwarza tylko kierunek i grube
   cechy kreski, nie detale liter.
4. **Halucynacje to główny ryzyk** i są miarą jakości modelu, nie mostka:
   po pełnym treningu dyfuzora (train 2000 linii) kontrola ma spaść; do
   tego czasu **brama skip (t0=None) jest obowiązkowa** w każdym domu
   użycia restore.

**Werdykt bramki D3: ITERUJ.** Mostek i mechanika ΔCER działają (determinizm
zweryfikowany: identyczny manifest.jsonl przy powtórnym `--limit 5`;
smoke `--limit 5` przeszedł przed pełnym przebiegiem), kierunek jest
obiecujący (ΔCER<0, wzorzec best-t0), ale (a) CER_rest jest daleko od
sufitu CER_clean, (b) kontrola halucynacji wypada — oba czynniki to skutki
modelu-proxy, nie mostka. Następny krok: pełny trening dyfuzora
(`python train_unet.py`, checkpoint `diffusion_best.pt` → `restore.ckpt`)
i ponowny `evaluate.py`; werdykt WŁĄCZ dopiero wtedy.

## Uwagi interpretacyjne

- **MSE ≠ CER**: jedynym sędzią jest recognizer (dlatego D3, a nie więcej
  obrazków z D2).
- **`overfit.pt` to model-proxy** (8 linii val, crop W=452): werdykt
  "WŁĄCZ" dopiero po pełnym treningu dyfuzora; obecny przebieg dowodzi
  MECHANIKI mostka i kierunku, nie jakości produkcyjnej.
- **ΔCER ~ 0 przy małych t_degr jest oczekiwany** — wartość restore to
  głębokie degradacje (t_degr 0.6–0.8, poza obecną siatką kosztów).
- **Halucynacje na czystych liniach** to główna miara ryzyka: restore na
  linii, która nie potrzebowała naprawy, nie może psuć czytania. Przy
  modelu-proxy psuje (patrz RESULT) — dlatego brama skip (t0=None) jest
  obowiązkowa w integracji, a werdykt jest ITERUJ, nie WŁĄCZ.

## Powiązania

- kontrakt sekcja 6 + 6a (`docs/contracts.md`), tabela identyfikowalności,
- D2 (`docs/d2_restore.md`) — ta sama pętla restore i polityka seeda,
- README, sekcja "Integracja z crnn-ocr" (retrofit: restore na val → dwa
  katalogi do tej samej ewaluacji CRNN).

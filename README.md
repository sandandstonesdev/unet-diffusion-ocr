# unet-diffusion-ocr

## Co to jest

U-Net detekcyjny (podział skanu na linie) + dewarp + dyfuzyjny restaurator linii (SDEdit).
**Zakres: od skanu do naprawionego obrazka linii** 

CRNN to osobne repo ([crnn-ocr](https://github.com/sandandstonesdev/crnn-ocr)) —
konsumuje nasz wynik 1:1, bez zmian w swoim loaderze. Flow nasz (z granicą
repo na końcu):

```
SKAN STRONY
   │
   ▼
[TOR S]        "gdzie jest linia?"          (segmentacja sieciowa)
   │  DetectedLine: image, bbox, baselines, score, truncated
   ▼
[MODEL-FREE]   "wyprostuj i znormalizuj"    (zwykły kod, zero uczenia)
   │  dewarp → (1, 32, W) float32 [0,1]
   ▼
[TOR D]        "wyczyść piksele"            (dyfuzor, OPCJONALNY, z bramą skip)
   │  restore() — ta sama W, ten sam baseline
   ▼
 WYJŚCIE REPO: linia (1, 32, W) float32 [0,1] — kontrakt styku
──────────────────── granica repo ────────────────────
[CRNN]         "przeczytaj linijkę"         (CTC → tekst, 84 klasy NFC)
```

**Status: WIP** — gotowe: kontrakty (`docs/contracts.md`) + harmonogram
(`configs/schedule.py`) + loader linii (`data/line_dataset.py`) + degradacje
G/R (`data/degrade.py`) + **bramka D0 spełniona** (`make_d0_grid.py`, wpis:
`docs/d0_grid.md`) + **bramka D1 spełniona** (`model/` + `train_unet.py`
--overfit, wpis: `docs/d1_gate.md`: overfit 1 batchu + roundtrip restore)
+ **D2 zaimplementowane** (pętla SDEdit `pipeline/restore.py`, bramka
`make_d2_sheet.py`, wpis: `docs/d2_restore.md`)
+ **D3 zaimplementowane** (ΔCER: `pipeline/ocr_bridge.py` + `evaluate.py`,
wpis: `docs/d3_cer.md` — raport na CRNN z crnn-ocr)
+ **tor S zaimplementowany (S0–S3)**: renderer stron + maski GT
(`data/renderer.py`, bramka `make_s0_sheet.py`), trening detektora
(`train_detect.py`, bramka `--overfit`), splitter `detect_lines` + dewarp
(`pipeline/detect.py`, `pipeline/dewarp.py`; wpis: `docs/s_gate.md`).
W trakcie: pełny trening dyfuzora i detektora (checkpointy produkcyjne do
`restore` / `infer`).

Dwa osobne modele, trenowane niezależnie (wspólna tylko klasa sieci `model/unet.py`):

| | U-Net detekcyjny (S-tor) | U-Net dyfuzyjny (D-tor) |
|---|---|---|
| uczy się | maska bazowej linii per piksel | ε-prediction: „jaki szum dodano do linii" |
| loss | BCE + Dice | MSE na szumie + harmonogram T=300 |
| dane | strony renderowane + maski GT (`S0`) | czyste linie z crnn-ocr, bez par |
| trening | `train_detect.py` → `checkpoints/detect/` | `train_unet.py` → `checkpoints/diffusion/` |
| inference | raz na stronę: skan → `DetectedLine` | opcjonalnie per linia: `restore()` |

Kolejność trenowania dowolna — jeden moduł od zera naraz. Tor D nie czeka na tor S
(trenuje się na liniach prosto z `data/raw/`, loader crnn-ocr bez zmian).

## Struktura katalogów

```
unet-diffusion-ocr/
│
├── README.md                  # ten plik
├── environment.yml            # specyfikacja środowiska conda
├── ruff.toml                  # linter jak w crnn-ocr
├── .gitignore
│
├── docs/
│   ├── contracts.md           # umowa styków + tabela kontrakt→test→status
│   ├── d0_grid.md             # wpis bramki D0: siatka 200 próbek + sha manifestu
│   ├── d1_gate.md             # wpis bramki D1: overfit + roundtrip restore
│   ├── d2_restore.md          # wpis bramki D2: restore SDEdit, siatka t0
│   ├── d3_cer.md              # wpis bramki D3: ΔCER na CRNN z crnn-ocr
│   └── s_gate.md              # wpisy bramek S0/S1: renderer + overfit detektora
│
├── configs/
│   ├── diffusion.yaml         # hiperparametry OBU torów (diffusion, restore, d3, detect)
│   └── schedule.py            # harmonogram cosinusowy + q_sample + t_frac_to_idx (tylko dyfuzor)
│
├── data/
│   ├── __init__.py
│   ├── renderer.py            # renderer stron + maski GT baseline'ów (S0) + BAND_ABOVE/BELOW
│   ├── line_dataset.py        # czyste linie (1,32,W) [0,1] do treningu dyfuzora (gotowe)
│   └── degrade.py             # G-degradacja (q_sample, siatka t_degr) + R-degradacje
│
├── model/
│   ├── __init__.py
│   ├── unet.py                # klasa U-Net (M1: 3 piętra, base 32, GN(8)+SiLU) — dla obu modeli
│   ├── time_embed.py          # embedding t (warunkowanie tylko dyfuzora)
│   └── ddim.py                # sampler DDIM eta=0 (bramka D1 + podstawa restore w D2)
│
├── pipeline/
│   ├── __init__.py
│   ├── detect.py              # detect_lines: strona → maska → DetectedLine (S2)
│   ├── dewarp.py              # dewarp: model-free baseline z atramentu, resize H=32, [0,1] (S3)
│   ├── restore.py             # pętla SDEdit (DDIM od t0 do 0) + brama/skip (D2)
│   └── ocr_bridge.py          # mostek D→CRNN: OCRReader + cer z ../crnn-ocr (D3)
│
├── metrics.py                 # ΔCER retrofit — restore na val → data/restored/ → ewaluacja CRNN na obu katalogach
├── train_detect.py            # trening detektora: maski, BCE+Dice, EMA, bramka --overfit (S1)
├── train_unet.py              # trening dyfuzora: ε-prediction, MSE, EMA (D1)
├── evaluate.py                # ΔCER + mapa 2D (t_degr, t0) — D3
├── infer.py                   # skan → lista naprawionych linii (SZKIELET — po pełnym treningu)
├── make_d0_grid.py            # bramka D0: siatka 200 próbek G → runs/d0_grid/ (manifest JSONL + sha256)
├── make_d2_sheet.py           # bramka D2: restore 1 linii, siatka t0 → runs/d2_restore/
├── make_s0_sheet.py           # bramka S0: renderer stron + maski GT → runs/s0_render/ (overlay + sha256)
│
├── runs/                      # logi TensorBoard + artefakty bramek D0-D3 i smoke (IGNOROWANE)
├── checkpoints/               # modele (IGNOROWANE): detect/, diffusion/
├── data/raw/                  # dane pobierane osobno (IGNOROWANE)
└── tests/                     # kontrakt→test→status (docs/contracts.md):
                               # test_schedule, test_line_dataset, test_contracts,
                               # test_model, test_restore, test_d3, test_smoke,
                               # test_smoke_artifacts, test_real_flow,
                               # test_s (kontrakty S), test_s_smoke,
                               # test_s_smoke_artifacts, test_s_real_flow
```

`data/raw/`, `runs/`, `checkpoints/` ignorowane przez git — dane i artefakty, nie kod.

## Kontrakty

Pełna umowa styków z tabelą kontrakt→test→status: **`docs/contracts.md`**.

Od dewarpu w prawo jedna konwencja: **[0,1] float32, H = 32** (dziedziczone z
`data/dataset.py` w crnn-ocr — jedno źródło prawdy). Padding zerami z prawej robi
dopiero `collate` CRNN — restaurator go nie dotyka. Kontrakty:

- `DetectedLine` — surowy wycinek skanu (splitter nie skaluje i nie normalizuje),
- `dewarp` → `(1, 32, W) float32 [0,1]` — właściciel konwencji,
- `restore` — przelotowy: ta sama W, ta sama geometria baseline'u; wewnętrznie
  pracuje w [-1,1], konwersje zamknięte w środku.

```python
@dataclass
class DetectedLine:
    image: np.ndarray
    bbox: tuple[int, int, int, int]
    baselines: tuple[int, int]
    score: float
    truncated: bool

def dewarp(line: DetectedLine) -> Tensor:
    ...

def restore(degraded: Tensor, t0: float | None = None) -> Tensor:
    ...
```

## Kamienie milowe

| Tor | Zadanie | Definicja gotowości | Status |
|---|---|---|---|
| D0 | adapter danych + degradacje G/R | loader linii (= LineDataset z crnn-ocr); 200 próbek siatki G | gotowy (`docs/d0_grid.md`) |
| D1 | trening U-Net dyfuzyjnego | próbki DDIM = spójne linie; overfit-check na 1 batchu | gotowy (`docs/d1_gate.md`) |
| D2 | pętla SDEdit `restore()` | działa na 1 zdegradowanej linii; siatka t0 {0.2, 0.3, 0.5, 0.7} | gotowy (`docs/d2_restore.md`) |
| D3 | ewaluacja ΔCER | raport na CRNN z crnn-ocr; decyzja: włącz / odłóż / iteruj (v2) | gotowy (`docs/d3_cer.md`) |
| S0 | renderer: linie → strony + maski GT | maski spójne z renderem | gotowy (`docs/s_gate.md`) |
| S1 | trening U-Net detekcyjnego | maska spójna na stronach testowych; overfit-check | gotowy (`docs/s_gate.md`) |
| S2 | postprodukcja: maska → `DetectedLine` | bboxy vs 10–20 ręcznie anotowanych linii | v0 gotowy (testy syntetyczne; anotacje realne — po ehri-pl-lines) |
| S3 | dewarp: `DetectedLine` → linia (1,32,W) | kontrakt [0,1]/H=32 + prostowanie | gotowy (`tests/test_s.py`) |

## Dane

Dwa zbiory danych (styl crnn-ocr: trening / ewaluacja / test):

| | Dyfuzor (D) | Detektor (S) |
|---|---|---|
| trening | [ocr-pl-lines](https://huggingface.co/datasets/PiotrSty/ocr-pl-lines) train — te same linie co CRNN | strony renderowane w S0 z linii train (maski GT za darmo) |
| ewaluacja | ocr-pl-lines val po degradacjach G/R | strony renderowane z linii val |
| test | [ehri-pl-lines](https://huggingface.co/datasets/PiotrSty/ehri-pl-lines) test — 81 realnych linii | ehri-pl-lines — porównanie bboxów z kilkoma anotacjami |

Pary `{base}.png` + `{base}.txt` pobierz osobno (`snapshot_download`) i umieść w:

```
data/raw/train/        # ocr-pl-lines train (te same pliki co crnn-ocr/data/raw/train)
data/raw/val/          # ocr-pl-lines val
data/raw/ehri-test/    # ehri-pl-lines test
```

Uwaga: ehri-pl-lines to ortografia historyczna — przed ΔCER przefiltruj teksty przez
charset 84 klas z crnn-ocr. Atrybucja: ehri-pl-lines — EHRI / Archiwum ŻIH, CC-BY 4.0;
ocr-pl-lines — MIT.

## Instalacja

```bash
conda env create -f environment.yml
conda activate unet_diffusion_ocr
python -m pytest tests/           # bramka: testy kontraktów obu torów (schedule, loader, styki, restore, smoke, tor S)
python -m tests.test_smoke        # flow na syntetycznej linii: in/out każdego etapu toru D
python -m tests.test_s_smoke      # flow na syntetycznej stronie: in/out każdego etapu toru S
ruff check .                      # linter, konfiguracja jak w crnn-ocr
```

## Szybki test toru D (od zera)

Kolejność odtwarza kamienie D0–D3. Wszystko działa bez pobierania danych
(linie syntetyczne/val-fallback), a `evaluate.py` wymaga jeszcze `../crnn-ocr`
(sekcja Integracja). Każdy krok zostawia liczby i artefakty w `runs/`
(ignorowane przez git):

```bash
python -m pytest tests/ -v                     # 1. kontrakty: degradacje, restore, determinizm, mostek
python -m tests.test_smoke                     # 2. mechanika toru na 1 linii: harmonogram -> G -> trening -> restore -> OCR
python -m tests.test_smoke_artifacts           # 3. to samo + artefakty do przejrzenia: runs/smoke_flow/ (PNG + summary.json z sha256)
python make_d0_grid.py --synthetic --limit 3   # 4. degradacje G: próbki PNG + manifest.jsonl (sha256)
python train_unet.py --overfit                 # 5. bramka D1: overfit + roundtrip restore -> checkpoints/diffusion/overfit.pt
python -m pytest tests/test_real_flow.py -v    # 6. realny flow: linia val + overfit.pt, restore obniża MSE (skip bez artefaktów)
python make_d2_sheet.py                       # 7. bramka D2: restore 1 linii, siatka t0 -> runs/d2_restore/
python evaluate.py --limit 20                 # 8. bramka D3: ΔCER na CRNN -> runs/d3_cer/ (smoke, potem bez --limit)
```

Co gdzie patrzeć:

- **`python -m tests.test_smoke`** — najszybszy sposób na zrozumienie przepływu:
  drukuje in/out każdego etapu (ᾱ harmonogramu, linia [0,1], wnętrze [-1,1],
  degradacja, krok treningu, restore z bramą skip, tekst z CRNN); zero danych,
  zero checkpointów, ~30 s na CPU,
- **`python -m tests.test_smoke_artifacts`** — to samo + zapis do
  `runs/smoke_flow/`: czysta vs zdegradowana vs restore per t0
  (`contact_sheet.png`), `summary.json` z sha256 (dwa przebiegi dają te same
  hashe) i teksty OCR — mini-triada „na oko" bez odpalania bramek; w pytest
  pisze do tmp_path, repo zostaje czyste,
- `runs/d0_grid/manifest.jsonl` — każda próbka odtwarzalna z (linia, t_frac, seed),
- `checkpoints/diffusion/overfit.pt` + `runs/d1_overfit/summary.json` — bramka D1,
- `runs/d2_restore/` — `summary.json` (MSE i przesunięcie środka ciężaru per t0),
  `contact_sheet.png` (oryginał / degradowana / restore per t0 — ocena wzrokiem),
- `runs/d3_cer/` — `summary.json` + `heatmap.png` (ΔCER per (t_degr, t0),
  halucynacje) + `manifest.jsonl` (per linia); pełny odczyt: `docs/d3_cer.md`.

## Szybki test toru S (od zera)

Drabina lustrzana do toru D (smoke → artifacts → real_flow), potem bramki.
Zero pobierania danych (linie PIL albo val-fallback). Parametry toru S:
sekcja `detect` w `configs/diffusion.yaml`:

```bash
python -m pytest tests/test_s.py -v            # 1. kontrakty S: renderer, determinizm, spójność rotacji, loss, splitter, dewarp, integracja S2->S3
python -m tests.test_s_smoke                   # 2. mechanika toru na 1 stronie: render -> 1 krok treningu -> mapa p -> linie -> dewarp -> (OCR)
python -m tests.test_s_smoke_artifacts         # 3. to samo + artefakty do przejrzenia: runs/s_smoke_flow/ (overlay, linie, summary.json z sha256)
python make_s0_sheet.py                        # 4. bramka S0: strony + maski GT + overlay -> runs/s0_render/ (sha256 stabilne)
python make_s0_sheet.py --from-val             #    to samo z liniami data/raw/val
python train_detect.py --overfit              # 5. bramka S1: overfit 2 stron val, val(EMA) < 0.15 -> checkpoints/detect/overfit.pt
python -m pytest tests/test_s_real_flow.py -v # 6. realny flow: strona val + overfit.pt, pokrycie GT >= 80% (skip bez artefaktów)
python train_detect.py                         # 7. pełny trening detektora -> checkpoints/detect/detect_best.pt
```

Co gdzie patrzeć:

- `tests/test_s.py::test_render_rotation_consistency` — zaporowy test
  zgodności maski/manifestu/atramentu po rotacji ±2° (błąd znaku w macierzy
  obrotu łapie empirycznie),
- `python -m tests.test_s_smoke` — najszybsze spojrzenie na przepływ S:
  in/out każdego etapu (strona, maska, loss, mapa p, DetectedLine, dewarp,
  tekst z CRNN); zero danych, ~10 s na CPU,
- `runs/s_smoke_flow/overlay.png` — czerwone pasy baseline'ów na środkach
  linii na pochylonej stronie; `contact_sheet.png` — dewarpowane linie;
  `summary.json` z sha256 (dwa przebiegi dają te same hashe),
- `runs/s0_render/overlay_*.png` + `summary.json` — bramka S0 (sha stabilne),
- `checkpoints/detect/overfit.pt` + `runs/s1_overfit/summary.json` — bramka S1
  (val na wagach EMA); pełny odczyt: `docs/s_gate.md`,
- `python -m tests.test_s_real_flow` — realna strona val (poza batchem
  overfitu) + EMA z ckpt: raport pokrycia GT + grafika do
  `runs/s_real_flow/`,
- tor S→D end-to-end: `detect_proba` → `detect_lines` → `dewarp` →
  `(1,32,W)` [0,1] — potem opcjonalnie `restore` (tor D) i CRNN.

## Integracja z crnn-ocr

`infer.py` (szkielet — po pełnym treningu torów) ma zwracać naprawione linie
`(1, 32, W)` [0,1] — kontrakt identyczny z wyjściem
dewarpa, więc CRNN (collate → CRNN → greedy CTC) konsumuje bez zmian w loaderze.
Najprostszy retrofit: restore na `data/raw/val` → zapis do `data/restored/val/` →
ta sama ewaluacja CRNN na obu katalogach.

Bramka D3 (ΔCER, `evaluate.py`) wymaga repo crnn-ocr sklonowanego **OBOK**
(`../crnn-ocr`) z `checkpoints/best.pt` — konfiguracja w sekcji `d3`
`configs/diffusion.yaml` (`crnn_repo`, `crnn_ckpt`). Mostek:
`pipeline/ocr_bridge.py` — importuje logikę CRNN (model, dekoder, CER) bez
kopiowania czegokolwiek; wymaga zależności środowiska crnn-ocr (rapidfuzz,
torchvision).

## Wyniki

Pierwszy pełny raport ΔCER (D3, model-proxy `overfit.pt`, 182 linie val,
CRNN z crnn-ocr): **ΔCER < 0 w 11/12 komórek siatki (t_degr, t0)** — restore
pomaga recognizerowi na zdegradowanych liniach; best t0 rośnie z t_degr
(0.2 / 0.5 / 0.7). Kontrola halucynacji (restore na czystych) NIEspełniona
— efekt modelu-proxy, nie mostka. Werdykt: **ITERUJ** — pełne liczby, mapa
i odczyt: `docs/d3_cer.md` (artefakty: `runs/d3_cer/`). Do zrobienia po
pełnym treningu dyfuzora: ponowny ΔCER, degradacje R, test realny na
ehri-pl-lines (po filtrze charset 84 klas).

## Licencja

Kod projektu: licencja **MIT** — pełny tekst w [LICENSE](LICENSE).

Dane (`data/raw/`) nie są częścią repozytorium. Zbiór [ocr-pl-lines](https://huggingface.co/datasets/PiotrSty/ocr-pl-lines)
jest udostępniony na licencji **MIT** (zgodnie z kartą datasetu), więc publikacja
artefaktów treningu nie jest ograniczona. Zbiór [ehri-pl-lines](https://huggingface.co/datasets/PiotrSty/ehri-pl-lines)
— licencja **CC-BY 4.0** (EHRI / Archiwum ŻIH): wymagana atrybucja; materiał
historycznie wrażliwy, używany wyłącznie do badań OCR/HTR, nie jest redystrybuowany.

## Autorzy

* **Paweł Aksiutowicz** — Lead Developer

## Podziękowania

* Generowanie i optymalizacja kodu przy wsparciu **Mistral AI**

* Szczególne podziękowania za nieocenione zasoby, kod i mocne wsparcie w nauce:

  * Kacper Wikieł [@kwikiel](https://github.com/kwikiel/)

  * Arkadiusz Słota [@Maggio333](https://github.com/Maggio333)

  * **Piotr Styla** [@PiotrStyla](https://github.com/PiotrStyla/) — [zbiór linii treningowych](https://huggingface.co/datasets/PiotrSty/ocr-pl-lines) oraz [ehri-pl-lines](https://huggingface.co/datasets/PiotrSty/ehri-pl-lines)

  * **Slayer AI Labs** [@slayerlabs](https://github.com/slayerlabs)

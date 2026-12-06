# Kontrakty modułów

Jedno źródło prawdy konwencji obrazka: `crnn-ocr/data/dataset.py` (loader CRNN —
konsument naszych wyjść). Ten plik jest umową **styku między modułami**;
każdy kontrakt ma test (sekcja 8). Zasada: kontrakt najpierw, implementacja
potem; testy z przyszłych kamieni mają `pytest.mark.skip` z powodem.

## 1. Obrazek linii (jedna konwencja od dewarpa w prawo)

- tensor linii: **`(1, 32, W)` float32, zakres [0,1]**, atrament ≈ 0 (ciemny), tło ≈ 1,
- `H = 32` zawsze; **W zmienna per linia** i niezmienna na całym torze D
  (degradacje i `restore` są przelotowe w szerokość),
- padding zerami z prawej robi **dopiero collate CRNN** — restaurator go nie
  dotyka i nie dodaje paddingu,
- wnętrze dyfuzora pracuje w **[-1,1]** (`x2 = 2·x − 1`); konwersja [0,1] ↔ [-1,1]
  wyłącznie na brzegach funkcji, nigdy w środku pipeline.

## 2. Czas (tylko dyfuzor)

- `t_frac` ∈ [0,1] — ułamek harmonogramu (ludzie, configi, raporty),
- `t_idx` ∈ {0..T-1} — indeks do tablic ᾱ (kod),
- zamiana **wyłącznie** przez `t_frac_to_idx(t_frac, T)`,
- `T = 300, s = 0.008, beta_max = 0.999` — `configs/diffusion.yaml`.

W skrócie: `t_frac` do modelu idzie przez embedding (ułamek), do tablic ᾱ jako
indeks. Pomylenie tych dwóch to klasyczny bug dyfuzora — testowane w
`test_schedule.py`.

## 3. Harmonogram (`configs/schedule.py`) — zaimplementowany

- `cosine_schedule(T=300, s=0.008, beta_max=0.999)` →
  `{"betas": np.ndarray[T], "alphas_cumprod": np.ndarray[T]}`,
- gwarancje: ᾱ ściśle malejąca; `ᾱ[0] = 1 − β₁ > 0.99` (nigdy dokładnie 1 —
  dlatego `q_sample(t=0)` trzyma x0 do tolerancji **atol=2e-3**, nie 1e-5);
  `ᾱ[T-1] < 0.01`; `β ∈ [0, beta_max]`,
- `q_sample(x0, t, noise, acp)`: `x_t = √ᾱ_t·x0 + √(1−ᾱ_t)·ε`;
  x0/noise: `(B, 1, W)` albo `(B, 1, H, W)` — ᾱ rozciąga się po liczbie osi x0
  (poprawny broadcast batcha; regresja w testach),
- ε (`noise`) zawsze dostarczane z zewnątrz — determinizm przez
  `torch.Generator(seed)`; funkcja sama nie losuje.

## 4. Loader linii (`data/line_dataset.py`) — zaimplementowany

- `LineDataset(root)` indeksuje `*.png` **posortowane** (deterministyczna
  kolejność); pliki `.txt` są ignorowane (D-tor trenuje bez tekstu) —
  brak par jest zamierzony,
- `__getitem__` → `{"image": (1,32,W) float32 [0,1],
  "path": str, "width": int}` (dict, nie goły tensor),
- resize **identyczny** z crnn-ocr: `W = max(1, round(w · 32 / h))`,
  `img.resize((W, 32))` bez jawnego filtra — jak w `crnn-ocr/data/dataset.py`,
- filtry CRNN (charset, CTC) **nie działają** w loaderze dyfuzora; jeśli пара
  ΔCER ma pasować do ewaluacji CRNN, filtrowanie jest po stronie konsumenta (D3),
- bucketing po szerokości (`w_bucket`) — zaimplementowany w `train_unet.py`
  (`_make_batches`: kubełki W, crop do min W); padding dopiero w collate CRNN,
  nie tutaj.

## 5. Degradacje (`data/degrade.py`) — zaimplementowane

- `degrade_g(x0[0,1], t_frac, schedule, seed, noise=None) -> (1,32,W) [0,1]`:
  wewnątrz [-1,1] → `q_sample` → powrót z clamp; W bez zmian; ten sam seed →
  bajtowo identyczny wynik. `t_frac`: float albo (B,) per linia; `noise`:
  opcjonalne ε z zewnątrz (parowanie (x_t, ε) w treningu D1), None → losowane
  z `Generator(seed)`; zamiana t_frac→indeks wyłącznie przez `t_frac_to_idx`,
- `degrade_r(x0, kind, seed)`: `kind ∈ RKind` (Literal: blur_gauss, blur_motion,
  noise_gauss, salt_pepper, bleed_through, jpeg, contrast); operacje na [0,1],
  W bez zmian, **tło ≠ atramentu nie rozlewa się** (kontrast dotyka tylko
  atramentu); siła degradacji losowana z `Generator(seed)` — determinizm,
- bramka D0 (`make_d0_grid.py`): 20 linii val × 10 poziomów `t_frac` = 200
  próbek → `runs/d0_grid/` (PNG + manifest JSONL z sha256); wpis bramki:
  `docs/d0_grid.md`.

## 5a. Model dyfuzyjny (`model/`) — zaimplementowany (D1)

- `sinusoidal_embedding(t[B] ułamek, dim=128, T=300) -> (B, dim)`:
  rdzeń = 4·base 32; drabina częstotliwości **geometryczna π..π·T** (nie 2^k·π
  jak notebook — przy half=64 najwyższe freq przerastają float32 i łamią
  „bliskie t → podobne wektory"); `SinEmb`: rdzeń + MLP(128→128→128);
  t do embeddingu **wyłącznie jako ułamek** (sekcja 2),
- para (sin, cos) = **pełna faza kroku t** — punkt na okręgu; sam cos fazy
  nie wyznacza (przy t=0 czułość dopiero kwadratowa); wektor ma stałą normę
  √(dim/2), a sąsiednie kroki są równo odległe — jednolite etykiety
  „stadium szumu"; czysta funkcja, zero parametrów — wzór zdefiniowany
  dla dowolnego t (siatka 300 to konwencja, nie limit); t jest
  **globalne per obrazek** — jeden wektor 128 na linię („ta linia jest
  zaszumiona do stadium t"), nie per piksel; pozycji w siatce (y,x) dyfuzor
  nie koduje (to rola konwolucji w U-Net),
- `UNet(in, out, base=32, levels=3, emb_dim=128)`: GN(8)+SiLU, skipi,
  padding do wielokrotności 2^levels wewnątrz + crop na wyjściu (W dowolna,
  przelotowa — sekcja 1); warunkowanie t = **modulacja** `x·(1+scale)+shift`
  po GN, przed SiLU, per-blokowa projekcja `Linear(128→2·ch)` — jedyne
  miejsce kontaktu t z pikselami; detektor
  woła bez emb (`emb_dim=0`); ~1M parametrów; wyjście bez aktywacji
  (ε-prediction surowe),
- `ddim_sample(model, emb_fn, x_start, t_start_idx, acp, steps, eta=0,
  clamp_x0=True)`: deterministyczny (eta=0); **clamp x̂0 do [-1,1]** —
  bez niego przy ᾱ→0 łańcuch zsunięty z manifolda (patrz `docs/d1_gate.md`);
  używają go bramka D1 (generacja) i `restore()` w D2 (SDEdit od t0),
- trening (`train_unet.py`): ε-prediction MSE na `q_sample`, wnętrze [-1,1],
  AdamW + EMA (inferencja na EMA), bucketing szerokości (crop do min W,
  bez paddingu); bramka D1: overfit 1 batchu (ε-MSE < 0.02) + roundtrip
  restore t0=0.7 (MSE < 0.01); wpis: `docs/d1_gate.md`,
- **detektor (S1, `train_detect.py`)** — zaimplementowany: TEN SAM UNet
  wołany bez warunkowania (`emb_dim=0`, `emb=None`, zero projekcji
  embeddingu t), sigmoid dokłada sobie detektor; loss BCEWithLogits + Dice
  per-sample (baseline ~3–4% pikseli strony — bez Dice sieć przewiduje
  wszędzie 0); EMA jak tor D, walidacja i inferencja na EMA; TRAIN on-the-fly
  (render per step) + VAL pre-render (20 stron, seed 1000); ckpt jak D1:
  `{"model", "ema", "step", "val_loss", "config"}`, osobny katalog
  `checkpoints/detect/`; bramka S1: overfit 2 stron val, val(EMA) < 0.15
  (wpis: `docs/s_gate.md`).

## 6. Mostek S → D (`pipeline/`) — zaimplementowany (S0–S3 + restore D2)

- `DetectedLine`: **surowy wycinek strony** (uint8; splitter nie skaluje i nie
  normalizuje), bbox w przestrzeni strony, `baselines=(x_start, x_end)`,
  score 0–1, `truncated` = linia dotyka brzegu,
- **renderer (`data/renderer.py`, S0)** — zaimplementowany: strony syntetyczne
  768×576, margin 40, slot 40–52 px (pitch między liniami), max 16 linii;
  linie (1,32,W) [0,1]
  wklejane 1:1 bez skalowania; rotacja ±2° przez `F.grid_sample` (CPU);
  maska GT = baseline per piksel rysowany PO rotacji z transformowanych
  końców (spójny z manifestem co do piksela); manifest: `baselines`,
  `baseline_y=(y_lewa,y_prawa)`, `bbox`, `truncated`; determinizm per
  `(seed, page_idx)`; stałe `BAND_ABOVE=26`/`BAND_BELOW=6` (jedno źródło
  geometrii pasma dla S2/S3); parametry: `configs/diffusion.yaml::detect`
  (jedno źródło prawdy, zero hardkodów); bramka: `make_s0_sheet.py`
  (wpis: `docs/s_gate.md`),
- **detect_lines (`pipeline/detect.py`, S2)** — zaimplementowany, postprocessing
  v0: threshold ≥ score_min → connected components (BFS, czysty python,
  8-sąsiedztwo) → odrzut <4 pikseli i szerokości < min_len_px → wycinek =
  pasmo `[min_y−BAND_ABOVE, max_y+BAND_BELOW)` clamp do strony, min 8 px;
  `image` = SUROWY wycinek uint8 (`page[top:bot, x0:x1+1]`, `.copy()`),
  `baselines=(x0, x1)` w przestrzeni strony, score = mean(prob w komponencie),
  truncated = dotyka krawędzi; sortowanie po (y, x) = kolejność czytania,
- **dewarp (`pipeline/dewarp.py`, S3)** — zaimplementowany, model-free
  (baseline z atramentu wycinka, nie z detekcji): per kolumna najniższy
  ciemny piksel (<200 uint8) → robust prosta (polyfit + odrzut residuów
  > max(3, percentyl 90) + refit; <4 kolumny z atramentem → fallback środek
  wycinka) → prostowanie przy |kąt| ≥ 0.05° (PIL BILINEAR, fillcolor=255)
  → pasmo `[y_mid−26, y_mid+6]` clamp → degenerat (<4 px) → środek, wys. 32
  → resize do H=32 WZOREM LOADERA (`W = max(4, round(w·32/h))`) → /255
  → `(1, 32, W)` float32 [0,1]; wejście nie-uint8 → TypeError,
- `dewarp(DetectedLine) → (1,32,W) float32 [0,1]` — **właściciel konwencji**
  sekcji 1; wzór resize jak loader,
- `restore(x[0,1], t0) → (1,32,W) [0,1]` — **zaimplementowany (D2,
  `pipeline/restore.py`)**: przelotowy — ta sama W, ta sama geometria
  baseline (przesunięcie środka ciężaru < 1 px); SDEdit: `q_sample` do t0
  → DDIM (eta=0) do 0. Szczegóły kontraktowe:
  - wejście **wyłącznie** `(1, 32, W)` float32 [0,1]; 4 osie → ValueError
    (nie cichy squeeze — batch jest rolą collate CRNN),
  - **brama/skip**: `t0` w {None, <= 0} → przelot bajtowo identyczny
    (`x.clone()`), dyfuzor nie ruszony; decyzja skip/restore należy do
    callera (jawne `t0`), kryteria confidence CRNN są poza modułem,
  - klasa `Restorer` (ładowana raz, wołana wielokrotnie) + cienka funkcja
    modułowa `restore()` (sygnatura z README; instancje cache'owane po
    (ckpt, ddim_steps, device)),
  - harmonogram z `ckpt["config"]` (T, s, beta_max), nie z bieżącego yaml;
    inferencja na wagach **ema** (nigdy "model"), eval + no_grad,
  - **polityka seeda epsilona**: `derive_seed(base, line_id) =
    sha256("{base}:{line_id}") % 2^31` — determinizm per linia niezależny
    od kolejności wołań (pod pętlę ΔCER i integrację OCR_engine);
    config: sekcja `restore` (`ckpt`, `ddim_steps`, `t0_grid`, `seed`).

## 6a. Mostek D → CRNN (`pipeline/ocr_bridge.py`) — zaimplementowany (D3)

- zależność zewnętrzna: `../crnn-ocr` z `checkpoints/best.pt` (config:
  sekcja `d3`); **zero kopiowanej logiki CRNN** — import z crnn-ocr:
  `build_model_from_ckpt`, `charset_from_ckpt` (predict.py),
  `greedy_decode` (decoding/greedy.py), `cer` (metrics.py, rapidfuzz),
- pułapka importu: oba repo mają pakiety `data`/`model` — import crnn-ocr
  idzie z tymczasową podmianą `sys.modules`/`sys.path` (moduły crnn-ocr
  widzą swoje pakiety podczas ładowania, nasze wracają po nim),
- `OCRReader.read(line: (1,32,W) float32 [0,1]) -> str`: unsqueeze do
  (1,1,32,W) → CRNN → logits.cpu() → greedy CTC; walidacja kształtu jak
  `check_line` w restore (4 osie → ValueError); eval + no_grad; metadane
  ckpt (epoch, val, itos) w atrybutach,
- `cer(ref, hyp)`: jedno źródło definicji — `crnn-ocr/metrics.py`,
- ewaluacja ΔCER: `evaluate.py` (bramka D3) — konsumuje `Restorer`,
  `OCRReader` i referencje NFC z filtrem alfabetu; wpis: `docs/d3_cer.md`.

## 7. Środowisko i uruchomienia

- środowisko: `environment.yml` (torch, numpy, pillow, pyyaml, pytest, ruff,
  matplotlib); mostek D3 (`pipeline/ocr_bridge.py`, `evaluate.py`) wymaga
  dodatkowo rapidfuzz i torchvision (środowisko crnn-ocr) — testy CRNN
  są skip, gdy brak `../crnn-ocr/checkpoints/best.pt`,
- testy: `python -m pytest tests/` (projektowe) — sanity:
  `python -m tests.test_contracts`,
- lint: `ruff check .` (konfiguracja `ruff.toml` jak w crnn-ocr).

## 8. Tabela identyfikowalności (kontrakt → test → status)

| Kontrakt | Test | Status |
|---|---|---|
| harmonogram: kształty, monotoniczność, ograniczenia β/ᾱ | `test_schedule.py::test_schedule_shapes_and_bounds` | gotowy |
| czas: `t_frac_to_idx` ekstrema i monotonia | `test_schedule.py::test_t_frac_to_idx_extremes` | gotowy |
| `q_sample`: t=0 trzyma x0 (atol 2e-3) | `test_schedule.py::test_q_sample_at_t_zero_keeps_x0` | gotowy |
| `q_sample`: t=T-1 zabija sygnał | `test_schedule.py::test_q_sample_at_t_max_kills_signal` | gotowy |
| `q_sample`: zgodność ze wzorem | `test_schedule.py::test_q_sample_matches_formula_manual` | gotowy |
| `q_sample`: broadcast batcha (regresja B>1) | `test_schedule.py::test_q_sample_batch_broadcast_regression` | gotowy |
| `q_sample`: determinizm z generatorem | `test_schedule.py::test_q_sample_determinism_with_seed` | gotowy |
| loader: kształt/dtype/zakres/sortowanie/wzór resize | `test_line_dataset.py` (wszystkie) | gotowy |
| styk dataset→dyfuzor spełnia sekcję 1 | `test_contracts.py::test_styk_dataset_dyfuzor` | gotowy |
| flow end-to-end (mock, 1 krok treningu) | `test_smoke.py::test_flow_smoke` | gotowy — rośnie z pipeline: D0 degrade_g, D1 realny model, D2 restore (skip/przelotowość/determinizm), D3 opcjonalny OCR; tor S (renderer/dewarp) testuje `test_s.py` |
| warstwa zapisu artefaktów: PNG (W, 32) uint8, sha256, determinizm bajtowy | `test_smoke_artifacts.py::test_smoke_artifacts` | gotowy (pytest: tmp_path; `python -m`: runs/smoke_flow/) |
| realny flow: restore na linii val z overfit.pt obniża MSE; determinizm; brama skip | `test_real_flow.py` (3 testy) | gotowy (skip bez data/raw/val albo ckpt; pytest bez plików, `python -m`: grafika do runs/real_flow/) |
| degrade_g: [0,1], W, determinizm | `test_contracts.py::test_degrade_g_contract` | gotowy |
| degrade_r: [0,1], W, determinizm, kontrast tylko atrament | `test_contracts.py::test_degrade_r_contract` | gotowy |
| embedding: kształty (B,128), determinizm, bliskie t podobne | `test_model.py::test_sinusoidal_embedding_*` | gotowy |
| UNet: forward dummy (1,1,32,W), W przelotowa, modulacja t, <5M param | `test_model.py::test_unet_*` | gotowy |
| DDIM eta=0: kształty, determinizm, clamp x̂0 | `test_model.py::test_ddim_shapes_and_determinism` | gotowy |
| dewarp: właściciel konwencji [0,1]/H=32 | `test_contracts.py::test_dewarp_contract` | gotowy (S3) |
| renderer: kształty/zakresy, binarność maski | `test_s.py::test_render_page_shapes_and_ranges` | gotowy (S0) |
| renderer: determinizm per (seed, page_idx) | `test_s.py::test_render_page_determinism` | gotowy (S0) |
| renderer: spójność rotacji (maska/manifest/atrament, ±2°) | `test_s.py::test_render_rotation_consistency` | gotowy (S0) |
| loss_detect: idealna predykcja, pusta predykcja, niezgodne kształty | `test_s.py::test_loss_detect_*` | gotowy (S1) |
| detect_proba: (1,H,W) → (H,W) [0,1], walidacja 3 osi | `test_s.py::test_detect_proba_contract` | gotowy (S1) |
| splitter: pochylona kreska → 1 DetectedLine uint8, filtry, TypeError na float | `test_s.py::test_detect_lines_*` | gotowy (S2) |
| dewarp: prostowanie pasa ~2.5° (std ≤ 2.5), TypeError na nie-uint8 | `test_s.py::test_dewarp_*` | gotowy (S3) |
| S2→S3: strona z renderera → detect_lines → dewarp → (1,32,W) [0,1] | `test_s.py::test_s2_s3_integration_renderer_to_line` | gotowy (integracja) |
| flow S end-to-end (mock, detektor po 1 kroku, idealna p z GT) | `test_s_smoke.py::test_s_flow_smoke` | gotowy (mechanika; raport: `python -m tests.test_s_smoke`) |
| warstwa zapisu artefaktów S: PNG-i (strona/maska/overlay/linie H=32), sha256, determinizm bajtowy | `test_s_smoke_artifacts.py::test_s_smoke_artifacts` | gotowy (pytest: tmp_path; `python -m`: runs/s_smoke_flow/) |
| realny flow S: strona val + overfit.pt, pokrycie GT >= 80%, kontrakt dewarpu, determinizm | `test_s_real_flow.py` (3 testy) | gotowy (skip bez data/raw/val albo ckpt; `python -m`: grafika do runs/s_real_flow/) |
| restore: przelotowość geometrii + brama skip | `test_contracts.py::test_restore_passthrough_contract` | gotowy |
| restore: determinizm (seed per linia, kolejność wołań), walidacja wejścia/ckpt | `test_restore.py` (wszystkie) | gotowy |
| mostek CRNN: read (1,32,W) → str, cer z crnn-ocr | `test_d3.py::test_ocr_reader_read`, `test_d3.py::test_cer_from_crnn` | gotowy (skip bez crnn-ocr) |
| D3: referencje NFC + strip, filtr alfabetu itos | `test_d3.py::test_read_reference_*`, `test_d3.py::test_passes_alphabet` | gotowy |

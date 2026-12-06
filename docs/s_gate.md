# S — detekcja linii (wpisy bramek)

Kamienie toru S (README): S0 renderer, S1 trening detektora, S2 postprodukcja
(maska → `DetectedLine`), S3 dewarp. Bramki: `make_s0_sheet.py` (S0),
`train_detect.py --overfit` (S1). Kontrakty: docs/contracts.md sekcja 6;
decyzje (rozmiar strony, rotacja, loss, EMA) — jedno źródło prawdy:
`configs/diffusion.yaml::detect`.

## PROTOCOL S0 — renderer (data/renderer.py)

Definicja gotowości: *maski spójne z renderem* + determinizm.

- Strona 768×576 (wielokrotność 8), margin 40, slot (pitch linii) losowany
  40–52 px, max 16 linii/stronę; linie z puli (1,32,W) [0,1] wklejane 1:1
  (`torch.minimum`, tło = 1.0), bez skalowania — H=32 dewarpu pasuje.
- Rotacja strony θ ~ U(−2°, 2°) przez `F.grid_sample` na CPU (rotacja
  1−page z `padding_mode="zeros"` i odwrócenie — tło poza obrazem = biel);
  transformacja punktów: p' = c + R(θ)·(p − c), y w dół.
- Maska GT = baseline per piksel (~3 px), rysowana **po rotacji** z jawnie
  transformowanych końców (bez interpolacji): manifest i maska zgodne co do
  piksela. Manifest per linia: `baselines=(x_start,x_end)`,
  `baseline_y=(y_lewa,y_prawa)` (tylko do bramki S2), `bbox`, `truncated`.
- Determinizm: `rng = np.random.default_rng([seed, page_idx])` — ta sama
  para daje bajtowo identyczną stronę, maskę i manifest.
- Zaporowy test (`tests/test_s.py::test_render_rotation_consistency`):
  w kolumnach x_start/x_end maska ma atrament ≤2 px od `baseline_y`
  (rotation_deg=2.0) + na stronie z liniami-słupkami dół atramentu per
  kolumna ≤4 px od interpolowanego baseline'u — empirycznie łapie błąd
  znaku w macierzy obrotu (obie strony: maska-vs-manifest i strona-vs-manifest).

## RESULT S0 (bramka: python make_s0_sheet.py)

- 4 strony (linie PIL): n_lines = [15, 15, 14, 14] (sensowne 8–16),
  θ = +1.10° / +1.17° / −0.84° / −1.12°.
- Overlay (`runs/s0_render/overlay_*.png`): czerwone pasy baseline'ów
  przecinają środki linii na pochylonych stronach (strona grayscale +
  maska Reds α=0.5).
- Determinizm: dwa przebiegi dają identyczne sha256 wszystkich PNG
  (page/mask/overlay) i summary.json.
- Testy: `tests/test_s.py` — kształty/zakresy, binarność maski (zajętość
  ~3.8% przy 15 liniach — pas ~3 px), determinizm (torch.equal + manifest),
  spójność rotacji.
- Artefakty: `runs/s0_render/` (page_*.png, mask_*.png, overlay_*.png,
  summary.json z sha256 per PNG + manifest_lines) — ignorowane przez git.

## PROTOCOL S1 — trening detektora (train_detect.py)

Definicja gotowości: *maska spójna na stronach testowych; overfit-check*.

- Model: ten sam UNet co dyfuzor, wołany **bez warunkowania czasem**
  (`emb_dim=0`, `emb=None` — sekcja 5a); osobny checkpoint
  `checkpoints/detect/`, nigdy nie dzieli wag z dyfuzorem.
- Loss: BCEWithLogits + Dice per-sample (1 − 2·inter/union po (1,2,3));
  baseline to ~1–2% pikseli strony — bez Dice sieć uczy się przewidywać
  wszędzie 0.
- TRAIN on-the-fly (strony renderowane per step, rng z (seed, page_idx)),
  VAL pre-render (`val_pages`=20 z data/raw/val, **SEED=1000** — bramka
  porównywalna między przebiegami). Hybryda z decyzji S.
- EMA jak tor D; walidacja na wagach EMA (deepcopy + load_state_dict);
  inferencja na EMA. Format ckpt jak D1: {"model", "ema", "step",
  "val_loss", "config"} (config = sekcja detect z yaml).
- Bramka: `--overfit` — pierwsze 2 strony val w kółko; warunek:
  **val(EMA) < loss_target (0.15)** → `checkpoints/detect/overfit.pt` + [OK],
  przekroczenie → [FAIL] + SystemExit (nie łatać lossu po cichu).

## RESULT S1 (bramka: python train_detect.py --overfit)

- Pula: data/raw/train pusty → fallback data/raw/val (200 linii);
  2 strony val (seed=1000, idx 0–1) w kółko, 3000 kroków, AdamW lr 3e-4,
  EMA 0.99, batch 2, CUDA (~3.4 s/krok; na kroku 300 już 0.061).
- Zbieżność val(EMA): 1.78 (krok 1) → 0.86 (100) → 0.061 (300) → 0.0027
  (800) → **0.0002 (3000) << 0.15** → **[OK], bramka S1 spełniona**
  (`runs/s1_overfit/summary.json`: passed=true).
- Artefakty: `checkpoints/detect/overfit.pt` + `runs/s1_overfit/`
  (loss.png, summary.json) — ignorowane przez git.

## S2 → S3 sanity (po bramkach)

`detect_proba` (EMA z overfit.pt) → `detect_lines` → `dewarp`: pełny tor
S na stronie val (seed=1000, idx 5 — poza batchem overfitu): GT 15 linii,
wykryte 17 (score >= 0.97), pokrycie GT = 15/15, każda linia w kontrakcie
(1,32,W) [0,1]; CRNN czyta dewarbowane linie (np. 'Sygnatura akt:
I 4Ca 123/24.'). Trwałe szczeble drabiny (lustrzane do toru D):
`tests/test_s_smoke.py` (mechanika), `tests/test_s_smoke_artifacts.py`
(artefakty + determinizm bajtowy), `tests/test_s_real_flow.py`
(realna strona + overfit.pt, skip bez artefaktów; raport + grafika:
`python -m tests.test_s_real_flow` → `runs/s_real_flow/`).

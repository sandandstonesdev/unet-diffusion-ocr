"""Testy toru S: renderer stron (S0), loss detektora (S1), splitter (S2),
dewarp (S3) — kontrakty docs/contracts.md sekcja 6.

Zero data/raw i zero checkpointów: strony renderowane z linii syntetycznych
PIL. Konwencja jak test_smoke: w pytest ciche asercje, czytelny raport
in/out w trybie `python -m tests.test_s`.

Test spójności rotacji (S0) to zaporowy test całego toru: maska GT jest
rysowana PO rotacji z jawnie transformowanych końców, a strona rotowana
przez F.grid_sample (odwrotna transformacja) — błąd znaku w macierzy
obrotu rozjeżdża maskę z atramentem i tu łapie go empirycznie, bez
analizy wzoru.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageFont

from data.renderer import BASELINE_IN_LINE, render_page

PARAMS = dict(page_h=768, page_w=576, margin=40, slot_min=40, slot_max=52,
              max_lines=16, rotation_deg=2.0)   # decyzje S (PROMPT 0): wiążące


def _p(verbose, *args):
    if verbose:
        print(*args)


def _load_font(size=22):
    """DejaVuSans z systemu albo z bundle matplotlib (jak test_smoke)."""
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        pass
    try:
        import matplotlib

        font = (Path(matplotlib.get_data_path()) / "fonts" / "ttf"
                / "DejaVuSans.ttf")
        return ImageFont.truetype(str(font), size)
    except Exception:
        return ImageFont.load_default()


SYNTH_TEXTS = ["Zażółć gęślą jaźń", "Sed ut perspiciatis", "Pchnąć w tę łódź jeża",
               "Strzeżona zagroda", "Mężył dżdżysty krzew"]


def _font_lines(n=14):
    """Pula linii tekstowych PIL -> (1,32,W) [0,1]."""
    pool = []
    for i in range(n):
        w = 180 + 24 * i
        im = Image.new("L", (w, 32), 255)
        ImageDraw.Draw(im).text((6, 2), SYNTH_TEXTS[i % len(SYNTH_TEXTS)],
                                fill=30, font=_load_font())
        pool.append(torch.from_numpy(
            np.asarray(im, dtype=np.float32) / 255.0).unsqueeze(0))
    return pool


def _bar_lines(n=8):
    """Linie-słupki: atrament w KAŻDEJ kolumnie, dół = wiersz BASELINE_IN_LINE.

    Do testu spójności rotacji strona-vs-maska: dół atramentu per kolumna
    musi wszędzie leżeć przy baseline_y z manifestu — błąd znaku w macierzy
    obrotu rozjeżdża je na brzegach strony (2·tan(2°)·250 px ≈ 17 px).
    """
    pool = []
    for i in range(n):
        w = 200 + 32 * i
        arr = np.full((32, w), 255, dtype=np.float32)
        arr[4:BASELINE_IN_LINE + 1, :] = 40.0        # dół słupka = baseline
        pool.append(torch.from_numpy(arr / 255.0).unsqueeze(0))
    return pool


# -- S0: renderer -----------------------------------------------------------

def test_render_page_shapes_and_ranges():
    d = render_page(_font_lines(), seed=42, page_idx=0, **PARAMS)
    assert d["page"].shape == (1, 768, 576)
    assert d["mask"].shape == (1, 768, 576)
    assert d["page"].dtype == torch.float32
    assert d["mask"].dtype == torch.float32
    assert 0.0 <= float(d["page"].min()) <= float(d["page"].max()) <= 1.0
    assert torch.all((d["mask"] == 0) | (d["mask"] == 1))   # maska binarna {0,1}
    assert 8 <= d["n_lines"] <= 16
    assert len(d["manifest"]) == d["n_lines"]
    assert -np.pi / 90 <= d["theta"] <= np.pi / 90          # ±2° w radianach
    for ent in d["manifest"]:
        assert len(ent["baselines"]) == 2 and len(ent["baseline_y"]) == 2
        assert len(ent["bbox"]) == 4 and isinstance(ent["truncated"], bool)
        assert ent["baselines"][0] < ent["baselines"][1]


def test_render_page_determinism():
    pool = _font_lines()
    a = render_page(pool, seed=42, page_idx=0, **PARAMS)
    b = render_page(pool, seed=42, page_idx=0, **PARAMS)
    assert torch.equal(a["page"], b["page"])               # bajtowo identyczne
    assert torch.equal(a["mask"], b["mask"])
    assert a["manifest"] == b["manifest"]
    assert a["theta"] == b["theta"]
    c = render_page(pool, seed=42, page_idx=1, **PARAMS)   # inny idx -> inna strona
    assert not torch.equal(a["page"], c["page"])
    assert a["manifest"] != c["manifest"]


def test_render_rotation_consistency():
    """Najważniejszy test S0: maska/manifest/atrament zgodne PO rotacji ±2°.

    (a) w kolumnach x_start i x_end maska ma atrament ≤2 px od baseline_y
        z manifestu (kontrakt z bramki S0),
    (b) na stronie z liniami-słupkami dół atramentu per kolumna leży ≤4 px
        od interpolowanego baseline_y — łapie błąd znaku w grid_sample.
    """
    d = render_page(_font_lines(), seed=42, page_idx=0, **PARAMS)
    mask = d["mask"][0]
    for ent in d["manifest"]:
        (x_start, x_end), (y_left, y_right) = ent["baselines"], ent["baseline_y"]
        for col, y_exp in ((x_start, y_left), (x_end, y_right)):
            ink_rows = torch.nonzero(mask[:, col] > 0).flatten()
            assert len(ink_rows) > 0, f"brak maski w kolumnie {col}"
            assert float((ink_rows - y_exp).abs().min()) <= 2.0

    bars = render_page(_bar_lines(), seed=7, page_idx=3, **PARAMS)
    page, mask = bars["page"][0], bars["mask"][0]
    worst = 0.0
    for ent in bars["manifest"]:
        (x_start, x_end), (y_left, y_right) = ent["baselines"], ent["baseline_y"]
        for col in range(x_start, x_end + 1, max(1, (x_end - x_start) // 25)):
            t = (col - x_start) / max(1, x_end - x_start)
            y_base = y_left + (y_right - y_left) * t
            ink_rows = torch.nonzero(page[:, col] < 0.5).flatten()
            ink_rows = ink_rows[(ink_rows - y_base >= -20)      # okno tej linii
                                & (ink_rows - y_base <= 3)]     # (słupki: brak
            assert len(ink_rows) > 0                            #  atramentu pod
            bottom = float(ink_rows.max())                      #  baseline'em)
            worst = max(worst, abs(bottom - y_base))
            assert abs(bottom - y_base) <= 4.0, \
                f"dół atramentu {bottom:.1f} vs baseline {y_base:.1f} " \
                f"w kolumnie {col} — błąd znaku w macierzy obrotu?"
    assert worst <= 4.0


# -- S1: loss detektora ------------------------------------------------------

def test_loss_detect_ideal_prediction():
    from train_detect import loss_detect

    mask = torch.zeros(2, 1, 32, 64)
    mask[..., 24:27, 4:50] = 1.0                     # ~2% pikseli = baseline
    logits = 12.0 * (2 * mask - 1)                   # idealna: pewna, zgodna
    loss = loss_detect(logits, mask)
    assert float(loss) < 0.05                        # idealna predykcja ~0


def test_loss_detect_empty_prediction():
    from train_detect import loss_detect

    mask = torch.zeros(1, 1, 32, 64)
    mask[..., 24:27, 4:50] = 1.0
    loss = loss_detect(torch.full((1, 1, 32, 64), -12.0), mask)
    assert float(loss) > 1.0                          # Dice karze pustkę


def test_loss_detect_shape_mismatch():
    from train_detect import loss_detect

    with pytest.raises(ValueError, match="kształty muszą być równe"):
        loss_detect(torch.zeros(1, 1, 32, 64), torch.zeros(1, 1, 32, 32))


def test_detect_proba_contract():
    from model.unet import UNet
    from train_detect import detect_proba

    torch.manual_seed(0)
    model = UNet(emb_dim=0)
    model.train()
    page = torch.rand(1, 64, 96)
    prob = detect_proba(model, page)
    assert prob.shape == (64, 96)                    # mapa p (H,W)
    assert 0.0 <= float(prob.min()) <= float(prob.max()) <= 1.0
    assert model.training                           # przywrócone po wywołaniu
    with pytest.raises(ValueError, match="3 osie"):
        detect_proba(model, torch.rand(1, 1, 64, 96))   # 4 osie -> ValueError


# -- S2: splitter -----------------------------------------------------------

def _tilted_page():
    """Strona uint8 z pochyloną kreską (mapa p z nią zgodna) + szum 10px."""
    h, w = 96, 160
    page = np.full((h, w), 255, dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)
    tan = np.tan(np.radians(1.8))
    for x in range(20, 130):                          # kreska: x 20..129
        yb = int(round(50 + tan * (x - 20)))
        for dy in (-1, 0, 1):
            page[yb + dy, x] = 30
            prob[yb + dy, x] = 0.9
    prob[10, 140:150] = 0.9                           # krótki szum (10px)
    return page, prob


def test_detect_lines_tilted_stroke():
    from pipeline.detect import detect_lines

    page, prob = _tilted_page()
    lines = detect_lines(prob, page, score_min=0.5, min_len_px=48)
    assert len(lines) == 1                            # szum odfiltrowany
    ln = lines[0]
    assert ln.image.dtype == np.uint8                 # SUROWY wycinek
    assert ln.baselines == (20, 129)                  # (x_start, x_end) strony
    assert ln.image.shape[1] == 129 - 20 + 1          # wycinek = pełna szerokość
    assert 0.0 <= ln.score <= 1.0 and ln.score > 0.5
    assert ln.truncated is False
    assert ln.bbox[2] >= 8                            # min wysokość pasma


def test_detect_lines_rejects_float_page():
    from pipeline.detect import detect_lines

    page, prob = _tilted_page()
    with pytest.raises(TypeError, match="uint8"):
        detect_lines(prob, page.astype(np.float32) / 255.0,
                     score_min=0.5, min_len_px=48)


# -- S3: dewarp --------------------------------------------------------------

def test_dewarp_contract():
    from pipeline.detect import DetectedLine
    from pipeline.dewarp import dewarp

    page, prob = _tilted_page()
    raw = np.full((20, 100), 255, dtype=np.uint8)
    raw[8:16, :] = 40
    line = DetectedLine(image=raw, bbox=(0, 0, 100, 20), baselines=(0, 100),
                        score=1.0, truncated=False)
    out = dewarp(line)
    assert out.shape[0] == 1 and out.shape[1] == 32          # (1, 32, W)
    assert out.dtype == torch.float32
    assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0


def test_dewarp_straightens_tilted_band():
    """Pochylony pas atramentu ~2.5° -> po dewarp std(dół atramentu) <= 2.5.

    Bez prostowania std = szerokość·tan(2.5°)/√12 ≈ 3.0 (W=240) — test
    odróżnia poprawny znak rotacji od błędnego (błąd znaku: std ~6).
    """
    from pipeline.detect import DetectedLine
    from pipeline.dewarp import dewarp

    w, h = 240, 80
    arr = np.full((h, w), 255, dtype=np.uint8)
    tan = np.tan(np.radians(2.5))
    for x in range(w):
        yb = int(round(40 + tan * x))
        arr[yb, x] = 40
    line = DetectedLine(image=arr, bbox=(0, 0, w, h), baselines=(0, w - 1),
                        score=1.0, truncated=False)
    out = dewarp(line)
    assert out.shape[0] == 1 and out.shape[1] == 32
    bottoms = []
    for x in range(out.shape[2]):                    # dół atramentu per kolumna
        col = out[0, :, x]
        dark = torch.nonzero(col < 0.7).flatten()
        if len(dark):
            bottoms.append(float(dark.max()))
    assert len(bottoms) > w // 2                     # atrament w większości kolumn
    assert float(np.std(bottoms)) <= 2.5             # wyprostowany pas


def test_dewarp_rejects_float_input():
    from pipeline.detect import DetectedLine
    from pipeline.dewarp import dewarp

    raw = np.full((20, 100), 255, dtype=np.float32)
    line = DetectedLine(image=raw, bbox=(0, 0, 100, 20), baselines=(0, 100),
                        score=1.0, truncated=False)
    with pytest.raises(TypeError, match="uint8"):
        dewarp(line)


# -- S2 -> S3: integracja renderera ze splitterem i dewarpem -----------------

def test_s2_s3_integration_renderer_to_line():
    """Strona z renderera -> idealna mapa p z GT -> detect_lines -> dewarp.

    Pełny tor S na syntetykach: każda linia GT ma dawać dokładnie jeden
    DetectedLine, a dewarp domyka kontrakt (1,32,W) [0,1].
    """
    from pipeline.detect import detect_lines
    from pipeline.dewarp import dewarp

    d = render_page(_font_lines(), seed=42, page_idx=0, **PARAMS)
    page8 = (d["page"][0].numpy() * 255).round().clip(0, 255).astype(np.uint8)
    prob = d["mask"][0].numpy()
    lines = detect_lines(prob, page8, score_min=0.5, min_len_px=48)
    assert len(lines) == d["n_lines"]
    for ln in lines:
        out = dewarp(ln)
        assert out.shape[0] == 1 and out.shape[1] == 32 and out.shape[2] >= 4
        assert out.dtype == torch.float32
        assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    _p(True, "=" * 64)
    _p(True, "TOR S — raport: renderer (S0)")
    _p(True, "=" * 64)
    d = render_page(_font_lines(), seed=42, page_idx=0, **PARAMS)
    _p(True, f"strona: {tuple(d['page'].shape)}  zakres="
              f"[{float(d['page'].min()):.2f}, {float(d['page'].max()):.2f}]")
    _p(True, f"maska: binarna={bool(((d['mask'] == 0) | (d['mask'] == 1)).all())}"
              f"  zajętość={float(d['mask'].mean()) * 100:.2f}%")
    _p(True, f"linie: {d['n_lines']}  theta={np.degrees(d['theta']):+.2f}°")
    _p(True, f"manifest[0]: baselines={d['manifest'][0]['baselines']}  "
             f"baseline_y={tuple(round(y, 1) for y in d['manifest'][0]['baseline_y'])}"
             f"  bbox={d['manifest'][0]['bbox']}")
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Realny flow toru S: prawdziwa strona z val + prawdziwy checkpoint.

Szczbel drabiny testowej toru S (lustrzane odbicie drabiny toru D):
- test_s                — kontrakty modułów (renderer, loss, splitter, dewarp),
- test_s_smoke          — mechanika, wszystko w pamięci, detektor po 1 kroku,
- test_s_smoke_artifacts — to samo + warstwa zapisu plików (PNG, sha256),
- test_s_real_flow (TUTAJ) — realne dane + realne wagi overfit.pt: "czy tor S
  działa end-to-end naprawdę"; wyłapuje klasy błędów niedostępne smoke'om
  (przebudowany ckpt po zmianie architektury, przypadkowe "ema"→"model",
  parametry postprocessu niezgodne z yaml, niedeterminizm realnej inferencji),
- make_s0_sheet / train_detect --overfit — bramki z decyzjami (docs/s_gate.md).

Dwa tryby, jeden kod (wzorzec _run z test_real_flow):
- python -m pytest tests/test_s_real_flow.py  -> TYLKO asercje, zero plików
  (CI bez śmieci),
- python -m tests.test_s_real_flow            -> raport liczbowy + grafika do
  runs/s_real_flow/ (gitignored): page.png, overlay.png, contact_sheet.png,
  summary.json z sha256 — dwa przebiegi dają identyczne hashe.

Kultura repo: realne zależności są bramkowane skipem — brak data/raw/val
albo checkpoints/detect/overfit.pt -> skip z powodem (pytest) /
sys.exit("[SKIP] ...") (__main__); na maszynie po bramce S1 test sam się
aktywuje.

Trzy pytania (1 strona val, CPU — sekundy):
- detector_covers_gt: każda linia GT z manifestu renderera ma wykrytą linię
  o pokryciu x >= 50% baseline'u (słaba, jednostronna asercja jakości:
  "detektor realnie działa", NIE próg decyzyjny; pełna ewaluacja bboxów
  czeka na anotacje ehri-pl-lines),
- dewarp_contract: KAŻDA wykryta linia -> (1,32,W) float32 [0,1],
- deterministic: ten sam ckpt + ta sama strona -> bajtowo identyczna lista
  DetectedLine (obrazy wycinków, bboxy, baselines, score, truncated).

Strona: VAL_SEED=1000 (stały seed bramki S1), page_idx=5 — deterministyczny
wybór POZA batchem overfitu (pierwsze 2 strony), więc wynik jest porównywalny
między commitami i maszynami; jak detekcja się cofnie po zmianie, wiadomo
której strony to dotyczy.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image, ImageDraw

from data.renderer import render_page
from model.unet import UNet
from pipeline.detect import detect_lines
from pipeline.dewarp import dewarp
from tests.test_s import _load_font

CFG_PATH = Path("configs/diffusion.yaml")
CFG = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
D = CFG["detect"]
VAL_DIR = Path(CFG["paths"]["raw_val"])
CKPT = Path("checkpoints/detect/overfit.pt")
PAGE_IDX = 5                 # poza batchem overfitu (pierwsze overfit.batch)
OUT_DIR = Path("runs/s_real_flow")
LABEL_W = 110                # kolumna etykiet w contact-sheetcie

_HAS_VAL = VAL_DIR.is_dir() and any(VAL_DIR.glob("*.png"))
requires_real = pytest.mark.skipif(
    not (_HAS_VAL and CKPT.is_file()),
    reason="brak data/raw/val/*.png albo checkpoints/detect/overfit.pt — "
           "test realnego flow wymaga danych val i artefaktów bramki S1 "
           "(python train_detect.py --overfit)")


def _render_params() -> dict:
    return {k: D[k] for k in ("page_h", "page_w", "margin", "slot_min",
                              "slot_max", "max_lines", "rotation_deg")}


def _detect(model, rendered):
    """Model + strona -> (lines, page8); postprocessing z configu."""
    from train_detect import detect_proba

    page = rendered["page"]
    page8 = (page[0].numpy() * 255).round().clip(0, 255).astype(np.uint8)
    prob = detect_proba(model, page)
    lines = detect_lines(prob, page8,
                         score_min=float(D["postprocess"]["score_min"]),
                         min_len_px=int(D["postprocess"]["min_len_px"]))
    return lines, page8


def _run():
    """JEDNO źródło prawdy: jeden przebieg flow -> (stats, rendered, lines, outs).

    Wszystkie liczby raportu i summary.json pochodzą stąd — testy asertują
    na stats, __main__ drukuje stats i przekazuje dane do zapisu.
    """
    from train_detect import VAL_SEED, _pick_pool

    pool, _source = _pick_pool(CFG, int(D["pool_limit"]))
    rendered = render_page(pool, seed=VAL_SEED, page_idx=PAGE_IDX,
                           **_render_params())

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    model = UNet(emb_dim=0)
    model.load_state_dict(ckpt["ema"])        # inferencja na EMA (sekcja 5a)
    lines, page8 = _detect(model, rendered)
    outs = [dewarp(ln) for ln in lines]

    # pokrycie GT: każda linia manifestu ma detekcję o x-overlap >= 50%
    matched = 0
    for ent in rendered["manifest"]:
        gx0, gx1 = ent["baselines"]
        gspan = max(1, gx1 - gx0)
        if any(min(ln.baselines[1], gx1) - max(ln.baselines[0], gx0)
               >= 0.5 * gspan for ln in lines):
            matched += 1

    # determinizm: ten sam ckpt + ta sama strona -> identyczna lista linii
    lines2, _ = _detect(model, rendered)
    det_same = (len(lines) == len(lines2) and all(
        a.bbox == b.bbox and a.baselines == b.baselines and a.truncated == b.truncated
        and float(a.score) == float(b.score)
        and np.array_equal(a.image, b.image)
        for a, b in zip(lines, lines2, strict=True)))

    stats = {
        "page_idx": PAGE_IDX, "val_seed": VAL_SEED,
        "ckpt": str(CKPT), "ckpt_step": int(ckpt["step"]),
        "ckpt_val_loss": float(ckpt["val_loss"]),
        "n_gt": rendered["n_lines"], "n_detected": len(lines),
        "matched": matched, "coverage": matched / max(1, rendered["n_lines"]),
        "scores_min": float(min(ln.score for ln in lines)),
        "dewarp_shapes": [list(o.shape) for o in outs],
        "dewarp_ok": all(o.shape[0] == 1 and o.shape[1] == 32 and o.shape[2] >= 4
                         and o.dtype == torch.float32
                         and 0.0 <= float(o.min()) <= float(o.max()) <= 1.0
                         for o in outs),
        "deterministic": bool(det_same),
        "manifest_lines": rendered["manifest"],
        "postprocess": dict(D["postprocess"]),
    }
    return stats, rendered, lines, outs


# --- zapis grafiki (tylko __main__; pytest nie woła nic stąd) --------------

def _save_png(arr: np.ndarray, path: Path) -> str:
    """uint8 (H,W) -> PNG; zwraca sha256 zapisanych bajtów."""
    Image.fromarray(arr, mode="L").save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _overlay(page8: np.ndarray, lines, path: Path) -> str:
    """Strona + wykryte baseline'y (baselines) na czerwono — czysty PIL."""
    red = page8.copy()
    green = page8.copy()
    blue = page8.copy()
    for ln in lines:
        x0, y, _, h = ln.bbox
        mid = y + h // 2                        # przybliżony przebieg baseline'u
        red[mid - 1:mid + 2, x0:ln.baselines[1] + 1] = \
            np.maximum(red[mid - 1:mid + 2, x0:ln.baselines[1] + 1], 200)
        g = green[mid - 1:mid + 2, x0:ln.baselines[1] + 1].astype(np.float32)
        green[mid - 1:mid + 2, x0:ln.baselines[1] + 1] = (g * 0.4).astype(np.uint8)
        b = blue[mid - 1:mid + 2, x0:ln.baselines[1] + 1].astype(np.float32)
        blue[mid - 1:mid + 2, x0:ln.baselines[1] + 1] = (b * 0.4).astype(np.uint8)
    Image.merge("RGB", (Image.fromarray(red), Image.fromarray(green),
                       Image.fromarray(blue))).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contact_sheet(outs, path: Path) -> str:
    """Czysty PIL: wiersz = etykieta + dewarpowana linia (32 px)."""
    row_h, pad = 32, 2
    w_max = max(o.shape[2] for o in outs)
    sheet = Image.new("L", (LABEL_W + w_max, (row_h + pad) * len(outs)), 255)
    draw = ImageDraw.Draw(sheet)
    font = _load_font(12)
    for i, o in enumerate(outs):
        y = i * (row_h + pad)
        draw.text((4, y + 9), f"line {i:02d} W={int(o.shape[2])}", fill=0,
                  font=font)
        arr = (o[0].numpy() * 255).round().clip(0, 255).astype(np.uint8)
        sheet.paste(Image.fromarray(arr, mode="L"), (LABEL_W, y))
    sheet.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_artifacts(stats, rendered, lines, outs) -> Path:
    """Grafika + manifest do runs/s_real_flow/; zwraca ścieżkę summary.json."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    page8 = (rendered["page"][0].numpy() * 255).round().clip(
        0, 255).astype(np.uint8)
    png = {"page.png": _save_png(page8, OUT_DIR / "page.png"),
           "overlay.png": _overlay(page8, lines, OUT_DIR / "overlay.png")}
    for i, o in enumerate(outs):
        name = f"line_{i:02d}.png"
        png[name] = _save_png(
            (o[0].numpy() * 255).round().clip(0, 255).astype(np.uint8),
            OUT_DIR / name)
    sheet_sha = _contact_sheet(outs, OUT_DIR / "contact_sheet.png")
    summary = {**stats, "dewarp_shapes": stats["dewarp_shapes"],
               "png": png, "contact_sheet": sheet_sha}
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


# --- pytest: trzy pytania, asercje na stats, zero plików -------------------

@pytest.fixture(scope="module")
def run():
    return _run()


@requires_real
def test_detector_covers_gt(run):
    stats = run[0]
    assert stats["coverage"] >= 0.8, (
        f"detektor pokrywa tylko {stats['matched']}/{stats['n_gt']} linii GT "
        f"(coverage={stats['coverage']:.2f}) — sprawdź wagi ema w ckpt "
        "(nie 'model'), sekcję detect w yaml, próg score_min")


@requires_real
def test_dewarp_contract(run):
    stats = run[0]
    assert stats["n_detected"] > 0
    assert len(stats["dewarp_shapes"]) == stats["n_detected"]
    assert stats["dewarp_ok"]                    # każda linia -> (1,32,W) [0,1]


@requires_real
def test_deterministic(run):
    assert run[0]["deterministic"]               # ta sama strona + ckpt


if __name__ == "__main__":
    # tryb konsolowy: raport liczbowy + grafika do runs/s_real_flow/
    import sys

    sys.stdout.reconfigure(encoding="utf-8")    # polskie znaki na Windows
    if not (_HAS_VAL and CKPT.is_file()):
        sys.exit("[SKIP] brak data/raw/val/*.png albo " + str(CKPT)
                 + " — najpierw bramka S1: python train_detect.py --overfit")
    stats, rendered, lines, outs = _run()

    print(f"strona: val seed={stats['val_seed']} idx={stats['page_idx']}  "
          f"(checkpoint: {stats['ckpt']}, krok {stats['ckpt_step']}, "
          f"val(EMA)={stats['ckpt_val_loss']:.4f})")
    print(f"postprocessing: {stats['postprocess']}")
    print(f"GT: {stats['n_gt']} linii  wykryte: {stats['n_detected']}  "
          f"pokryte >=50%: {stats['matched']}  "
          f"coverage={stats['coverage']:.2f}  "
          f"score min={stats['scores_min']:.2f}")
    print(f"dewarp: {len(outs)} linii w kontrakcie (1,32,W) [0,1] = "
          f"{stats['dewarp_ok']}")
    print(f"determinizm (ta sama strona + ckpt): {stats['deterministic']}")
    if stats["coverage"] >= 0.8 and stats["dewarp_ok"]:
        print("OK — detektor znajduje linie GT, dewarp domyka kontrakt")
    else:
        print("UWAGA — tor S nie spełnia słabych asercji; to nie bramka "
              "decyzyjna, ale sygnał że coś w ckpt/postprocessie się psuje")

    summary_path = _save_artifacts(stats, rendered, lines, outs)
    print(f"grafika: runs/s_real_flow/ (page.png, overlay.png, "
          f"contact_sheet.png, line_*.png) + {summary_path.name} z sha256")

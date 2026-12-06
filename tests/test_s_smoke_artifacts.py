"""Smoke toru S z artefaktami: mechanika test_s_smoke + pliki do przejrzenia.

Dwa tryby, jeden kod (wzorzec test_smoke_artifacts — oś sterowania to out_dir):
- python -m tests.test_s_smoke_artifacts            -> runs/s_smoke_flow/ (gitignored)
- python -m pytest tests/test_s_smoke_artifacts.py  -> tmp_path (repo czyste)

Ten sam duch co test_s_smoke: zero data/raw, zero checkpoints/, detektor po
JEDNYM kroku w locie, determinizm seedem; splitter działa na idealnej mapie p
z maski GT (model po 1 kroku to szum — mechanika, nie jakość). Różnica:
każdy etap zapisuje PNG + summary.json z sha256, więc:

- determinizm testujemy BAJTOWO na plikach (dwa pełne przebiegi -> te same
  hashe — mocniejsze niż torch.equal, łapie niedeterminizm w drodze
  tensor -> PNG),
- asercje dotykają dysku: PNG-e mają dokładnie (W, H) strony, dewarbowane
  linie dokładnie (W_i, 32) — kontrakt H=32 na poziomie plików,
- overlay: strona grayscale + maska GT na czerwono (czysty PIL) — baselines
  muszą przecinać środki linii na pochylonej stronie (ocena wzrokiem).

OCR opcjonalny (jak test_smoke [6]): czyta pierwsze 2 linie po dewarpie —
bez asercji na treść. To NIE jest bramka (PROTOCOL/RESULT zostają
w docs/s_gate.md; decyzje na manifestach bramek, nie tutaj).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from data.renderer import render_page
from model.unet import UNet
from pipeline.detect import detect_lines
from pipeline.dewarp import dewarp
from tests.test_s import PARAMS, _font_lines, _load_font

PAGE_H, PAGE_W = PARAMS["page_h"], PARAMS["page_w"]
LABEL_W = 110        # kolumna etykiet w contact-sheetcie


def _save_png(arr: np.ndarray, path: Path) -> str:
    """uint8 (H,W) -> PNG; zwraca sha256 zapisanych bajtów."""
    Image.fromarray(arr, mode="L").save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _overlay_png(page8: np.ndarray, mask8: np.ndarray, path: Path) -> str:
    """Strona grayscale + maska GT na czerwono (czysty PIL); sha256."""
    red = page8.copy()
    green = page8.copy()
    blue = page8.copy()
    m = mask8 > 0
    red[m] = np.maximum(red[m], 200)
    green[m] = (green[m].astype(np.float32) * 0.4).astype(np.uint8)
    blue[m] = (blue[m].astype(np.float32) * 0.4).astype(np.uint8)
    Image.merge("RGB", (Image.fromarray(red), Image.fromarray(green),
                       Image.fromarray(blue))).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contact_sheet(rows, path: Path) -> None:
    """Arkusz czystym PIL-em: wiersz = etykieta + dewarpowana linia (H=32)."""
    row_h, pad = 32, 2
    w_max = max(x.shape[-1] for _, x in rows)
    sheet = Image.new("L", (LABEL_W + w_max, (row_h + pad) * len(rows)), 255)
    draw = ImageDraw.Draw(sheet)
    font = _load_font(12)
    for r, (label, x) in enumerate(rows):
        y = r * (row_h + pad)
        draw.text((4, y + 9), label, fill=0, font=font)
        arr = (x[0] * 255).round().clamp(0, 255).byte().numpy()
        sheet.paste(Image.fromarray(arr, mode="L"), (LABEL_W, y))
    sheet.save(path)


def _flow(out_dir: Path, verbose: bool) -> dict:
    """Jeden pełny przebieg toru S z zapisem artefaktów; zwraca summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = render_page(_font_lines(), seed=42, page_idx=0, **PARAMS)
    page, mask = rendered["page"], rendered["mask"]
    page8 = (page[0].numpy() * 255).round().clip(0, 255).astype(np.uint8)
    mask8 = (mask[0].numpy() * 255).astype(np.uint8)

    # 1 krok treningu w locie (mechanika; splitter niżej na idealnej p z GT)
    torch.manual_seed(42)
    from train_detect import detect_proba, loss_detect

    model = UNet(emb_dim=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = loss_detect(model(page.unsqueeze(0)), mask.unsqueeze(0))
    opt.zero_grad()
    loss.backward()
    opt.step()
    loss_val = float(loss.detach())
    _p = print if verbose else (lambda *a: None)
    _p(f"[1] 1 krok treningu detektora: loss={loss_val:.4f} (mechanika)")
    prob = detect_proba(model, page)                    # (H,W) — model po 1 kroku
    prob8 = (prob.numpy() * 255).round().clip(0, 255).astype(np.uint8)

    lines = detect_lines(mask[0].numpy(), page8, score_min=0.5, min_len_px=48)
    outs = [dewarp(ln) for ln in lines]
    _p(f"[2] splitter (idealna p z GT): {len(lines)} linii -> dewarp -> "
       f"{len(outs)}x (1,32,W) [0,1], W={[int(o.shape[2]) for o in outs]}")

    # artefakty: PNG-i + sha256 (manifest jako źródło prawdy, nie obrazki)
    sha = {"page.png": _save_png(page8, out_dir / "page.png"),
           "mask.png": _save_png(mask8, out_dir / "mask.png"),
           "prob_model.png": _save_png(prob8, out_dir / "prob_model.png"),
           "overlay.png": _overlay_png(page8, mask8, out_dir / "overlay.png")}
    rows, widths = [], {}
    for i, out in enumerate(outs):
        name = f"line_{i:02d}.png"
        sha[name] = _save_png(
            (out[0].numpy() * 255).round().clip(0, 255).astype(np.uint8),
            out_dir / name)
        widths[name] = int(out.shape[2])
        rows.append((f"line {i:02d} W={int(out.shape[2])}", out))
    _contact_sheet(rows, out_dir / "contact_sheet.png")
    sha["contact_sheet.png"] = hashlib.sha256(
        (out_dir / "contact_sheet.png").read_bytes()).hexdigest()

    # OCR (opcjonalnie, bez asercji na treść): 2 pierwsze linie po dewarpie
    ocr = {"available": False}
    crnn_ckpt = (Path(__file__).resolve().parents[2] / "crnn-ocr"
                 / "checkpoints" / "best.pt")
    if crnn_ckpt.is_file():
        from pipeline.ocr_bridge import OCRReader

        reader = OCRReader(device="cpu")
        ocr = {"available": True,
               "texts": [reader.read(outs[i]) for i in range(min(2, len(outs)))]}
        _p(f"[3] OCR: {ocr['texts']!r} (linia syntetyczna — ocena wzrokiem)")
    else:
        _p("[3] OCR: pomijam — brak ../crnn-ocr/checkpoints/best.pt")

    summary = {"mode": "s-artifacts-smoke", "seed": 42, "page_idx": 0,
               "n_lines": rendered["n_lines"],
               "theta_deg": round(float(np.degrees(rendered["theta"])), 4),
               "n_detected": len(lines), "train_steps": 1, "loss": loss_val,
               "dewarp_shapes": [list(o.shape) for o in outs],
               "line_widths": widths,
               "manifest_lines": rendered["manifest"],
               "sha256": sha, "ocr": ocr}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def test_s_smoke_artifacts(tmp_path):
    # dwa PEŁNE przebiegi: determinizm testowany bajtowo na plikach
    s1 = _flow(tmp_path / "run1", verbose=False)
    s2 = _flow(tmp_path / "run2", verbose=False)
    assert s1["sha256"] == s2["sha256"]                 # te same PNG-i bajtowo

    out = tmp_path / "run1"
    names = (["page.png", "mask.png", "prob_model.png", "overlay.png",
              "contact_sheet.png", "summary.json"]
             + [f"line_{i:02d}.png" for i in range(s1["n_detected"])])
    for name in names:                                  # pliki istnieją, niepuste
        p = out / name
        assert p.is_file() and p.stat().st_size > 0

    # kontrakt zapisu: strona/maska/prob = dokładnie (W, H) strony
    for name in ("page.png", "mask.png", "prob_model.png", "overlay.png"):
        with Image.open(out / name) as im:
            assert im.size == (PAGE_W, PAGE_H)

    # kontrakt H=32 na plikach: dewarbowane linie mają dokładnie (W_i, 32)
    for i, shape in enumerate(s1["dewarp_shapes"]):
        assert shape[0] == 1 and shape[1] == 32 and shape[2] >= 4
        with Image.open(out / f"line_{i:02d}.png") as im:
            assert im.size == (shape[2], 32)

    # roundtrip kodowania: plik == zakodowany tensor ([0,1] -> uint8)
    rendered = render_page(_font_lines(), seed=42, page_idx=0, **PARAMS)
    expected = (rendered["page"][0].numpy() * 255).round().clip(
        0, 255).astype(np.uint8)
    with Image.open(out / "page.png") as im:
        np.testing.assert_array_equal(np.asarray(im), expected)

    # summary da się odczytać, a sha w nim zgadzają się z bajtami na dysku
    loaded = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert loaded["sha256"] == s1["sha256"]
    assert loaded["n_detected"] == loaded["n_lines"]    # idealna p -> 1:1 z GT
    for name, digest in s1["sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    # OCR opcjonalny — bez asercji na treść


if __name__ == "__main__":
    # tryb konsolowy: raport + grafika do runs/s_smoke_flow/
    import sys

    sys.stdout.reconfigure(encoding="utf-8")   # polskie znaki na Windows
    out_dir = Path("runs/s_smoke_flow")
    summary = _flow(out_dir, verbose=True)
    print(f"\nartefakty: {out_dir}/ (page.png, mask.png, prob_model.png, "
          "overlay.png, line_*.png, contact_sheet.png, summary.json)")
    if summary["ocr"]["available"]:
        print(f"OCR: {summary['ocr']['texts']!r}")
    print("OK — smoke toru S z artefaktami przeszedł; obejrzyj overlay.png "
          "(baseline'y na środkach linii) i contact_sheet.png")

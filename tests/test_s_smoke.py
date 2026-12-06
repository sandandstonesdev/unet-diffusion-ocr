"""Smoke test toru S: cały flow detekcji na syntetycznej stronie, krok po kroku.

Uruchomienie: python -m tests.test_s_smoke     (czytelny wydruk in/out etapów)
          albo: python -m pytest tests/        (ten sam kod jako cicha bramka)

Zero zależności od data/raw i od checkpoints/ — strona syntetyczna z linii
PIL (data/renderer.py), detektor trenowany w locie na JEDNYM kroku (jak
test_smoke dla toru D). MECHANIKA, nie jakość: jakość mierzy bramka S1
(train_detect.py --overfit) i realny flow (tests/test_s_real_flow.py).

Ten plik rośnie razem z torem S (konwencja test_smoke): S0 renderer,
S1 detektor + loss, S2 splitter, S3 dewarp; po dewarpie opcjonalny OCR
z crnn-ocr — bez asercji na treść.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from data.renderer import render_page
from model.unet import UNet
from pipeline.detect import detect_lines
from pipeline.dewarp import dewarp
from tests.test_s import PARAMS, _font_lines


def _p(verbose, *args):
    if verbose:
        print(*args)


def _flow(verbose):
    stats = {}
    _p(verbose, "=" * 64)
    _p(verbose, "SMOKE FLOW TORU S: strona -> trening -> mapa p -> linie -> dewarp")
    _p(verbose, "=" * 64)

    # -- 1. renderer (S0): strona + maska GT + manifest ----------------------
    rendered = render_page(_font_lines(), seed=42, page_idx=0, **PARAMS)
    page, mask = rendered["page"], rendered["mask"]
    _p(verbose, "")
    _p(verbose, "[1] renderer: strona syntetyczna z linii PIL (S0)")
    _p(verbose, "    in:  14 linii (1,32,W) [0,1], seed=42, page_idx=0")
    _p(verbose, f"    out: strona={tuple(page.shape)}  "
                f"zakres=[{float(page.min()):.2f}, {float(page.max()):.2f}]  "
                f"theta={np.degrees(rendered['theta']):+.2f}°")
    _p(verbose, f"    maska binarna={bool(((mask == 0) | (mask == 1)).all())}"
                f"  zajętość={float(mask.mean()) * 100:.2f}%  "
                f"manifest: {rendered['n_lines']} linii")
    stats["page_shape"] = tuple(page.shape)
    stats["page_min"], stats["page_max"] = float(page.min()), float(page.max())
    stats["mask_binary"] = bool(((mask == 0) | (mask == 1)).all())
    stats["mask_occupancy"] = float(mask.mean())
    stats["n_lines"] = rendered["n_lines"]

    # -- 2. 1 krok treningu detektora (BCE+Dice na masce GT) ----------------
    torch.manual_seed(42)               # determinizm kroku (wagi + strona)
    model = UNet(emb_dim=0)             # tor detektora: bez emb (sekcja 5a)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    from train_detect import loss_detect

    logits = model(page.unsqueeze(0))                 # (1,1,768,576)
    loss = loss_detect(logits, mask.unsqueeze(0))     # BCE + Dice per-sample
    opt.zero_grad()
    loss.backward()
    grad = sum(p.grad.abs().sum().item()
               for p in model.parameters() if p.grad is not None)
    loss_val = float(loss.detach())
    opt.step()
    n_params = sum(p.numel() for p in model.parameters())
    _p(verbose, "")
    _p(verbose, "[2] 1 krok treningu detektora: UNet(emb_dim=0), BCE+Dice")
    _p(verbose, f"    out: loss={loss_val:.4f}  |∇|={grad:.1f}  "
                f"parametry={n_params / 1e6:.2f}M  "
                "(loss finite, gradienty niezerowe = mechanika działa)")
    stats["loss"] = loss_val
    stats["grad"] = grad
    stats["n_params"] = n_params

    # -- 3. detect_proba: strona -> mapa p (model po 1 kroku) ----------------
    from train_detect import detect_proba

    prob = detect_proba(model, page)                  # (768,576) [0,1]
    _p(verbose, "")
    _p(verbose, "[3] detect_proba: strona (1,H,W) [0,1] -> mapa p (H,W)")
    _p(verbose, f"    out: kształt={tuple(prob.shape)}  "
                f"zakres=[{float(prob.min()):.3f}, {float(prob.max()):.3f}]  "
                f"śr={float(prob.mean()):.3f} (szum — model po 1 kroku)")
    stats["prob_shape"] = tuple(prob.shape)
    stats["prob_min"], stats["prob_max"] = float(prob.min()), float(prob.max())

    # -- 4. splitter (S2): idealna mapa p z GT -> DetectedLine ---------------
    page8 = (page[0].numpy() * 255).round().clip(0, 255).astype(np.uint8)
    lines = detect_lines(mask[0].numpy(), page8, score_min=0.5, min_len_px=48)
    _p(verbose, "")
    _p(verbose, "[4] detect_lines: threshold -> komponenty -> pasmo -> wycinek")
    _p(verbose, f"    out: {len(lines)} linii (GT: {rendered['n_lines']})  "
                f"pierwsza: bbox={lines[0].bbox}  "
                f"baselines={lines[0].baselines}  "
                f"score={lines[0].score:.2f}  dtype={lines[0].image.dtype}")
    stats["n_detected"] = len(lines)
    stats["first_bbox"] = lines[0].bbox
    stats["first_dtype"] = str(lines[0].image.dtype)

    # -- 5. dewarp (S3): DetectedLine -> (1,32,W) [0,1] ---------------------
    out = dewarp(lines[0])
    out_again = dewarp(lines[0])
    _p(verbose, "")
    _p(verbose, "[5] dewarp: surowy wycinek uint8 -> linia (1,32,W) [0,1]")
    _p(verbose, f"    out: kształt={tuple(out.shape)}  "
                f"zakres=[{float(out.min()):.2f}, {float(out.max()):.2f}]  "
                f"powtarzalny={bool(torch.equal(out, out_again))}")
    stats["dewarp_shape"] = tuple(out.shape)
    stats["dewarp_min"], stats["dewarp_max"] = float(out.min()), float(out.max())
    stats["dewarp_deterministic"] = bool(torch.equal(out, out_again))

    # -- 6. OCR (opcjonalnie, jak [7] w test_smoke): CRNN czyta linię --------
    crnn_ckpt = (Path(__file__).resolve().parents[2] / "crnn-ocr"
                 / "checkpoints" / "best.pt")
    if crnn_ckpt.is_file():
        from pipeline.ocr_bridge import OCRReader

        text = OCRReader(device="cpu").read(out)
        stats["ocr_available"] = True
        stats["ocr_text"] = text
        _p(verbose, "")
        _p(verbose, "[6] OCR (D3): CRNN z ../crnn-ocr czyta wynik dewarpu")
        _p(verbose, f"    out: {text!r} (linia syntetyczna — ocena wzrokiem)")
    else:
        stats["ocr_available"] = False
        _p(verbose, "")
        _p(verbose, "[6] OCR: pomijam — brak ../crnn-ocr/checkpoints/best.pt")

    _p(verbose, "")
    return stats


def test_s_flow_smoke():
    stats = _flow(verbose=False)
    # kontrakty etapów (docs/contracts.md sekcja 6 + decyzje S)
    assert stats["page_shape"] == (1, 768, 576)
    assert 0.0 <= stats["page_min"] <= stats["page_max"] <= 1.0
    assert stats["mask_binary"]                       # maska binarna {0,1}
    assert 0.005 < stats["mask_occupancy"] < 0.05     # ~1-2% pikseli = baseline
    assert 8 <= stats["n_lines"] <= 16
    assert np.isfinite(stats["loss"]) and stats["loss"] > 0
    assert stats["grad"] > 0
    assert stats["n_params"] < 5_000_000              # celowo mały model
    assert stats["prob_shape"] == (768, 576)
    assert 0.0 <= stats["prob_min"] <= stats["prob_max"] <= 1.0
    assert stats["n_detected"] == stats["n_lines"]    # idealna p -> 1:1 z GT
    assert stats["first_dtype"] == "uint8"           # SUROWY wycinek
    assert stats["dewarp_shape"][0] == 1 and stats["dewarp_shape"][1] == 32
    assert stats["dewarp_shape"][2] >= 4
    assert 0.0 <= stats["dewarp_min"] <= stats["dewarp_max"] <= 1.0
    assert stats["dewarp_deterministic"]              # dewarp bez rng
    # OCR opcjonalny — smoke zielony też bez crnn-ocr


if __name__ == "__main__":
    # polskie znaki na konsoli Windows (cp1252) — tylko tryb samodzielny,
    # pytest nie drukuje nic (verbose=False), jak w test_smoke
    sys.stdout.reconfigure(encoding="utf-8")
    _flow(verbose=True)
    print("OK — smoke flow toru S przeszedł")

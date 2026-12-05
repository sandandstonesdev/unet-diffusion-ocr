"""Smoke test: cały flow na syntetycznej linii, krok po kroku, z in/out.

Uruchomienie: python -m tests.test_smoke    (czytelny wydruk in/out każdego etapu)
          albo: python -m pytest tests/     (ten sam kod jako cicha bramka)

Zero zależności od data/raw i od checkpoints/ — linia syntetyczna PIL-em,
model trenowany w locie na JEDNYM kroku. MECHANIKA, nie jakość: jakość
mierzą bramki (train_unet.py --overfit, make_d2_sheet.py, evaluate.py).
Ten plik rośnie razem z pipeline: D0 wpięło degrade_g (sekcja 4), D1 prawdziwy
model (sekcja 5), D2 restore (sekcja 6), D3 opcjonalny OCR (sekcja 7 — bez
../crnn-ocr po prostu się pomija); po S2 dojdzie dewarp.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from configs.schedule import cosine_schedule, q_sample, t_frac_to_idx
from data.degrade import degrade_g
from model.time_embed import SinEmb
from model.unet import UNet
from pipeline.restore import Restorer

T = 300


def _p(verbose, *args):
    if verbose:
        print(*args)


def _load_font(size=22):
    """DejaVuSans z systemu albo z bundle matplotlib (Windows nie ma go
    w katalogu fontów systemowych); w ostateczności default PIL."""
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        pass
    try:
        import matplotlib

        font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        return ImageFont.truetype(str(font), size)
    except Exception:
        return ImageFont.load_default()


def _synth_line(text, w=256, h=32):
    """Linia syntetyczna PIL-em -> (1, 1, 32, W) float32 [0,1] (jak notebooki)."""
    font = _load_font(22)
    im = Image.new("L", (w, h), 255)
    ImageDraw.Draw(im).text((6, 2), text, fill=30, font=font)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


def _flow(verbose):
    stats = {}
    _p(verbose, "=" * 64)
    _p(verbose, "SMOKE FLOW: harmonogram -> linia -> G -> 1 krok treningu "
                "-> restore -> (OCR)")
    _p(verbose, "=" * 64)

    # -- 1. harmonogram ------------------------------------------------------
    sched = cosine_schedule(T)
    acp = torch.as_tensor(sched["alphas_cumprod"], dtype=torch.float32)
    _p(verbose, "")
    _p(verbose, "[1] harmonogram: cosine_schedule(300)")
    _p(verbose, f"    ᾱ[0.0]={float(acp[0]):.4f}  "
                f"ᾱ[0.5]={float(acp[t_frac_to_idx(0.5)]):.4f}  "
                f"ᾱ[1.0]={float(acp[-1]):.5f}")
    stats["abar_first"] = float(acp[0])
    stats["abar_last"] = float(acp[-1])

    # -- 2. linia wejściowa (format loadera: [0,1]) --------------------------
    batch = torch.cat([_synth_line("Zażółć gęślą jaźń"),
                       _synth_line("Strzeżona zagroda")])    # (2, 1, 32, W)
    _p(verbose, "")
    _p(verbose, "[2] linie wejściowe (jak z line_dataset: [0,1])")
    _p(verbose, f"    in:  kształt={tuple(batch.shape)}  "
                f"zakres=[{float(batch.min()):.2f}, {float(batch.max()):.2f}]")
    stats["x_shape"] = tuple(batch.shape)
    stats["x_min"], stats["x_max"] = float(batch.min()), float(batch.max())

    # -- 3. wnętrze dyfuzora ([-1,1]) ----------------------------------------
    x0 = 2 * batch - 1
    _p(verbose, "")
    _p(verbose, "[3] konwersja do wnętrza dyfuzora: x0 = 2x - 1")
    _p(verbose, f"    in:  zakres=[{float(x0.min()):.2f}, {float(x0.max()):.2f}]")

    # -- 4. degradacja G (degrade_g z data/degrade.py; ε z zewnątrz) --------
    g = torch.Generator().manual_seed(42)
    t_idx = torch.tensor([t_frac_to_idx(0.5), t_frac_to_idx(0.35)])
    eps = torch.randn(x0.shape, generator=g)          # cel ε-prediction w [5]
    xt = q_sample(x0, t_idx, eps, acp)                # para treningowa (x_t, ε)
    deg = degrade_g(batch, t_frac=torch.tensor([0.5, 0.35]),
                    schedule=sched, noise=eps)
    assert torch.allclose(deg, ((xt + 1) / 2).clamp(0, 1))  # moduł == ręczna matematyka
    _p(verbose, "")
    _p(verbose, "[4] degradacja G: degrade_g(batch, t=[0.5, 0.35], noise=ε)")
    _p(verbose, f"    out: kształt={tuple(deg.shape)}  "
                f"zakres=[{float(deg.min()):.2f}, {float(deg.max()):.2f}]"
                "  (clamp na brzegu)")
    stats["deg_shape"] = tuple(deg.shape)
    stats["deg_min"], stats["deg_max"] = float(deg.min()), float(deg.max())

    # -- 5. 1 krok treningu (ε-prediction, prawdziwy UNet z D1) --------------
    torch.manual_seed(42)         # determinizm całego kroku (wagi modelu + eps)
    model = UNet()                # base 32, 3 piętra — jak w configs/contracts
    sin_emb = SinEmb()
    params = [*model.parameters(), *sin_emb.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-3)
    pred = model(xt, sin_emb(t_idx.float() / (T - 1)))    # t jako UŁAMEK do modelu
    loss = F.mse_loss(pred, eps)                          # ε̂ vs ε (nie vs x_t!)
    opt.zero_grad()
    loss.backward()
    grad = sum(p.grad.abs().sum().item() for p in params if p.grad is not None)
    loss_val = float(loss.detach())
    opt.step()
    n_params = sum(p.numel() for p in params)
    _p(verbose, "")
    _p(verbose, "[5] 1 krok treningu: UNet+SinEmb, MSE(ε̂, ε) + backward + step")
    _p(verbose, f"    out: loss={loss_val:.4f}  |∇|={grad:.1f}  "
                f"parametry={n_params / 1e6:.2f}M  "
                "(loss finite, gradienty niezerowe = mechanika działa)")
    stats["loss"] = loss_val
    stats["grad"] = grad

    # -- 6. restore (D2): SDEdit na mini-checkpoincie ------------------------
    # ckpt budowany z modelu po JEDNYM kroku: restore ma tu pokazać mechanikę
    # (brama skip, przelotowość, determinizm), nie jakość
    ckpt = {"model": model.state_dict(),
            "ema": {k: v.detach().clone() for k, v in model.state_dict().items()},
            "sin_emb": sin_emb.state_dict(), "step": 1, "val_loss": loss_val,
            "config": {"T": T, "s": 0.008, "beta_max": 0.999}}
    restorer = Restorer(ckpt, ddim_steps=5, seed=42, device="cpu")
    line = deg[0]                                    # (1, 32, W) [0,1] z [4]
    out_skip = restorer.restore(line, None)          # brama: t0=None -> skip
    out_res = restorer.restore(line, 0.5, seed=42, line_id="smoke")
    out_again = restorer.restore(line, 0.5, seed=42, line_id="smoke")
    stats["restore_skip_identical"] = bool(torch.equal(out_skip, line))
    stats["restore_shape"] = tuple(out_res.shape)
    stats["restore_min"] = float(out_res.min())
    stats["restore_max"] = float(out_res.max())
    stats["restore_deterministic"] = bool(torch.equal(out_res, out_again))
    _p(verbose, "")
    _p(verbose, "[6] restore (D2): mini-ckpt z modelu po 1 kroku, t0=0.5")
    _p(verbose, f"    skip (t0=None): przelot identyczny = "
                f"{stats['restore_skip_identical']}")
    _p(verbose, f"    out: kształt={stats['restore_shape']}  "
                f"zakres=[{stats['restore_min']:.2f}, {stats['restore_max']:.2f}]  "
                f"powtarzalny (ten sam seed) = {stats['restore_deterministic']}")

    # -- 7. OCR (D3, opcjonalnie): ten sam CRNN co w produkcji --------------
    crnn_ckpt = (Path(__file__).resolve().parents[2] / "crnn-ocr"
                 / "checkpoints" / "best.pt")
    if crnn_ckpt.is_file():
        from pipeline.ocr_bridge import OCRReader

        text = OCRReader(device="cpu").read(out_res)
        stats["ocr_available"] = True
        stats["ocr_text"] = text
        _p(verbose, "")
        _p(verbose, "[7] OCR (D3): CRNN z ../crnn-ocr czyta wynik restore")
        _p(verbose, f"    out: {text!r}")
        _p(verbose, "    (tekst bez sensu = model po 1 kroku treningu; "
                    "chodzi o mechanikę mostka, nie jakość)")
    else:
        stats["ocr_available"] = False
        _p(verbose, "")
        _p(verbose, "[7] OCR (D3): pomijam — brak ../crnn-ocr/checkpoints/best.pt")

    _p(verbose, "")
    return stats


def test_flow_smoke():
    stats = _flow(verbose=False)
    # kontrakty etapów (docs/contracts.md: sekcje 1-3 + 5/5a)
    assert stats["x_shape"] == (2, 1, 32, 256)
    assert 0.0 <= stats["x_min"] <= stats["x_max"] <= 1.0
    assert stats["abar_first"] > 0.99 and stats["abar_last"] < 0.01
    assert stats["deg_shape"] == stats["x_shape"]           # W niezmienna
    assert 0.0 <= stats["deg_min"] <= stats["deg_max"] <= 1.0
    assert np.isfinite(stats["loss"]) and stats["loss"] > 0
    assert stats["grad"] > 0
    # D2: mechanika restore (jakość to bramki make_d2_sheet / evaluate)
    assert stats["restore_skip_identical"]                 # brama skip
    assert stats["restore_shape"] == (1, 32, 256)          # przelotowość
    assert 0.0 <= stats["restore_min"] <= stats["restore_max"] <= 1.0
    assert stats["restore_deterministic"]                  # seed per line_id
    # D3: OCR jest opcjonalny — smoke zielony też bez crnn-ocr


if __name__ == "__main__":
    # polskie znaki i ᾱ w printach na konsoli Windows (cp1252) — jak w
    # train_unet.py / make_d0_grid.py; tylko w trybie samodzielnym, pytest
    # nie drukuje nic (verbose=False), więc go nie dotyczy.
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    _flow(verbose=True)
    print("OK — smoke flow przeszedł")

"""Smoke z artefaktami: mechanika test_smoke + pliki do przejrzenia okiem.

Dwa tryby, jeden kod (jak verbose w test_smoke — tu oś sterowania to out_dir):
- python -m tests.test_smoke_artifacts            -> runs/smoke_flow/ (gitignored)
- python -m pytest tests/test_smoke_artifacts.py  -> tmp_path (repo czyste)

Ten sam duch co test_smoke: zero data/raw, zero checkpoints/, model po
JEDNYM kroku w locie, ckpt z pamięci (bez torch.save), determinizm seedem.
Różnica: każdy etap zapisuje PNG + summary.json z sha256, więc:
- determinizm testujemy BAJTOWO na plikach (dwa pełne przebiegi -> te same
  hashe — mocniejsze niż torch.equal, łapie niedeterminizm w drodze
  tensor -> PNG),
- asercje dotykają dysku: PNG ma dokładnie H=32 i tę samą W, roundtrip
  [0,1] -> uint8 -> plik zgadza się co do bajtu z zakodowanym tensorem.

OCR opcjonalny (jak sekcja [7] w test_smoke): czyta linię czystą, zdegradowaną
i po restore per t0 — mini-triada czysta/zdegr/restaurowana bez odpalania
evaluate.py; bez asercji na treść (model po 1 kroku czyta bełkot, i tak ma być).

To NIE jest bramka: nie podejmuje decyzji, nie ma PROTOCOL/RESULT; bramki
(make_d2_sheet.py, evaluate.py) zostają jedynym źródłem manifestów decyzyjnych.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from configs.schedule import cosine_schedule, q_sample, t_frac_to_idx
from data.degrade import degrade_g
from model.time_embed import SinEmb
from model.unet import UNet
from pipeline.restore import Restorer
from tests.test_smoke import _load_font, _synth_line

T = 300
W = 256                    # szerokość linii syntetycznej (przelotowa wszędzie)
T_DEGR = 0.5               # poziom degradacji G linii wejściowej
T0_GRID = [0.2, 0.5]       # siatka restore (krótsza niż w bramce D2 — szybciej)
LINE_TEXT = "Zażółć gęślą jaźń"


def _p(verbose, *args):
    if verbose:
        print(*args)


def _save_png(x: torch.Tensor, path: Path) -> str:
    """(1,32,W) [0,1] -> PNG uint8; zwraca sha256 zapisanych bajtów."""
    arr = (x[0] * 255).round().clamp(0, 255).byte().numpy()
    Image.fromarray(arr, mode="L").save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contact_sheet(rows, path: Path) -> None:
    """Arkusz czystym PIL-em (bez matplotliba): wiersz = etykieta + obraz."""
    label_w, row_h, pad = 130, 32, 2
    font = _load_font(14)
    sheet = Image.new("L", (label_w + W, (row_h + pad) * len(rows)), 255)
    draw = ImageDraw.Draw(sheet)
    for r, (label, x) in enumerate(rows):
        y = r * (row_h + pad)
        draw.text((4, y + 9), label, fill=0, font=font)
        arr = (x[0] * 255).round().clamp(0, 255).byte().numpy()
        sheet.paste(Image.fromarray(arr, mode="L"), (label_w, y))
    sheet.save(path)


def _png_name(t0: float) -> str:
    return f"restored_t0.{int(round(t0 * 100)):02d}.png"


def _flow(out_dir: Path, verbose: bool) -> dict:
    """Jeden pełny przebieg toru D z zapisem artefaktów; zwraca summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sched = cosine_schedule(T)
    acp = torch.as_tensor(sched["alphas_cumprod"], dtype=torch.float32)
    batch = _synth_line(LINE_TEXT, W)                   # (1,1,32,W) [0,1]

    # 1 krok treningu w locie (jak test_smoke [5]) — mechanika, nie jakość
    torch.manual_seed(42)
    model, sin_emb = UNet(), SinEmb()
    opt = torch.optim.AdamW([*model.parameters(), *sin_emb.parameters()], lr=1e-3)
    g = torch.Generator().manual_seed(42)
    eps = torch.randn(batch.shape, generator=g)         # cel ε-prediction
    t_idx = torch.tensor([t_frac_to_idx(T_DEGR, T)])
    xt = q_sample(2 * batch - 1, t_idx, eps, acp)       # wnętrze [-1,1]
    loss = F.mse_loss(model(xt, sin_emb(t_idx.float() / (T - 1))), eps)
    loss_val = float(loss.detach())
    opt.zero_grad()
    loss.backward()
    opt.step()
    _p(verbose, f"[1] 1 krok treningu: loss={loss_val:.4f} (mechanika, nie jakość)")

    deg = degrade_g(batch, t_frac=T_DEGR, schedule=sched, noise=eps)
    line_clean, line_deg = batch[0], deg[0]             # (1,32,W) [0,1]
    _p(verbose, f"[2] degradacja G t={T_DEGR}: zakres=[{float(line_deg.min()):.2f}, "
                f"{float(line_deg.max()):.2f}]")

    # restore per t0 (mini-ckpt z pamięci; brama skip kontrolna)
    ckpt = {"model": model.state_dict(),
            "ema": {k: v.detach().clone() for k, v in model.state_dict().items()},
            "sin_emb": sin_emb.state_dict(), "step": 1, "val_loss": loss_val,
            "config": {"T": T, "s": 0.008, "beta_max": 0.999}}
    restorer = Restorer(ckpt, ddim_steps=5, seed=42, device="cpu")
    skip_identical = torch.equal(restorer.restore(line_deg, None), line_deg)
    restored = {t0: restorer.restore(line_deg, t0, seed=42, line_id="smoke-artifacts")
                for t0 in T0_GRID}
    _p(verbose, f"[3] restore: skip(t0=None) identyczny={bool(skip_identical)}; "
                f"siatka t0={T0_GRID} (breja = model po 1 kroku, i tak ma być)")

    # artefakty: PNG-i + sha256 (manifest jako źródło prawdy, nie obrazki)
    sha = {"line_clean.png": _save_png(line_clean, out_dir / "line_clean.png"),
           "line_deg.png": _save_png(line_deg, out_dir / "line_deg.png")}
    for t0, res in restored.items():
        name = _png_name(t0)
        sha[name] = _save_png(res, out_dir / name)
    _contact_sheet([("czysta", line_clean),
                    (f"degr t={T_DEGR}", line_deg)]
                   + [(f"restore t0={t0}", restored[t0]) for t0 in T0_GRID],
                   out_dir / "contact_sheet.png")

    # OCR (opcjonalnie, bez asercji na treść): triada czysta/zdegr/restaurowana
    ocr = {"available": False}
    crnn_ckpt = (Path(__file__).resolve().parents[2] / "crnn-ocr"
                 / "checkpoints" / "best.pt")
    if crnn_ckpt.is_file():
        from pipeline.ocr_bridge import OCRReader

        reader = OCRReader(device="cpu")
        ocr = {"available": True,
               "text_clean": reader.read(line_clean),
               "text_deg": reader.read(line_deg),
               "text_restored": {f"{t0:.2f}": reader.read(restored[t0])
                                 for t0 in T0_GRID}}
        _p(verbose, f"[4] OCR: czysta={ocr['text_clean']!r}  "
                    f"zdegr={ocr['text_deg']!r}")
    else:
        _p(verbose, "[4] OCR: pomijam — brak ../crnn-ocr/checkpoints/best.pt")

    summary = {"mode": "artifacts-smoke", "W": W, "t_degr": T_DEGR,
               "t0_grid": T0_GRID, "degrade_seed": 42, "train_steps": 1,
               "loss": loss_val,
               "skip_gate_identical": bool(skip_identical),
               "restore_shapes": {f"{t0:.2f}": list(restored[t0].shape)
                                  for t0 in T0_GRID},
               "sha256": sha, "ocr": ocr}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def test_smoke_artifacts(tmp_path):
    # dwa PEŁNE przebiegi: determinizm testowany bajtowo na plikach
    s1 = _flow(tmp_path / "run1", verbose=False)
    s2 = _flow(tmp_path / "run2", verbose=False)
    assert s1["sha256"] == s2["sha256"]                 # te same PNG-i bajtowo

    out = tmp_path / "run1"
    names = (["line_clean.png", "line_deg.png", "contact_sheet.png",
              "summary.json"] + [_png_name(t0) for t0 in T0_GRID])
    for name in names:                                  # pliki istnieją, niepuste
        p = out / name
        assert p.is_file() and p.stat().st_size > 0

    # kontrakt zapisu: PNG ma dokładnie (W, 32) — H=32, W bez zmian
    for name in ["line_clean.png", "line_deg.png"] + [_png_name(t0)
                                                      for t0 in T0_GRID]:
        with Image.open(out / name) as im:
            assert im.size == (W, 32)

    # roundtrip kodowania: plik == zakodowany tensor ([0,1] -> uint8)
    expected = (_synth_line(LINE_TEXT, W)[0, 0] * 255).round().clamp(0, 255).byte()
    with Image.open(out / "line_clean.png") as im:
        np.testing.assert_array_equal(np.asarray(im), expected.numpy())

    # summary da się odczytać, a sha w nim zgadzają się z bajtami na dysku
    loaded = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert loaded["sha256"] == s1["sha256"]
    for name, digest in s1["sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest

    # rdzeń smoke (jak test_flow_smoke): brama skip + przelotowość restore
    assert s1["skip_gate_identical"]
    assert all(shape == [1, 32, W] for shape in s1["restore_shapes"].values())
    # OCR opcjonalny — bez asercji na treść


if __name__ == "__main__":
    # polskie znaki na konsoli Windows (cp1252) — jak test_smoke; tylko w
    # trybie samodzielnym (pytest pisze do tmp_path i nie drukuje nic)
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    out_dir = Path("runs/smoke_flow")
    summary = _flow(out_dir, verbose=True)
    print(f"\nartefakty: {out_dir}/ (line_clean.png, line_deg.png, "
          "restored_*.png, contact_sheet.png, summary.json)")
    if summary["ocr"]["available"]:
        print(f"OCR czysta: {summary['ocr']['text_clean']!r}")
        print(f"OCR zdegr:  {summary['ocr']['text_deg']!r}")
    print("OK — smoke z artefaktami przeszedł; obejrzyj contact_sheet.png")

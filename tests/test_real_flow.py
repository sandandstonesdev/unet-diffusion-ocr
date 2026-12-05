"""Realny flow toru D: prawdziwa linia z val + prawdziwy checkpoint (1 linia).

Szczbel drabiny testowej toru D (od mechaniki do decyzji):
- test_smoke           — mechanika, wszystko w pamięci, model po 1 kroku,
- test_smoke_artifacts — to samo + warstwa zapisu plików (PNG, sha256),
- test_real_flow (TUTAJ) — realne dane + realne wagi overfit.pt: "czy tor D
  działa end-to-end naprawdę"; wyłapuje klasy błędów niedostępne smoke'om
  (przebudowany ckpt po zmianie architektury, harmonogram w ckpt niezgodny
  z yaml, przypadkowe "ema"→"model", niedeterminizm realnego DDIM),
- make_d2_sheet / evaluate — bramki z decyzjami (PROTOCOL+RESULT, manifesty).

Dwa tryby, jeden kod (wzorzec _flow(verbose) z test_smoke):
- python -m pytest tests/test_real_flow.py  -> TYLKO asercje, zero plików
  (CI bez śmieci),
- python -m tests.test_real_flow            -> raport liczbowy + grafika do
  runs/real_flow/ (gitignored): contact_sheet.png (czysty PIL, etykiety
  nad wierszami), line_clean/line_deg/restored PNG-i, summary.json z sha256
  każdego pliku — dwa przebiegi dają identyczne hashe.

Kultura repo: realne zależności są bramkowane skipem — brak data/raw/val
albo overfit.pt -> skip z powodem (pytest) / sys.exit("[SKIP] ...") (__main__);
na maszynie po bramce D1 test sam się aktywuje.

Trzy pytania (1 linia, ddim_steps=20 — sekundy na CPU):
- restore_beats_degradation: MSE(restored, oryginał) < MSE(zdegradowana,
  oryginał) przy t0=0.7 — słaba, jednostronna asercja jakości: "restaurator
  realnie działa", NIE próg decyzyjny (tym pozostaje ΔCER w D3). t0=0.7 to
  scenariusz roundtrip z bramki D1 (train.overfit.restore_t0),
- deterministic: ten sam (seed, line_id) -> bajtowo identycznie,
- skip_gate: t0 w {None, 0.0} -> przelot bajtowo identyczny.

Wybór linii deterministyczny jak w make_d2_sheet (sorted + permutacja
Random(seed z configu), indeks 0) — test zawsze bierze tę samą linię, więc
wynik jest porównywalny między commitami i maszynami; jak restore się
cofnie po zmianie, wiadomo której linii to dotyczy. Sygnatura Restorer.restore
i polityka seeda (seed z configu, line_id=stem) to kontrakty wspólne
z bramkami D2/D3 — tu tylko wołamy, nie zmieniamy.
"""
import hashlib
import json
import random
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw

from configs.schedule import cosine_schedule
from data.degrade import degrade_g
from data.line_dataset import LineDataset
from pipeline.restore import DEFAULT_CONFIG, Restorer, derive_seed
from tests.test_smoke import _load_font

CFG = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
VAL_DIR = Path(CFG["paths"]["raw_val"])
CKPT = Path(CFG["restore"]["ckpt"])
SEED = int(CFG["restore"]["seed"])
T_DEGR = T0 = 0.7      # degradacja i restore na tym samym poziomie — roundtrip D1
DDIM_STEPS = 20        # skrócony DDIM — sekundy zamiast pełnych 50 kroków
OUT_DIR = Path("runs/real_flow")
LABEL_H = 12           # pasek etykiety nad każdym wierszem contact-sheetu

_HAS_VAL = VAL_DIR.is_dir() and any(VAL_DIR.glob("*.png"))
requires_real = pytest.mark.skipif(
    not (_HAS_VAL and CKPT.is_file()),
    reason="brak data/raw/val/*.png albo checkpoints/diffusion/overfit.pt — "
           "test realnego flow wymaga danych val i artefaktów bramki D1 "
           "(python train_unet.py --overfit)")


def _sched():
    dif = CFG["diffusion"]
    return cosine_schedule(int(dif["T"]), s=float(dif["s"]),
                           beta_max=float(dif["beta_max"]))


def _run(restorer: Restorer):
    """JEDNO źródło prawdy: jeden przebieg flow, (stats, x, deg, res).

    Wszystkie liczby raportu i summary.json pochodzą stąd — testy asertują
    na stats, __main__ drukuje stats i przekazuje tensory do zapisu.
    """
    ds = LineDataset(str(VAL_DIR))
    i = random.Random(SEED).sample(range(len(ds)), len(ds))[0]
    x, stem = ds[i]["image"], ds.files[i].stem
    dseed = derive_seed(SEED, f"{stem}:deg{T_DEGR}")    # jak make_d2_sheet
    deg = degrade_g(x, T_DEGR, _sched(), seed=dseed)
    res = restorer.restore(deg, T0, seed=SEED, line_id=stem)
    a = restorer.restore(deg, 0.5, seed=SEED, line_id=stem)
    b = restorer.restore(deg, 0.5, seed=SEED, line_id=stem)
    stats = {
        "line_id": stem, "W": int(x.shape[-1]),
        "t_degr": T_DEGR, "t0": T0, "ddim_steps": DDIM_STEPS,
        "seed": SEED, "degrade_seed": dseed, "ckpt": str(CKPT),
        "mse_deg": float(F.mse_loss(deg, x)),
        "mse_res": float(F.mse_loss(res, x)),
        "restore_shape": tuple(res.shape),
        "restore_min": float(res.min()), "restore_max": float(res.max()),
        "skip_identical": bool(torch.equal(restorer.restore(deg, None), deg)),
        "deterministic": bool(torch.equal(a, b)),
    }
    return stats, x, deg, res


# --- zapis grafiki (tylko __main__; pytest nie woła nic stąd) --------------

def _save_png(x: torch.Tensor, path: Path) -> str:
    """(1,32,W) [0,1] -> PNG uint8; zwraca sha256 zapisanych bajtów."""
    arr = (x[0] * 255).round().clamp(0, 255).byte().numpy()
    Image.fromarray(arr, mode="L").save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contact_sheet(rows, path: Path) -> str:
    """Czysty PIL: wiersz = etykieta (12 px) nad obrazem (32 px); szer. = W."""
    font = _load_font(10)
    w = rows[0][1].shape[-1]
    sheet = Image.new("L", (w, len(rows) * (LABEL_H + 32)), 255)
    draw = ImageDraw.Draw(sheet)
    for r, (label, x) in enumerate(rows):
        y = r * (LABEL_H + 32)
        draw.text((2, y + 1), label, fill=0, font=font)
        arr = (x[0] * 255).round().clamp(0, 255).byte().numpy()
        sheet.paste(Image.fromarray(arr, mode="L"), (0, y + LABEL_H))
    sheet.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_artifacts(stats, x, deg, res) -> Path:
    """Grafika + manifest do runs/real_flow/; zwraca ścieżkę summary.json."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_name = f"restored_t0.{int(T0 * 100):02d}.png"    # restored_t0.70.png
    png = {
        "line_clean.png": _save_png(x, OUT_DIR / "line_clean.png"),
        "line_deg.png": _save_png(deg, OUT_DIR / "line_deg.png"),
        res_name: _save_png(res, OUT_DIR / res_name),
    }
    sheet_sha = _contact_sheet(
        [("clean [0,1]", x),
         (f"degrade_g t_degr={T_DEGR}", deg),
         (f"restore t0={T0} (ddim {DDIM_STEPS})", res)],
        OUT_DIR / "contact_sheet.png")
    summary = {**stats, "png": png, "contact_sheet": sheet_sha}
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


# --- pytest: trzy pytania, asercje na stats, zero plików -------------------

@pytest.fixture(scope="module")
def run():
    return _run(Restorer(CKPT, ddim_steps=DDIM_STEPS, seed=SEED, device="cpu"))


@requires_real
def test_restore_beats_degradation(run):
    stats = run[0]
    assert stats["restore_shape"] == (1, 32, stats["W"])     # W przelotowa
    assert 0.0 <= stats["restore_min"] <= stats["restore_max"] <= 1.0
    assert stats["mse_res"] < stats["mse_deg"], (
        f"restore t0={T0} nie obniżył MSE ({stats['mse_res']:.4f} >= "
        f"{stats['mse_deg']:.4f}) — sprawdź wagi ema w ckpt, harmonogram "
        "z ckpt['config'], konwersje [0,1]↔[-1,1]")


@requires_real
def test_deterministic(run):
    assert run[0]["deterministic"]              # ten sam (seed, line_id)


@requires_real
def test_skip_gate(run):
    assert run[0]["skip_identical"]            # t0=None -> przelot bajtowo


if __name__ == "__main__":
    # tryb konsolowy: raport liczbowy + grafika do runs/real_flow/
    import sys

    sys.stdout.reconfigure(encoding="utf-8")   # polskie znaki na Windows
    if not (_HAS_VAL and CKPT.is_file()):
        sys.exit("[SKIP] brak data/raw/val/*.png albo "
                 f"{CKPT} — najpierw bramka D1: python train_unet.py --overfit")
    restorer = Restorer(CKPT, ddim_steps=DDIM_STEPS, seed=SEED, device="cpu")
    stats, x, deg, res = _run(restorer)

    print(f"linia: {stats['line_id']}  W={stats['W']}  "
          f"(checkpoint: {stats['ckpt']})")
    print(f"degradacja G t_degr={stats['t_degr']}  ->  "
          f"MSE vs oryginał: {stats['mse_deg']:.4f}")
    print(f"restore t0={stats['t0']} (ddim {stats['ddim_steps']})  ->  "
          f"MSE vs oryginał: {stats['mse_res']:.4f}")
    print(f"brama skip (t0=None): przelot identyczny = {stats['skip_identical']}")
    print(f"determinizm (ten sam seed + line_id): {stats['deterministic']}")
    if stats["mse_res"] < stats["mse_deg"]:
        print("OK — restore obniża MSE vs degradacja (restaurator realnie działa)")
    else:
        print("UWAGA — restore NIE obniża MSE; to nie bramka decyzyjna, "
              "ale sygnał że coś w ckpt/konwersjach się psuje")

    summary_path = _save_artifacts(stats, x, deg, res)
    print(f"grafika: runs/real_flow/contact_sheet.png + "
          f"{summary_path.name} z sha256 ({OUT_DIR}/)")

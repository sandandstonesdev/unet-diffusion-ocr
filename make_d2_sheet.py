"""Bramka D2: restore na 1 zdegradowanej linii — siatka t0 (README, kamienie).

Definicja gotowości D2: "działa na 1 zdegradowanej linii; siatka
t0 {0.2, 0.3, 0.5, 0.7}". Formalny próg liczbowy NIE jest częścią bramki
(przyjdzie w D3 przez ΔCER) — bramka to przelotowość + ocena wzrokiem
+ liczby w summary.json.

Przebieg: 1 linia z data/raw/val (deterministycznie: sorted + permutacja
random.Random(seed z configu), indeks --line) -> degrade_g(t_degr) ->
Restorer.restore per t0 z restore.t0_grid (line_id = stem pliku) ->
runs/d2_restore/ (IGNOROWANE przez git):
- samples/{stem}_t{t0}.png (uint8),
- contact_sheet.png (wiersze: oryginał | zdegradowana | restore per t0),
- summary.json: MSE vs oryginał per t0, przesunięcie środka ciężaru
  atramentu per t0 (próg referencyjny 1 px), sha256 linii i checkpointu,
  seedy, wymiary.

Uruchomienie: python make_d2_sheet.py [--line N] [--t-degr 0.4] [--synthetic]
Brak checkpointu -> czytelny SystemExit (python train_unet.py --overfit).
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")           # polskie znaki w printach (Windows)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")                              # headless: bez okna wykresu

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from configs.schedule import cosine_schedule  # noqa: E402
from data.degrade import degrade_g  # noqa: E402
from data.line_dataset import LineDataset  # noqa: E402
from pipeline.restore import Restorer, derive_seed  # noqa: E402

SYNTH_TEXTS = [                                    # jak make_d0_grid.py
    "Zażółć gęślą jaźń", "Sed ut perspiciatis", "Pchnąć w tę łódź jeża",
    "Strzeżona zagroda", "Mężył dżdżysty krzew",
]
OUT_DIR = Path("runs/d2_restore")


def _load_font(size: int = 22):
    """DejaVuSans z systemu albo z bundle matplotlib (Linux i Windows)."""
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        pass
    try:
        font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        return ImageFont.truetype(str(font), size)
    except Exception:
        return ImageFont.load_default()


def _synthetic_line(text: str, w: int) -> torch.Tensor:
    """Linia PIL-em -> (1,32,W) [0,1] (jak make_d0_grid.py, gdy val puste)."""
    font = _load_font(22)
    im = Image.new("L", (w, 32), 255)
    ImageDraw.Draw(im).text((6, 2), text, fill=30, font=font)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _pick_line(val_dir: Path, line_idx: int, seed: int, synthetic: bool):
    """(path, (1,32,W), stem) — deterministycznie: sorted + Random(seed)."""
    if synthetic:
        txt = SYNTH_TEXTS[line_idx % len(SYNTH_TEXTS)]
        return (f"synthetic:{txt}", _synthetic_line(txt, 256),
                f"synth{line_idx % len(SYNTH_TEXTS):02d}")
    ds = LineDataset(str(val_dir))
    if len(ds) == 0:
        raise SystemExit(
            f"Brak PNG w {val_dir} — pobierz ocr-pl-lines val (README, sekcja "
            "Dane) albo uruchom z --synthetic.")
    perm = random.Random(seed).sample(range(len(ds)), len(ds))   # stała permutacja
    i = perm[line_idx % len(ds)]
    return (str(ds.files[i]), ds[i]["image"], ds.files[i].stem)


def _save_png(x: torch.Tensor, path: Path) -> str:
    """(1,32,W) [0,1] -> PNG uint8; zwraca sha256 zapisanych bajtów."""
    arr = (x[0] * 255).round().clamp(0, 255).byte().numpy()
    Image.fromarray(arr, mode="L").save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _centroid(x: torch.Tensor) -> tuple[float, float]:
    """Środek ciężaru atramentu (atrament = 1 - piksel) w (y, x).

    Do kontroli geometrii baseline'u: restore ma naprawiać piksele,
    nie przesuwać linii (kontrakt sekcji 6: < 1 px).
    """
    ink = 1.0 - x[0]                                  # (32, W)
    total = float(ink.sum())
    if total <= 0:
        return float("nan"), float("nan")
    ys = torch.arange(x.shape[1], dtype=torch.float32)
    xs = torch.arange(x.shape[2], dtype=torch.float32)
    cy = float((ink.sum(dim=1) * ys).sum() / total)   # ciężar w pionie
    cx = float((ink.sum(dim=0) * xs).sum() / total)   # ciężar w poziomie
    return cy, cx


def main():
    ap = argparse.ArgumentParser(description="Bramka D2: restore 1 linii, siatka t0")
    ap.add_argument("--config", default="configs/diffusion.yaml")
    ap.add_argument("--t-degr", type=float, default=0.4,
                    help="poziom degradacji G linii wejściowej")
    ap.add_argument("--line", type=int, default=0,
                    help="indeks linii w deterministycznej permutacji val")
    ap.add_argument("--synthetic", action="store_true",
                    help="pomiń data/raw/val — linia syntetyczna PIL")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    dif, rcfg = cfg["diffusion"], cfg["restore"]
    sched = cosine_schedule(int(dif["T"]), s=float(dif["s"]),
                            beta_max=float(dif["beta_max"]))
    t0_grid = [float(t) for t in rcfg["t0_grid"]]

    ckpt_path = Path(rcfg["ckpt"])
    if not ckpt_path.is_file():
        raise SystemExit(
            f"Brak checkpointu dyfuzora: {ckpt_path} — najpierw bramka D1: "
            "python train_unet.py --overfit")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    restorer = Restorer(ckpt_path, ddim_steps=int(rcfg["ddim_steps"]),
                        seed=int(rcfg["seed"]), device=device)

    path, img, stem = _pick_line(Path(cfg["paths"]["raw_val"]), args.line,
                                 seed, args.synthetic)
    source = ("SYNTETYCZNA (--synthetic)" if args.synthetic
              else f"{cfg['paths']['raw_val']} (ocr-pl-lines val)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples_dir = OUT_DIR / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # degradacja G linii (deterministycznie, jak D3: seed per linia+poziom)
    dseed = derive_seed(seed, f"{stem}:deg{args.t_degr}")
    deg = degrade_g(img, t_frac=args.t_degr, schedule=sched, seed=dseed)

    # restore per t0 z siatki (line_id = stem -> determinizm per linia)
    restored = {}
    for t0 in t0_grid:
        restored[t0] = restorer.restore(deg, t0, seed=int(rcfg["seed"]),
                                         line_id=stem)

    # artefakty: PNG-i + summary (liczby) + contact-sheet (ocena wzrokiem)
    cy0, cx0 = _centroid(img)

    def _entry(x: torch.Tensor, label: str) -> dict:
        cy, cx = _centroid(x)
        return {"label": label, "mse": float(F.mse_loss(x, img)),
                "centroid_dy": cy - cy0, "centroid_dx": cx - cx0}

    summary = {
        "gate": "D2", "source": source, "line": path,
        "sha256_line": None, "W": int(img.shape[-1]), "t_degr": args.t_degr,
        "degrade_seed": dseed, "restore_seed": int(rcfg["seed"]),
        "ddim_steps": int(rcfg["ddim_steps"]), "t0_grid": t0_grid,
        "ckpt": str(ckpt_path), "sha256_ckpt": restorer.ckpt_sha256,
        "device": str(device), "centroid_threshold_px": 1.0,
        "degraded": {}, "restore": {},
    }
    if not args.synthetic:
        summary["sha256_line"] = hashlib.sha256(
            Path(path).read_bytes()).hexdigest()
    summary["degraded"] = _entry(deg, f"degr t={args.t_degr}")
    summary["degraded"]["sha256"] = _save_png(
        deg, samples_dir / f"{stem}_degraded.png")
    for t0, res in restored.items():
        e = _entry(res, f"restore t0={t0}")
        e["sha256"] = _save_png(res, samples_dir / f"{stem}_t{t0}.png")
        summary["restore"][f"{t0}"] = e

    # contact-sheet: wiersze = oryginał / zdegradowana / restore per t0
    rows = [("oryginał", img), (f"degr t={args.t_degr}", deg)] + \
           [(f"restore t0={t0}", restored[t0]) for t0 in t0_grid]
    fig, axes = plt.subplots(len(rows), 1, figsize=(9, 1.15 * len(rows)))
    for ax, (label, x) in zip(axes, rows, strict=True):
        ax.imshow(x[0].numpy(), cmap="gray", vmin=0, vmax=1, aspect="auto")
        ax.set_ylabel(label, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"D2 — restore 1 linii: {stem} ({source})", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "contact_sheet.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print(f"linia: {path} ({source})  W={img.shape[-1]}")
    print(f"checkpoint: {ckpt_path}  sha256={restorer.ckpt_sha256}")
    print(f"degradacja: t_degr={args.t_degr}  seed={dseed}")
    print(f"{'wariant':<16}{'MSE':>8}{'Δcy':>8}{'Δcx':>8}")
    print(f"{'degradowana':<16}{summary['degraded']['mse']:>8.4f}"
          f"{summary['degraded']['centroid_dy']:>8.2f}"
          f"{summary['degraded']['centroid_dx']:>8.2f}")
    for t0 in t0_grid:
        r = summary["restore"][f"{t0}"]
        label = f"restore t0={t0}"
        print(f"{label:<16}{r['mse']:>8.4f}"
              f"{r['centroid_dy']:>8.2f}{r['centroid_dx']:>8.2f}")
    print(f"artefakty: {OUT_DIR}/ (contact_sheet.png, summary.json, samples/)")
    worst = max(max(abs(r["centroid_dy"]), abs(r["centroid_dx"]))
               for r in summary["restore"].values())
    print("OK — bramka D2: restore przelotowy, siatka t0 przebiegnięta; "
          f"największe przesunięcie ciężaru {worst:.2f} px "
          f"(próg referencyjny 1 px — ocena wzrokowa w docs/d2_restore.md)")


if __name__ == "__main__":
    main()

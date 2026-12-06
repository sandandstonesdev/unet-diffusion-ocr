"""Bramka S0: renderer syntetycznych stron — strona + maska GT + overlay.

Renderuje --pages stron (linie PIL albo --from-val z data/raw/val) do
runs/s0_render/ (IGNOROWANE przez git):

- page_*.png — strona uint8 (jak z [0,1]),
- mask_*.png — maska baseline'ów GT (0/255),
- overlay_*.png — strona grayscale + maska (Reds, alpha 0.5): ocena wzrokiem,
  baseline'y muszą przecinać środki linii na POCHYLONEJ stronie,
- summary.json — n_lines, theta_deg, sha256 per PNG, manifest_lines:
  dwa przebiegi muszą dać identyczne sha256 (determinizm renderera).

Kryteria (docs/s_gate.md, sekcja S0): baseline'y na środkach linii na
overlay; n_lines w sensownym zakresie; sha256 stabilne między przebiegami.

Uruchomienie: python make_s0_sheet.py               (linie PIL, zero data/raw)
              python make_s0_sheet.py --from-val     (linie z data/raw/val)
              python make_s0_sheet.py --pages 6
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")           # polskie znaki w printach (Windows)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")                              # headless: bez okna wykresu

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from data.line_dataset import LineDataset  # noqa: E402
from data.renderer import render_page  # noqa: E402

SYNTH_TEXTS = [                                    # jak make_d0_grid.py
    "Zażółć gęślą jaźń", "Sed ut perspiciatis", "Pchnąć w tę łódź jeża",
    "Strzeżona zagroda", "Mężył dżdżysty krzew",
]


def _load_font(size: int = 22):
    """DejaVuSans z systemu albo z bundle matplotlib (Windows nie ma go
    w katalogu fontów systemowych); w ostateczności default PIL."""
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
    """Linia PIL-em -> (1,32,W) [0,1] (jak testy/notebooki, gdy data/raw puste)."""
    im = Image.new("L", (w, 32), 255)
    ImageDraw.Draw(im).text((6, 2), text, fill=30, font=_load_font())
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _pick_lines(val_dir: Path, limit: int, from_val: bool):
    """Pula (1,32,W) [0,1] — PIL albo data/raw/val (deterministycznie)."""
    if not from_val:
        widths = [180 + 24 * i for i in range(14)]
        texts = [SYNTH_TEXTS[i % len(SYNTH_TEXTS)] for i in range(14)]
        return [("synthetic", _synthetic_line(t, w))
                for t, w in zip(texts, widths, strict=True)], "SYNTETYCZNE (PIL)"
    ds = LineDataset(str(val_dir))
    if len(ds) == 0:
        raise SystemExit(
            f"Brak PNG w {val_dir} — pobierz ocr-pl-lines val (README, sekcja "
            "Dane) albo uruchom bez --from-val (linie PIL).")
    n = min(len(ds), limit)
    return ([(str(ds.files[i]), ds[i]["image"]) for i in range(n)],
            f"{val_dir} ({n} linii)")


def _save_png(arr: np.ndarray, path: Path) -> str:
    """uint8 (H,W) -> PNG; zwraca sha256 zapisanych bajtów."""
    Image.fromarray(arr, mode="L").save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Bramka S0: renderer stron + maski GT")
    ap.add_argument("--config", default="configs/diffusion.yaml")
    ap.add_argument("--pages", type=int, default=4,
                    help="liczba renderowanych stron (default 4)")
    ap.add_argument("--from-val", action="store_true",
                    help="linie z data/raw/val zamiast PIL")
    ap.add_argument("--out", default="runs/s0_render")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    d = cfg["detect"]
    params = {k: d[k] for k in ("page_h", "page_w", "margin", "slot_min",
                                "slot_max", "max_lines", "rotation_deg")}
    pool, source = _pick_lines(Path(cfg["paths"]["raw_val"]),
                               int(d["pool_limit"]), args.from_val)
    lines = [img for _, img in pool]              # render_page: samo (1,32,W)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = []
    for page_idx in range(args.pages):
        rendered = render_page(lines, seed=int(cfg["seed"]), page_idx=page_idx,
                               **params)
        page_arr = rendered["page"][0].numpy()
        page8 = (page_arr * 255).round().clip(0, 255).astype(np.uint8)
        mask8 = (rendered["mask"][0].numpy() * 255).astype(np.uint8)
        sha_page = _save_png(page8, out_dir / f"page_{page_idx:02d}.png")
        sha_mask = _save_png(mask8, out_dir / f"mask_{page_idx:02d}.png")

        fig, ax = plt.subplots(figsize=(4.6, 6))
        ax.imshow(page8, cmap="gray", vmin=0, vmax=255)
        ax.imshow(np.ma.masked_equal(mask8, 0), cmap="Reds", vmin=0, vmax=255,
                  alpha=0.5, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(f"page {page_idx}: n_lines={rendered['n_lines']}  "
                     f"theta={np.degrees(rendered['theta']):+.2f}°", fontsize=8)
        fig.tight_layout()
        overlay = out_dir / f"overlay_{page_idx:02d}.png"
        fig.savefig(overlay, dpi=140, bbox_inches="tight")
        plt.close(fig)
        sha_overlay = hashlib.sha256(overlay.read_bytes()).hexdigest()

        pages.append({"page_idx": page_idx, "n_lines": rendered["n_lines"],
                      "theta_deg": round(float(np.degrees(rendered["theta"])), 4),
                      "sha256": {"page": sha_page, "mask": sha_mask,
                                 "overlay": sha_overlay},
                      "manifest_lines": rendered["manifest"]})
        print(f"page {page_idx}: n_lines={rendered['n_lines']}  "
              f"theta={np.degrees(rendered['theta']):+.2f}°  "
              f"sha(page)={sha_page[:12]}…")

    summary = {"source": source, "seed": int(cfg["seed"]), "params": params,
               "pages": pages}
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")

    n_all = [p["n_lines"] for p in pages]
    print(f"\nlinie: {source}  strony: {args.pages}")
    print(f"n_lines per strona: {n_all} (oczekiwane: sensowne 8-16)")
    print(f"manifest: {summary_path}")
    print(f"sha256(summary.json) = "
          f"{hashlib.sha256(summary_path.read_bytes()).hexdigest()}")
    print("\nkryteria oceny (docs/s_gate.md, S0):")
    print("  1. overlay_*.png: baseline'y (czerwone pasy) przecinają środki "
          "linii na pochylonej stronie")
    print("  2. dwa przebiegi tego skryptu -> identyczne sha256 w summary.json")


if __name__ == "__main__":
    main()

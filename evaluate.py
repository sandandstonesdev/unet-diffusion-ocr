"""Bramka D3: ΔCER — czy restore pomaga CRNN (temu samemu, co w produkcji).

ΔCER(t_degr, t0) = CER_rest − CER_zdegr (średnia po liniach): wartości < 0
mówią, że restore pomaga czytaniu. MSE nie jest sędzią — jedynym sędzią
jest recognizer, który czyta nasze wyjście na produkcji (crnn-ocr, greedy CTC).

Kontrola halucynacji: restore na CZYSTEJ linii per t0 — CER_rest_clean nie
może być istotnie gorszy od CER_clean; restore ma naprawiać, nie dokreślać.

Przebieg (deterministyczny: sorted + seedy z configu, line_id = stem):
- referencje z {stem}.txt (NFC + strip), filtr alfabetu: linia ze znakiem
  spoza itos CRNN -> pominięta (kara za niewidzialną klasę byłaby
  niezależna od jakości restore); licznik w summary,
- CER_clean = cer(ref, read(x)); per t_degr: degrade_g -> CER_zdegr;
  per t0 z restore.t0_grid: Restorer.restore -> CER_rest; plus restore
  na czystej linii -> CER_rest_clean (kontrola halucynacji).

Artefakty runs/d3_cer/ (IGNOROWANE przez git): summary.json, manifest.jsonl
(per linia, wszystkie CER-y + sha256; bez timestampów — determinizm),
heatmap.png (wiersze t_degr, kolumny t0 + kolumna "skip" = CER_zdegr).

Werdykt bramkowy (WŁĄCZ / ODŁÓŻ / ITERUJ) to decyzja ludzka, zapisywana
w docs/d3_cer.md — print podaje tylko PROPOZYCJĘ z liczb.

Uruchomienie: python evaluate.py [--limit 20] [--t-degr 0.3,0.5] [--t0 0.3]
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")           # polskie znaki w printach (Windows)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import unicodedata  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")                              # headless: bez okna wykresu

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from configs.schedule import cosine_schedule  # noqa: E402
from data.degrade import degrade_g  # noqa: E402
from data.line_dataset import LineDataset  # noqa: E402
from pipeline.ocr_bridge import OCRReader, cer  # noqa: E402
from pipeline.restore import Restorer, derive_seed  # noqa: E402


def read_reference(png_path: Path) -> str:
    """{stem}.txt -> tekst referencyjny (NFC + strip); brak/pusty -> ""."""
    txt = Path(png_path).with_suffix(".txt")
    if not txt.is_file():
        return ""
    return unicodedata.normalize(
        "NFC", txt.read_text(encoding="utf-8")).strip()


def passes_alphabet(text: str, itos) -> bool:
    """Czy każdy znak referencji jest w alfabecie CRNN (itos)?

    Puste referencje i znaki poza itos pomijamy: kara za niewidzialną klasę
    byłaby niezależna od jakości restore (docs/contracts.md, sekcja 4).
    """
    allowed = set(itos)
    return bool(text) and all(ch in allowed for ch in text)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _mean(vals) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def _parse_grid(arg: str | None) -> list[float] | None:
    """Lista z argumentu: "0.3,0.5" -> [0.3, 0.5] (nadpis siatki z configu)."""
    if arg is None:
        return None
    return [float(v) for v in arg.split(",") if v.strip()]


def main():
    ap = argparse.ArgumentParser(description="Bramka D3: ΔCER restore vs CRNN")
    ap.add_argument("--config", default="configs/diffusion.yaml")
    ap.add_argument("--crnn-repo", default=None,
                    help="nadpisuje d3.crnn_repo (np. gdy inne cwd)")
    ap.add_argument("--limit", type=int, default=0,
                    help="pierwsze N linii po filtrach (smoke test)")
    ap.add_argument("--t-degr", default=None,
                    help="lista t_degr po przecinku (nadpis d3.t_degr_grid)")
    ap.add_argument("--t0", default=None,
                    help="lista t0 po przecinku (nadpis restore.t0_grid)")
    ap.add_argument("--device", default=None, help="auto | cpu | cuda")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dif, rcfg, d3 = cfg["diffusion"], cfg["restore"], cfg["d3"]
    base_seed = int(rcfg["seed"])
    t_degr_grid = _parse_grid(args.t_degr) or [float(t) for t in d3["t_degr_grid"]]
    t0_grid = _parse_grid(args.t0) or [float(t) for t in rcfg["t0_grid"]]
    device = torch.device(args.device or
                         ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(d3["out"])
    out_dir.mkdir(parents=True, exist_ok=True)

    crnn_repo = Path(args.crnn_repo or d3["crnn_repo"])
    crnn_ckpt = Path(d3["crnn_ckpt"])
    if not crnn_ckpt.is_absolute():
        crnn_ckpt = crnn_repo / crnn_ckpt
    reader = OCRReader(crnn_repo, crnn_ckpt, device)
    restorer = Restorer(rcfg["ckpt"], ddim_steps=int(rcfg["ddim_steps"]),
                        seed=base_seed, device=device)
    sched = cosine_schedule(int(dif["T"]), s=float(dif["s"]),
                            beta_max=float(dif["beta_max"]))
    print(f"CRNN: {crnn_ckpt} (epoch={reader.epoch}, val={reader.val})")
    print(f"dyfuzor: {rcfg['ckpt']} (ddim_steps={rcfg['ddim_steps']}, "
          f"device={device})")

    # linie val + referencje + filtr alfabetu (kolejność: sorted z loadera)
    val_dir = Path(cfg["paths"]["raw_val"])
    ds = LineDataset(str(val_dir))
    if len(ds) == 0:
        raise SystemExit(
            f"Brak PNG w {val_dir} — ΔCER wymaga realnych linii z "
            "referencjami (ocr-pl-lines val, README, sekcja Dane); "
            "bramka D2 (--synthetic) nie ma tu zastosowania.")
    lines, skipped = [], {"missing_or_empty_ref": 0, "out_of_alphabet": 0}
    for i in range(len(ds)):
        ref = read_reference(ds.files[i])
        if not ref:
            skipped["missing_or_empty_ref"] += 1
            continue
        if not passes_alphabet(ref, reader.itos):
            skipped["out_of_alphabet"] += 1
            continue
        lines.append((i, ref))
    if not lines:
        raise SystemExit(
            "Zero linii po filtrach (brak .txt albo znaki poza alfabetem "
            f"CRNN) — sprawdź {val_dir} i itos z {crnn_ckpt}")
    if args.limit:
        lines = lines[:args.limit]
    print(f"linie: {len(lines)} (pominięte: {skipped})  "
          f"t_degr={t_degr_grid}  t0={t0_grid}")

    # pętla deterministyczna: per linia CER clean/degr/rest + kontrola czystych
    manifest_path = out_dir / "manifest.jsonl"
    rows = []
    with manifest_path.open("w", encoding="utf-8") as mf:
        for n, (i, ref) in enumerate(lines, start=1):
            x = ds[i]["image"]
            stem = ds.files[i].stem
            cer_clean = cer(ref, reader.read(x))
            rest_clean = {
                f"{t0}": cer(ref, reader.read(
                    restorer.restore(x, t0, seed=base_seed, line_id=stem)))
                for t0 in t0_grid}
            deg_block = {}
            for td in t_degr_grid:
                dseed = derive_seed(base_seed, f"{stem}:deg{td}")
                deg = degrade_g(x, td, sched, seed=dseed)
                cer_deg = cer(ref, reader.read(deg))
                restores = {
                    f"{t0}": cer(ref, reader.read(
                        restorer.restore(deg, t0, seed=base_seed, line_id=stem)))
                    for t0 in t0_grid}
                deg_block[f"{td}"] = {"seed": dseed, "cer": cer_deg,
                                      "restore": restores}
            row = {"line": str(ds.files[i]), "sha256": _sha256(ds.files[i]),
                   "ref": ref, "cer_clean": cer_clean,
                   "cer_rest_clean": rest_clean, "degraded": deg_block}
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            if n % 10 == 0 or n == len(lines):
                print(f"  {n}/{len(lines)} linii")

    # agregaty: średnie CER per (t_degr, t0), ΔCER, best t0, halucynacje
    mean_clean = _mean([r["cer_clean"] for r in rows])
    per_td = {}
    for td in t_degr_grid:
        cer_deg = _mean([r["degraded"][f"{td}"]["cer"] for r in rows])
        rest = {}
        for t0 in t0_grid:
            cer_rest = _mean(
                [r["degraded"][f"{td}"]["restore"][f"{t0}"] for r in rows])
            delta = _mean([r["degraded"][f"{td}"]["restore"][f"{t0}"]
                           - r["degraded"][f"{td}"]["cer"] for r in rows])
            rest[f"{t0}"] = {"cer_mean": cer_rest, "delta_mean": delta}
        best_t0 = min(rest, key=lambda k: rest[k]["delta_mean"])
        per_td[f"{td}"] = {"cer_degraded_mean": cer_deg, "restore": rest,
                           "best_t0": best_t0,
                           "delta_best": rest[best_t0]["delta_mean"]}
    hallucination = {
        f"{t0}": {
            "mean": _mean([r["cer_rest_clean"][f"{t0}"] - r["cer_clean"]
                           for r in rows]),
            "max": max(r["cer_rest_clean"][f"{t0}"] - r["cer_clean"]
                       for r in rows),
        } for t0 in t0_grid}

    summary = {
        "gate": "D3", "n": len(lines), "skipped": skipped,
        "t_degr_grid": t_degr_grid, "t0_grid": t0_grid,
        "seed": base_seed, "device": str(device),
        "crnn": {"repo": str(crnn_repo), "ckpt": str(crnn_ckpt),
                 "sha256": _sha256(crnn_ckpt), "epoch": reader.epoch,
                 "val": reader.val},
        "diffusion": {"ckpt": str(rcfg["ckpt"]),
                      "sha256": restorer.ckpt_sha256,
                      "ddim_steps": int(rcfg["ddim_steps"]),
                      "T": restorer.T},
        "cer_clean_mean": mean_clean,
        "per_t_degr": per_td,
        "hallucination": hallucination,
        "note": "overfit.pt to model-proxy (8 linii val) — werdykt WŁĄCZ "
                "dopiero po pełnym treningu dyfuzora; werdykt bramkowy jest "
                "decyzją ludzką (docs/d3_cer.md)",
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")

    # heatmapa: wiersze t_degr, kolumny t0 + "skip" (CER_zdegr)
    cols = [f"{t0}" for t0 in t0_grid] + ["skip"]
    mat = np.array([[per_td[f"{td}"]["restore"][f"{t0}"]["cer_mean"]
                    for t0 in t0_grid]
                   + [per_td[f"{td}"]["cer_degraded_mean"]]
                   for td in t_degr_grid])
    fig, ax = plt.subplots(figsize=(1.6 * len(cols) + 1, 1.1 * len(t_degr_grid) + 1))
    im = ax.imshow(mat, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(t_degr_grid)), [f"t_degr={td}" for td in t_degr_grid])
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            ax.text(c, r, f"{mat[r, c]:.3f}", ha="center", va="center",
                    fontsize=8)
    fig.colorbar(im, ax=ax, label="CER (mniej = lepiej)")
    ax.set_title(f"D3 — CER po restore: {len(lines)} linii val "
                 f"(CRNN epoch={reader.epoch})")
    fig.tight_layout()
    fig.savefig(out_dir / "heatmap.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # werdykt-PROPOZYCJA (decyzja ludzka, wpis w docs/d3_cer.md)
    print(f"\nCER_clean (sufit): {mean_clean:.4f}")
    for td in t_degr_grid:
        b = per_td[f"{td}"]
        verdict = ("WŁĄCZ" if b["delta_best"] < 0 else "ODŁÓŻ/ITERUJ")
        print(f"t_degr={td}: CER_zdegr={b['cer_degraded_mean']:.4f}  "
              f"best t0={b['best_t0']} (ΔCER={b['delta_best']:+.4f})  "
              f"-> propozycja: {verdict}")
    for t0 in t0_grid:
        h = hallucination[f"{t0}"]
        print(f"halucynacje t0={t0}: ΔCER_clean mean={h['mean']:+.4f} "
              f"max={h['max']:+.4f} (cel: mean <= +0.01)")
    print(f"\nartefakty: {out_dir}/ (summary.json, manifest.jsonl, heatmap.png)")
    print("werdykt bramkowy (włącz/odłóż/iteruj) to decyzja ludzka — "
          "zapisz ją z liczbami w docs/d3_cer.md")


if __name__ == "__main__":
    main()

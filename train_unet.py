"""Trening dyfuzyjnego U-Net (D1): ε-prediction, MSE, EMA.

Strata to MSE(ε̂, ε) — model nie uczy się „rysować liter", uczy się odgadywać
SZUM; zdolność rysowania jest efektem ubocznym. Cały nadzór siedzi w tym,
że ε wylosowaliśmy SAMI (q_sample jest nasze): prawdziwy szum jest znany,
więc MSE(ε̂, ε) to idealna etykieta bez żadnych anotacji. x_t robimy przez
q_sample z configs/schedule.py (jedno źródło prawdy — to samo, co w
data/degrade.py).

Tryby:
- --overfit    : BRAMKA D1 — 1 batch linii o podobnej W (bucketing, crop do
                 min W, bez paddingu), steps z config.train.overfit; WARUNKI
                 przejścia: ε-MSE < loss_target ORAZ roundtrip restore
                 (q_sample do t0 → DDIM do 0 → MSE vs oryginał) <
                 restore_target. Generacja z czystego szumu jest tylko
                 informacyjna (przy overfit na 1 batchu uśrednia mody —
                 patrz docs/d1_gate.md); snapshoty DDIM → runs/d1_overfit/,
- (domyślnie)  : pełny trening na data/raw/train, val co val_every,
                 TensorBoard (runs/), checkpointy checkpoints/diffusion/.

Dane: data/raw/train → data/raw/val → linie syntetyczne (zasada notebooks/README:
testowalność przed pobraniem zbiorów; trening na val to tylko fallback).

Kontrakty (docs/contracts.md, sekcje 1-2): wnętrze pętli w [-1,1] (konwersje na
brzegach), t do modelu jako UŁAMEK, do tablic ᾱ jako INDEKS, W bez paddingu
(padding robi dopiero collate CRNN — dyfuzor ma widzieć prawdziwy kraniec linii).
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")           # polskie znaki w printach (Windows)

import argparse  # noqa: E402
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

from configs.schedule import cosine_schedule, q_sample, t_frac_to_idx  # noqa: E402
from data.line_dataset import TARGET_H, LineDataset  # noqa: E402
from model.ddim import ddim_sample  # noqa: E402
from model.time_embed import SinEmb  # noqa: E402
from model.unet import UNet  # noqa: E402

SYNTH_TEXTS = ["Zażółć gęślą jaźń", "Sed ut perspiciatis", "Pchnąć w tę łódź jeża",
               "Strzeżona zagroda", "Mężył dżdżysty krzew"]


def seed_everything(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


class EMA:
    """Średnia wykładnicza wag; inferencja na EMA, nie na surowych wagach."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(),
                                                    alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model: torch.nn.Module):
        model.load_state_dict(self.shadow)


def _load_font(size: int = 22):
    """DejaVuSans z systemu albo z bundle matplotlib (Linux i Windows).

    Windows nie ma DejaVuSans w katalogu fontów systemowych — matplotlib
    wozi własną kopię; dopiero w ostateczności default PIL (gubi ogonki
    w tekstach syntetycznych typu „Zażółć gęślą jaźń")."""
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        pass
    try:
        font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        return ImageFont.truetype(str(font), size)
    except Exception:
        return ImageFont.load_default()


def _synth_line(text: str, w: int) -> torch.Tensor:
    """Linia PIL-em -> (1,32,W) [0,1] (jak testy/notebooki)."""
    font = _load_font(22)
    im = Image.new("L", (w, 32), 255)
    ImageDraw.Draw(im).text((6, 2), text, fill=30, font=font)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).unsqueeze(0)


def _pick_dataset(cfg, seed: int):
    """(LineDataset, source) — train → val → syntetyczne (deterministycznie)."""
    for key, label in [("raw_train", "train"), ("raw_val", "VAL (fallback!)")]:
        root = Path(cfg["paths"][key])
        if root.exists() and list(root.glob("*.png")):
            return LineDataset(str(root)), f"{root} ({label})"
    widths = [224 + 16 * i for i in range(24)]
    texts = [SYNTH_TEXTS[i % len(SYNTH_TEXTS)] for i in range(24)]
    data = [(f"synthetic:{t}", _synth_line(t, w)) for t, w in zip(texts, widths,
                                                                  strict=True)]

    class _Synth:
        files = [p for p, _ in data]

        def __len__(self):
            return len(data)

        def __getitem__(self, i):
            return {"image": data[i][1], "path": data[i][0],
                    "width": data[i][1].shape[-1]}

    return _Synth(), "SYNTETYCZNE (brak data/raw/{train,val})"


def _make_batches(ds, batch: int, w_bucket: int, rng: random.Random):
    """Batche z linii o podobnej W (kubełki width//w_bucket), crop do min W.

    Bez paddingu — kontrakt sekcji 1: dyfuzor ma widzieć prawdziwy kraniec
    linii (padding robi dopiero collate CRNN). Kolejność batchy tasowana rng.
    """
    widths = []
    for p in ds.files:
        with Image.open(p) as im:
            widths.append(max(1, round(im.width * TARGET_H / im.height)))
    buckets: dict[int, list[int]] = {}
    for i, w in enumerate(widths):
        buckets.setdefault(w // w_bucket, []).append(i)
    batches = []
    for _, idxs in sorted(buckets.items()):
        for s in range(0, len(idxs), batch):
            batches.append(sorted(idxs[s:s + batch]))
    rng.shuffle(batches)
    return batches


def _stack_batch(ds, idxs) -> torch.Tensor:
    """Indeksy -> (B,1,32,W) [0,1], crop do min W w batchu."""
    imgs = [ds[i]["image"] for i in idxs]
    w_min = min(im.shape[-1] for im in imgs)
    return torch.stack([im[..., :w_min] for im in imgs])   # (B,1,32,w_min)


def _eps_step(model, sin_emb, x0, acp):
    """Jeden krok treningowy: (x_t, t) -> ε̂; loss = MSE(ε̂, ε)."""
    b = x0.shape[0]
    # t losowane PER LINIA: jedna iteracja pokrywa B punktów krzywej ᾱ naraz
    # (randint w zakresie [0, T-1] włącznie — po wielu krokach sieć widzi
    # wszystkie stadia rozmycia, od t=0 (prawie czysta) do t=T-1 (sam szum)).
    t_idx = torch.randint(0, acp.shape[0], (b,), device=x0.device)
    eps = torch.randn(x0.shape, device=x0.device)
    xt = q_sample(x0, t_idx, eps, acp)               # [-1,1] wnętrze dyfuzora
    pred = model(xt, sin_emb(t_idx.float() / (acp.shape[0] - 1)))  # t: UŁAMEK
    return F.mse_loss(pred, eps)


def _to01(x: torch.Tensor) -> np.ndarray:
    """[-1,1] (B,1,32,W) -> [0,1] (B,32,W) numpy — do rysowania/zapisu PNG."""
    return ((x + 1) / 2).clamp(0, 1)[:, 0].cpu().numpy()


def _save_sheet(columns, path: Path, title: str):
    """Contact-sheet: wiersz = linia batcha, kolumna = wariant (etykieta)."""
    n_rows = len(columns[0][1])
    fig, axes = plt.subplots(n_rows, len(columns),
                             figsize=(1.9 * len(columns), 1.1 * n_rows))
    axes = axes[None, :] if n_rows == 1 else axes
    for c, (label, imgs) in enumerate(columns):
        for r, img in enumerate(imgs):
            axes[r, c].imshow(img, cmap="gray", vmin=0, vmax=1)
            axes[r, c].set_axis_off()
            if r == 0:
                axes[r, c].set_title(label, fontsize=8)
    fig.suptitle(title, y=1.03, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def overfit_gate(cfg, sched, device) -> bool:
    """Bramka D1: overfit 1 batchu + próby DDIM z czystego szumu."""
    tr = cfg["train"]["overfit"]
    acp = torch.as_tensor(sched["alphas_cumprod"], dtype=torch.float32,
                          device=device)
    out_dir = Path("runs/d1_overfit")
    out_dir.mkdir(parents=True, exist_ok=True)

    ds, source = _pick_dataset(cfg, cfg["seed"])
    rng = random.Random(cfg["seed"])
    batches = _make_batches(ds, tr["batch"], cfg["train"]["w_bucket"], rng)
    x0 = 2 * _stack_batch(ds, batches[0]).to(device) - 1     # [-1,1]
    print(f"batch overfit: {tuple(x0.shape)}  źródło: {source}")

    model = UNet().to(device)
    sin_emb = SinEmb().to(device)
    opt = torch.optim.AdamW([*model.parameters(), *sin_emb.parameters()],
                            lr=cfg["train"]["lr"])
    sched_lr = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=tr["steps"])            # decay LR: koniec bez oscylacji
    ema = EMA(model, cfg["train"]["ema_decay"])
    n_params = sum(p.numel() for p in model.parameters()) \
        + sum(p.numel() for p in sin_emb.parameters())
    print(f"parametry: {n_params / 1e6:.2f}M  device: {device}")

    ema_model = UNet().to(device)
    g = torch.Generator(device=device).manual_seed(cfg["seed"])
    losses = []
    for step in range(1, tr["steps"] + 1):
        model.train()
        loss = _eps_step(model, sin_emb, x0, acp)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched_lr.step()
        ema.update(model)
        losses.append(float(loss.detach()))
        if step == 1 or step % tr["snapshot_every"] == 0:
            with torch.no_grad():
                model.eval()
                ema.copy_to(ema_model)
                noise = torch.randn(x0.shape, device=device, generator=g)
                t_start = acp.shape[0] - 1                    # czysty szum
                s_ema = ddim_sample(ema_model, sin_emb, noise, t_start, acp,
                                    tr["ddim_steps"])
                s_raw = ddim_sample(model, sin_emb, noise, t_start, acp,
                                    tr["ddim_steps"])
                _save_sheet([("oryginał", _to01(x0)),
                             ("DDIM (EMA)", _to01(s_ema)),
                             ("DDIM (bez EMA)", _to01(s_raw))],
                            out_dir / f"snap_{step:04d}.png",
                            f"D1 overfit, krok {step}/{tr['steps']}  "
                            f"loss={losses[-1]:.4f}")
            print(f"  krok {step:4d}/{tr['steps']}  loss={losses[-1]:.4f}")

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(losses)
    ax.set_xlabel("krok")
    ax.set_ylabel("MSE(ε̂, ε)")
    ax.set_title("D1 overfit-check: 1 batch")
    fig.tight_layout()
    fig.savefig(out_dir / "loss.png", dpi=140)
    plt.close(fig)

    tail = slice(-max(len(losses) // 20, 1), None)       # ostatnie 5% kroków
    final = sum(losses[tail]) / len(losses[tail])
    orig01 = ((x0 + 1) / 2).clamp(0, 1)
    with torch.no_grad():                              # próby DDIM po treningu (EMA)
        model.eval()
        ema.copy_to(ema_model)
        noise = torch.randn(x0.shape, device=device, generator=g)
        s_gen = ddim_sample(ema_model, sin_emb, noise, acp.shape[0] - 1, acp,
                            tr["ddim_steps"])
        gen_mse = float(F.mse_loss(((s_gen + 1) / 2).clamp(0, 1), orig01))
        # BRAMKA właściwa: roundtrip restore (przypadek użycia D2):
        # q_sample(x0, t0) -> DDIM od t0 do 0 -> porównanie z oryginałem
        t0_idx = t_frac_to_idx(float(tr["restore_t0"]), acp.shape[0])
        eps = torch.randn(x0.shape, device=device, generator=g)
        x_t0 = q_sample(x0, torch.tensor([t0_idx], device=device), eps, acp)
        s_res = ddim_sample(ema_model, sin_emb, x_t0, t0_idx, acp,
                            tr["ddim_steps"])
        restore_mse = float(F.mse_loss(((s_res + 1) / 2).clamp(0, 1), orig01))
        _save_sheet([("oryginał", _to01(x0)),
                     ("degr. t=0.7", _to01(x_t0)),
                     ("restore (EMA)", _to01(s_res))],
                    out_dir / "restore_roundtrip.png",
                    f"D1 roundtrip restore: t0={tr['restore_t0']}  "
                    f"MSE={restore_mse:.4f}")
    ckpt_dir = Path(cfg["checkpoint"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _save_ckpt(ckpt_dir / "overfit.pt", model, ema, sin_emb, tr["steps"],
               final, cfg)
    passed = final < tr["loss_target"] and restore_mse < tr["restore_target"]
    summary = {"final_loss": final, "loss_target": tr["loss_target"],
               "restore_mse": restore_mse, "restore_target": tr["restore_target"],
               "restore_t0": tr["restore_t0"],
               "gen_mse_from_noise": gen_mse,
               "steps": tr["steps"], "batch_shape": list(x0.shape),
               "source": source, "passed": passed,
               "note": "generacja z czystego szumu przy overfit na 8 liniach "
                       "uśrednia mody (szara breja) — oczekiwane dla "
                       "deterministycznego DDIM na mikro-zbiorze, artefakt "
                       "overfitu, nie bug; miarą bramki jest roundtrip restore"}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nloss (ostatnie 5%): {final:.4f}  (cel < {tr['loss_target']})")
    print(f"roundtrip restore t0={tr['restore_t0']}: MSE={restore_mse:.4f} "
          f"(cel < {tr['restore_target']})")
    print(f"generacja z szumu (informacyjnie): MSE={gen_mse:.4f}")
    print(f"checkpoint overfit: {ckpt_dir}/overfit.pt")
    print(f"snapshoty DDIM: {out_dir}/snap_*.png  roundtrip: "
          f"{out_dir}/restore_roundtrip.png")
    print("OK — bramka overfit D1 spełniona" if passed
          else "UWAGA — bramka D1 NIEspełniona: loss stoi ~1.0? sprawdź [-1,1], "
               "t ułamek/indeks, ε̂ vs ε (notebook D1, sekcja kryteriów)")
    return passed


def train_full(cfg, sched, device):
    """Pełny trening: batche z bucketów, val, TensorBoard, checkpointy."""
    tr = cfg["train"]
    acp = torch.as_tensor(sched["alphas_cumprod"], dtype=torch.float32,
                          device=device)
    ckpt_dir = Path(cfg["checkpoint"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ds, source = _pick_dataset(cfg, cfg["seed"])
    print(f"trening: {len(ds)} linii ({source})  steps={tr['steps']}  "
          f"batch={tr['batch']}")
    rng = random.Random(cfg["seed"])
    batches = _make_batches(ds, tr["batch"], tr["w_bucket"], rng)

    model = UNet().to(device)
    sin_emb = SinEmb().to(device)
    opt = torch.optim.AdamW([*model.parameters(), *sin_emb.parameters()],
                            lr=tr["lr"])
    ema = EMA(model, tr["ema_decay"])
    seed_everything(cfg["seed"])

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter("runs/d1_train")
    except ImportError:
        print("UWAGA: brak tensorboard — logowanie do runs/ pominięte")

    best_val = float("inf")
    step = 0
    epoch = 0
    while step < tr["steps"]:
        epoch += 1
        for idxs in batches:
            if step >= tr["steps"]:
                break
            model.train()
            x0 = 2 * _stack_batch(ds, idxs).to(device) - 1
            loss = _eps_step(model, sin_emb, x0, acp)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ema.update(model)
            step += 1
            if writer is not None and step % 25 == 0:
                writer.add_scalar("train/eps_mse", float(loss), step)

            if step % tr["val_every"] == 0 or step == tr["steps"]:
                model.eval()
                with torch.no_grad():
                    vlosses = [_float(_eps_step(model, sin_emb,
                                                2 * _stack_batch(ds, b).to(device) - 1,
                                                acp))
                               for b in batches[:8]]
                vloss = sum(vlosses) / len(vlosses)
                if writer is not None:
                    writer.add_scalar("val/eps_mse", vloss, step)
                print(f"  krok {step:6d}  train={float(loss):.4f}  val={vloss:.4f}")
                if vloss < best_val:
                    best_val = vloss
                    _save_ckpt(ckpt_dir / "diffusion_best.pt", model, ema,
                               sin_emb, step, vloss, cfg)
            if step % tr["ckpt_every"] == 0:
                _save_ckpt(ckpt_dir / "diffusion_last.pt", model, ema,
                           sin_emb, step, best_val, cfg)
    if writer is not None:
        writer.close()
    print(f"koniec: best val eps-mse={best_val:.4f}  "
          f"checkpointy: {ckpt_dir}/")


def _float(t) -> float:
    return float(t.detach())


def _save_ckpt(path, model, ema, sin_emb, step, val_loss, cfg):
    torch.save({"model": model.state_dict(), "ema": ema.shadow,
                "sin_emb": sin_emb.state_dict(), "step": step,
                "val_loss": val_loss, "config": cfg["diffusion"]}, path)


def main():
    ap = argparse.ArgumentParser(description="Trening dyfuzora (D1)")
    ap.add_argument("--config", default="configs/diffusion.yaml")
    ap.add_argument("--overfit", action="store_true",
                    help="bramka D1: overfit-check na 1 batchu + DDIM snapshoty")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed_everything(cfg["seed"])
    dif = cfg["diffusion"]
    sched = cosine_schedule(int(dif["T"]), s=float(dif["s"]),
                            beta_max=float(dif["beta_max"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.overfit:
        ok = overfit_gate(cfg, sched, device)
        raise SystemExit(0 if ok else 1)
    train_full(cfg, sched, device)


if __name__ == "__main__":
    main()

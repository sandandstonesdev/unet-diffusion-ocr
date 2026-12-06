"""Trening U-Net detekcyjnego (S1): maski baseline'ów, BCE + Dice, EMA.

Detektor to TEN SAM U-Net co dyfuzor, ale wołany bez warunkowania czasem
(emb_dim=0, emb=None — sekcja 5a contracts.md). Cel: strona [0,1] -> mapa
p(baseline) per piksel. Strony i maski GT generuje data/renderer.py (S0):

- TRAIN on-the-fly: strony renderowane w locie, deterministycznie per step
  (rng z (seed, page_idx)) — każdy krok widzi świeżą kompozycję,
- VAL pre-render: val_pages stron z data/raw/val, SEED=1000 (stały — bramka
  porównywalna między przebiegami; hybryda decyzji S).

Loss: BCEWithLogits + Dice per-sample (1 − 2·inter/union po (1,2,3)).
Baseline to ~3-4% pikseli strony — bez Dice sieć uczy się przewidywać
wszędzie 0 (BCE ma to "tanie"). EMA jak tor D: walidacja i inferencja
na wagach ema. Checkpoint w formacie D1: {"model", "ema", "step",
"val_loss", "config"} (config = sekcja detect z yaml); detektor ma OSOBNY
katalog checkpoints/detect/ — nigdy nie dzieli wag z dyfuzorem.

Tryby:
- --overfit : BRAMKA S1 — pierwsze 2 strony val w kółko; warunek: val(EMA)
               < loss_target -> checkpoints/detect/overfit.pt + [OK],
               przekroczenie -> [FAIL] + SystemExit (nie łatać lossu po cichu),
- (domyślnie): pełny trening, val co val_every, najlepszy -> detect_best.pt.
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")           # polskie znaki w printach (Windows)

import argparse  # noqa: E402
import copy  # noqa: E402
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

from data.line_dataset import LineDataset  # noqa: E402
from data.renderer import render_page  # noqa: E402
from model.unet import UNet  # noqa: E402

VAL_SEED = 1000          # stały seed VAL (decyzja S1): bramka porównywalna
SYNTH_TEXTS = ["Zażółć gęślą jaźń", "Sed ut perspiciatis", "Pchnąć w tę łódź jeża",
               "Strzeżona zagroda", "Mężył dżdżysty krzew"]


def loss_detect(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """BCEWithLogits + Dice per-sample; kształty MUSZĄ być równe.

    Dice = 1 − 2·(inter+1e-6)/(union+1e-6), inter/union sumowane po osiach
    (1,2,3) — per sample; karze pustkę (logits −12 przy niepustej masce
    daje ~1 z samego Dice) i nagradza pokrycie.
    """
    if logits.shape != mask.shape:
        raise ValueError(f"kształty muszą być równe: {tuple(logits.shape)} "
                         f"vs {tuple(mask.shape)}")
    bce = F.binary_cross_entropy_with_logits(logits, mask)
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, logits.dim()))
    inter = (probs * mask).sum(dim=dims)
    union = probs.sum(dim=dims) + mask.sum(dim=dims)
    dice = 1 - 2 * (inter + 1e-6) / (union + 1e-6)
    return bce + dice.mean()


def detect_proba(model: torch.nn.Module, page: torch.Tensor) -> torch.Tensor:
    """Strona (1,H,W) [0,1] -> mapa p (H,W) [0,1]; eval + no_grad + sigmoid."""
    if page.dim() != 3:
        raise ValueError(f"strona musi mieć 3 osie (1,H,W), ma {page.dim()}")
    was_training = model.training
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(page.unsqueeze(0)))[0, 0]
    if was_training:
        model.train()
    return prob


class EMA:
    """Średnia wykładnicza wag; inferencja na EMA, nie na surowych wagach
    (identyczna jak train_unet.py — tor D)."""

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


def _load_font(size: int = 22):
    """DejaVuSans z systemu albo z bundle matplotlib (jak train_unet.py)."""
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        pass
    try:
        font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        return ImageFont.truetype(str(font), size)
    except Exception:
        return ImageFont.load_default()


def _synth_pool(n=24):
    """Linie PIL -> [(1,32,W) [0,1]] — fallback bez data/raw (jak tor D)."""
    pool = []
    for i in range(n):
        w = 160 + 14 * i
        im = Image.new("L", (w, 32), 255)
        ImageDraw.Draw(im).text((6, 2), SYNTH_TEXTS[i % len(SYNTH_TEXTS)],
                                fill=30, font=_load_font())
        pool.append(torch.from_numpy(
            np.asarray(im, dtype=np.float32) / 255.0).unsqueeze(0))
    return pool


def _pick_pool(cfg: dict, limit: int) -> tuple[list, str]:
    """Pula linii (1,32,W): train → val → syntetyczne (deterministycznie)."""
    for key, label in [("raw_train", "train"), ("raw_val", "VAL (fallback!)")]:
        root = Path(cfg["paths"][key])
        if root.exists() and list(root.glob("*.png")):
            ds = LineDataset(str(root))
            idx = sorted(random.Random(int(cfg["seed"])).sample(
                range(len(ds)), min(len(ds), limit)))
            return [ds[i]["image"] for i in idx], f"{root} ({label})"
    return _synth_pool(), "SYNTETYCZNE (brak data/raw/{train,val})"


def _render_batch(pool, seed: int, page_idx0: int, batch: int, params: dict):
    """Batch stron od page_idx0 -> (x, mask) (B,1,H,W) [0,1] na CPU."""
    pages = [render_page(pool, seed=seed, page_idx=page_idx0 + j, **params)
             for j in range(batch)]
    x = torch.stack([p["page"] for p in pages])
    m = torch.stack([p["mask"] for p in pages])
    return x, m


def _val_loss(model, ema, val_data, batch: int, device) -> float:
    """Loss na pre-renderowanych stronach VAL, na wagach EMA (deepcopy modelu).

    val_data = (x, m): stackowane tensory (N,1,H,W) [0,1].
    """
    x_all, m_all = val_data
    ema_model = copy.deepcopy(model)
    ema_model.load_state_dict(ema.shadow)
    ema_model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, x_all.shape[0], batch):
            x, m = x_all[s:s + batch], m_all[s:s + batch]
            logits = ema_model(x.to(device))
            total += float(loss_detect(logits, m.to(device))) * x.shape[0]
            n += x.shape[0]
    return total / n


def _save_ckpt(path: Path, model, ema, step: int, val_loss: float, cfg: dict):
    torch.save({"model": model.state_dict(), "ema": ema.shadow, "step": step,
                "val_loss": val_loss, "config": cfg["detect"]}, path)


def _train_loop(model, opt, ema, pool, val_data, steps: int, batch: int,
                val_every: int, device, seed: int, params: dict,
                fixed_pages=None):
    """Pętla treningu; fixed_pages=(x,m) = bramka overfit (te same strony)."""
    losses = []
    for step in range(1, steps + 1):
        model.train()
        if fixed_pages is not None:
            x, m = fixed_pages
        else:
            x, m = _render_batch(pool, seed, (step - 1) * batch, batch, params)
        logits = model(x.to(device))
        loss = loss_detect(logits, m.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.update(model)
        losses.append(float(loss.detach()))
        if step == 1 or step % val_every == 0 or step == steps:
            vloss = _val_loss(model, ema, val_data, batch, device)
            print(f"  krok {step:5d}/{steps}  train={losses[-1]:.4f}  "
                  f"val(EMA)={vloss:.4f}")
    return losses


def overfit_gate(cfg, d, device) -> bool:
    """Bramka S1: overfit na pierwszych 2 stronach val; val(EMA) < loss_target."""
    ov = d["overfit"]
    params = {k: d[k] for k in ("page_h", "page_w", "margin", "slot_min",
                                "slot_max", "max_lines", "rotation_deg")}
    pool, source = _pick_pool(cfg, int(d["pool_limit"]))
    n_val = int(ov["batch"])
    xs, ms = [], []
    for i in range(n_val):
        x, m = _render_batch(pool, VAL_SEED, i, 1, params)
        xs.append(x)
        ms.append(m)
    fixed_pages = (torch.cat(xs), torch.cat(ms))
    val_data = fixed_pages                    # bramka: val = te same 2 strony
    print(f"overfit: {n_val} strony val (seed={VAL_SEED})  źródło puli: {source}")

    model = UNet(emb_dim=0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(ov["lr"]))
    ema = EMA(model, float(ov["ema_decay"]))
    losses = _train_loop(model, opt, ema, pool, val_data, int(ov["steps"]),
                         int(ov["batch"]), int(ov["val_every"]), device,
                         int(cfg["seed"]), params, fixed_pages=fixed_pages)

    out_dir = Path("runs/s1_overfit")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(losses)
    ax.set_xlabel("krok")
    ax.set_ylabel("BCE + Dice")
    ax.set_title("S1 overfit-check: 2 strony val")
    fig.tight_layout()
    fig.savefig(out_dir / "loss.png", dpi=140)
    plt.close(fig)

    final = _val_loss(model, ema, val_data, int(ov["batch"]), device)
    target = float(ov["loss_target"])
    ckpt_dir = Path("checkpoints/detect")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _save_ckpt(ckpt_dir / "overfit.pt", model, ema, int(ov["steps"]), final, cfg)
    passed = final < target
    summary = {"final_val_ema": final, "loss_target": target, "passed": passed,
               "steps": int(ov["steps"]), "batch": int(ov["batch"]),
               "val_seed": VAL_SEED, "source": source,
               "ckpt": str(ckpt_dir / "overfit.pt")}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nval(EMA) = {final:.4f}  (cel < {target})")
    if passed:
        print("[OK] — bramka S1 spełniona; checkpoint: "
              f"{ckpt_dir}/overfit.pt  (artefakty: {out_dir}/)")
    else:
        print("[FAIL] — bramka S1 NIEspełniona. Sprawdź (nie łatw lossu po cichu):")
        print("  - czy maski VAL są niepuste (render_page, val_pages z seedem "
              f"{VAL_SEED})?")
        print("  - czy Dice nie jest zdominowany przez BCE (skala logits)?")
        print("  - czy lr/steps z configs/diffusion.yaml::detect.overfit "
              "wystarczają (loss stoi — zwiększ steps w configu)?")
        raise SystemExit(1)
    return passed


def train_full(cfg, d, device):
    """Pełny trening: on-the-fly render, val pre-render, detect_best.pt."""
    tr = d["train"]
    params = {k: d[k] for k in ("page_h", "page_w", "margin", "slot_min",
                                "slot_max", "max_lines", "rotation_deg")}
    pool, source = _pick_pool(cfg, int(d["pool_limit"]))
    print(f"trening: pula {len(pool)} linii ({source})  steps={tr['steps']}  "
          f"batch={tr['batch']}")
    xs, ms = [], []
    for i in range(int(d["val_pages"])):
        x, m = _render_batch(pool, VAL_SEED, i, 1, params)
        xs.append(x)
        ms.append(m)
    val_data = (torch.cat(xs), torch.cat(ms))

    model = UNet(emb_dim=0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr["lr"]))
    ema = EMA(model, float(tr["ema_decay"]))
    best = float("inf")
    for step in range(1, int(tr["steps"]) + 1):
        model.train()
        x, m = _render_batch(pool, int(cfg["seed"]), (step - 1) * int(tr["batch"]),
                            int(tr["batch"]), params)
        logits = model(x.to(device))
        loss = loss_detect(logits, m.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.update(model)
        if step == 1 or step % int(tr["val_every"]) == 0 \
                or step == int(tr["steps"]):
            vloss = _val_loss(model, ema, val_data, int(tr["batch"]), device)
            print(f"  krok {step:6d}/{tr['steps']}  train={float(loss):.4f}  "
                  f"val(EMA)={vloss:.4f}")
            if vloss < best:
                best = vloss
                ckpt_dir = Path("checkpoints/detect")
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                _save_ckpt(ckpt_dir / "detect_best.pt", model, ema, step,
                           vloss, cfg)
                print("    nowy najlepszy -> checkpoints/detect/detect_best.pt")
    print(f"koniec: best val(EMA)={best:.4f}  "
          "checkpointy: checkpoints/detect/")


def main():
    ap = argparse.ArgumentParser(description="Trening detektora linii (S1)")
    ap.add_argument("--config", default="configs/diffusion.yaml")
    ap.add_argument("--overfit", action="store_true",
                    help="bramka S1: overfit na 2 stronach val, val(EMA) < cel")
    ap.add_argument("--device", default="",
                    help="cuda/cpu (default: auto — cuda jeśli dostępna)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    d = cfg["detect"]
    random.seed(int(cfg["seed"]))
    np.random.seed(int(cfg["seed"]))
    torch.manual_seed(int(cfg["seed"]))
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    if args.overfit:
        overfit_gate(cfg, d, device)
    else:
        train_full(cfg, d, device)


if __name__ == "__main__":
    main()

"""Restauracja SDEdit (D2): q_sample do t0 -> DDIM do 0 + brama skip.

Kontrakt (docs/contracts.md, sekcja 6): wejście i wyjście to (1, 32, W)
float32 [0,1]; W przelotowa (padding z prawej robi dopiero collate CRNN —
restaurator go nie dotyka). Wnętrze dyfuzora pracuje w [-1,1]; konwersje
zamknięte tutaj, na brzegach.

Brama/skip: t0 w {None, <= 0} = "linia nie wymaga restauracji" -> przelot
bajtowo identyczny (x.clone()), dyfuzor nie jest ruszany. Kryteria wyższego
poziomu (np. confidence CRNN) są poza tym modułem — o decyzji decyduje
caller, podając jawne t0.

Polityka seeda epsilona (determinizm pod pętlę ΔCER w D3):
derive_seed(base, line_id) = sha256("{base}:{line_id}") % 2^31. Ten sam
(base, line_id) -> ten sam wynik niezależnie od kolejności wołań; różne
line_id -> niezależne epsilony.

To jest INFERENCJA: wagi zamrożone (zawsze ckpt["ema"], nigdy ckpt["model"]),
model.eval() + torch.no_grad(), zero gradientów.
"""

import hashlib
from pathlib import Path

import torch
import yaml
from torch import Tensor

from configs.schedule import cosine_schedule, q_sample, t_frac_to_idx
from model.ddim import ddim_sample
from model.time_embed import SinEmb
from model.unet import UNet

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "diffusion.yaml"
_CKPT_REQUIRED = ("ema", "sin_emb", "config")


def derive_seed(base: int, line_id: str | None) -> int:
    """Seed epsilona per linia: sha256("{base}:{line_id}") % 2^31.

    line_id=None -> baza wprost (bez hasza). Ten sam (base, line_id) daje
    ten sam seed; różne line_id daje niezależne epsilony.
    """
    if line_id is None:
        return int(base)
    digest = hashlib.sha256(f"{base}:{line_id}".encode()).hexdigest()
    return int(digest, 16) % 2**31


def check_line(x: Tensor, name: str = "x") -> Tensor:
    """Walidacja wejścia: tylko (1, 32, W) float32 [0,1] — jedna linia.

    4 osie NIE są ściskane po cichu — restore dostaje jedną linię (z dewarpu
    albo loadera); batch jest rolą collate CRNN, nie restauratora.
    Zwraca tensor w float32 — jeśli wejście było w innym typie, konwertujemy.
    """
    if not isinstance(x, Tensor):
        raise TypeError(f"{name}: oczekiwano torch.Tensor, dostałem {type(x).__name__}")
    if x.dim() == 4:
        raise ValueError(
            f"{name}: oczekiwano (1, 32, W), dostałem 4 osie {tuple(x.shape)} — "
            "restore woła się per linia; batch (B, 1, 32, W) robi collate CRNN")
    if x.dim() != 3 or x.shape[0] != 1 or x.shape[1] != 32 or x.shape[2] < 1:
        raise ValueError(
            f"{name}: oczekiwano (1, 32, W) float32 [0,1], dostałem {tuple(x.shape)}")
    return x.float()


def _load_ckpt(ckpt) -> tuple[dict, str | None]:
    """Checkpoint ze ścieżki (torch.load) albo gotowy dict; (raw, path)."""
    if isinstance(ckpt, (str, Path)):
        path = Path(ckpt)
        if not path.is_file():
            raise FileNotFoundError(
                f"brak checkpointu dyfuzora: {path} — wytrenuj najpierw: "
                "python train_unet.py --overfit (albo pełny trening)")
        return torch.load(path, map_location="cpu", weights_only=True), str(path)
    return ckpt, None


class Restorer:
    """Restauracja SDEdit: q_sample(x, t0) -> DDIM (eta=0) od t0 do 0.

    Ładowany RAZ, wołany wielokrotnie (bramka D2, pętla ΔCER w D3).
    Harmonogram buduje z ckpt["config"] (T, s, beta_max), NIE z bieżącego
    yaml — checkpoint ma być odporny na późniejsze edycje configu.
    """

    def __init__(self, ckpt, ddim_steps: int = 50, seed: int = 42,
                 device: str | torch.device | None = "cpu"):
        raw, path = _load_ckpt(ckpt)
        missing = [k for k in _CKPT_REQUIRED if k not in raw]
        if missing:
            raise ValueError(
                f"checkpoint dyfuzora bez wymaganych kluczy: {missing} — "
                'oczekiwano ckpt z train_unet.py: {"model", "ema", "sin_emb", '
                '"config"}; dotrenuj: python train_unet.py --overfit')
        dcfg = raw["config"]
        self.T = int(dcfg["T"])
        sched = cosine_schedule(self.T, s=float(dcfg.get("s", 0.008)),
                                beta_max=float(dcfg.get("beta_max", 0.999)))
        self.device = torch.device(device if device is not None else "cpu")
        self.acp = torch.as_tensor(sched["alphas_cumprod"], dtype=torch.float32,
                                   device=self.device)
        self.model = UNet()
        self.model.load_state_dict(raw["ema"])     # inferencja ZAWSZE na ema
        self.sin_emb = SinEmb(T=self.T)
        self.sin_emb.load_state_dict(raw["sin_emb"])
        self.model.to(self.device).eval()
        self.sin_emb.to(self.device).eval()
        self.ddim_steps = int(ddim_steps)
        self.seed = int(seed)
        self.ckpt_path = path
        self.ckpt_sha256 = (hashlib.sha256(Path(path).read_bytes()).hexdigest()
                            if path else None)

    @torch.no_grad()
    def restore(self, x: Tensor, t0: float | None, seed: int | None = None,
                line_id: str | None = None) -> Tensor:
        """in: (1, 32, W) [0,1]  ->  out: (1, 32, W) [0,1].

        t0 w {None, <= 0}: brama skip — przelot bajtowo identyczny.
        t0 w (0, 1]: SDEdit — q_sample do t0, potem DDIM do 0.
        seed=None -> baza z konstruktora (z configu); epsilon zależny od
        line_id (patrz derive_seed) — determinizm per linia.
        """
        if t0 is None or t0 <= 0:
            return x.clone()
        if not 0 < t0 <= 1:
            raise ValueError(f"t0 poza (0, 1]: {t0} — skip to t0=None albo <= 0")
        x = check_line(x)
        base = self.seed if seed is None else int(seed)
        g = torch.Generator(device=self.device).manual_seed(
            derive_seed(base, line_id))
        x4 = (2 * x - 1).unsqueeze(0).to(self.device)     # (1,1,32,W), [-1,1]
        eps = torch.randn(x4.shape, generator=g, device=self.device)
        t0_idx = t_frac_to_idx(float(t0), self.T)
        xt = q_sample(x4, torch.tensor([t0_idx], device=self.device), eps, self.acp)
        out = ddim_sample(self.model, self.sin_emb, xt, t0_idx, self.acp,
                          self.ddim_steps)
        out = ((out[0] + 1) / 2).clamp(0, 1)               # [-1,1] -> [0,1]
        return out.to(x.device)


_RESTORER_CACHE: dict[tuple, Restorer] = {}


def _restore_cfg(config: str | Path | None) -> dict:
    path = Path(config) if config is not None else DEFAULT_CONFIG
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return cfg.get("restore") or {}


def get_restorer(ckpt=None, ddim_steps=None, seed=None, device=None,
                 config: str | Path | None = None) -> Restorer:
    """Restorer z cache po (ckpt, ddim_steps, device) — pętla D3 nie
    przeładowuje wag.

    Wartości None są czytane z sekcji "restore" w configs/diffusion.yaml;
    gdy wszystko podane jawnie, config nie jest czytany wcale (testy bez
    repo-configu i bez checkpoints/).
    """
    if ckpt is None or ddim_steps is None or seed is None:
        rcfg = _restore_cfg(config)
        ckpt = rcfg["ckpt"] if ckpt is None else ckpt
        ddim_steps = rcfg["ddim_steps"] if ddim_steps is None else ddim_steps
        seed = rcfg.get("seed", 42) if seed is None else seed
    key = (str(Path(ckpt)), int(ddim_steps), str(device or "cpu"))
    if key not in _RESTORER_CACHE:
        _RESTORER_CACHE[key] = Restorer(ckpt, ddim_steps=ddim_steps, seed=seed,
                                        device=device)
    return _RESTORER_CACHE[key]


def restore(degraded: Tensor, t0: float | None = None, *, ckpt=None,
            seed: int | None = None, line_id: str | None = None,
            ddim_steps=None, device=None,
            config: str | Path | None = None) -> Tensor:
    """Cienka funkcja modułowa (sygnatura z README) — patrz Restorer.restore.

    ckpt=None -> sekcja "restore" z configs/diffusion.yaml; instancje
    Restorer są cache'owane, więc wołanie w pętli jest tanie.
    """
    r = get_restorer(ckpt=ckpt, ddim_steps=ddim_steps, seed=seed, device=device,
                     config=config)
    return r.restore(degraded, t0, seed=seed, line_id=line_id)

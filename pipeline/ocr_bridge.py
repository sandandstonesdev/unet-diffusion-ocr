"""Mostek do crnn-ocr (D3): czytanie linii TYM SAMYM recognizerem co w produkcji.

Zależność zewnętrzna: repo crnn-ocr (github.com/sandandstonesdev/crnn-ocr)
sklonowane OBOK jako ../crnn-ocr, z checkpoints/best.pt (dict: "model",
"itos", "epoch", "val"). NIE kopiujemy żadnej logiki CRNN — importujemy ją:
build_model_from_ckpt, charset_from_ckpt (predict.py), greedy_decode
(decoding/greedy.py), cer (metrics.py, rapidfuzz).

Pułapka importu: oba repo mają pakiety "data" i "model". Import crnn-ocr
idzie więc z tymczasową podmianą sys.modules/sys.path: podczas ładowania
moduły crnn-ocr widzą SWOJE data/model/decoding, a po załadowaniu nasze
pakiety wracają. Załadowane obiekty (klasa CRNN, greedy_decode, cer) trzymają
się w namespace tego modułu i działają dalej bez sys.path.
"""

import importlib
import sys
from pathlib import Path

import torch
from torch import Tensor

from pipeline.restore import check_line

DEFAULT_CRNN_REPO = Path(__file__).resolve().parents[1].parent / "crnn-ocr"
_CLASH_TOPS = ("data", "model", "decoding")     # nazwy pakietów w OBU repo
_CRNN_CACHE: dict[str, tuple] = {}


def _import_crnn(repo: Path):
    """(predict, metrics, greedy) z crnn-ocr — raz na proces, z cache."""
    repo = Path(repo).resolve()
    if not repo.is_dir():
        raise FileNotFoundError(
            f"brak repo crnn-ocr: {repo} — sklonuj je OBOK tego repo: "
            f"git clone https://github.com/sandandstonesdev/crnn-ocr {repo} "
            "(potem wytrenuj tam CRNN: checkpoints/best.pt)")
    key = str(repo)
    if key in _CRNN_CACHE:
        return _CRNN_CACHE[key]

    # podmiana sys.modules: crnn-ocr widzi swoje data/model/decoding,
    # nasze pakiety (już załadowane) wracają po imporcie
    ours = {n: m for n, m in list(sys.modules.items())
            if n.split(".")[0] in _CLASH_TOPS}
    for n in ours:
        del sys.modules[n]
    sys.path.insert(0, key)
    try:
        predict = importlib.import_module("predict")
        metrics = importlib.import_module("metrics")
        greedy = importlib.import_module("decoding.greedy")
    finally:
        sys.path.remove(key)
        for n in [n for n in list(sys.modules)
                  if n.split(".")[0] in _CLASH_TOPS or n in ("predict",
                                                             "metrics")]:
            del sys.modules[n]
        sys.modules.update(ours)
    _CRNN_CACHE[key] = (predict, metrics, greedy)
    return _CRNN_CACHE[key]


class OCRReader:
    """CRNN z crnn-ocr: ładuje RAZ best.pt, wołany per linia (eval + no_grad).

    read(line: (1, 32, W) float32 [0,1]) -> str: unsqueeze do (1, 1, 32, W)
    -> model -> logits.cpu() -> greedy_decode. Metadane checkpointu (epoch,
    val, itos) w atrybutach — do summary ΔCER.
    """

    def __init__(self, repo: str | Path = DEFAULT_CRNN_REPO,
                 ckpt: str | Path | None = None,
                 device: str | torch.device | None = None):
        repo = Path(repo)
        ckpt_path = (Path(ckpt) if ckpt is not None
                     else repo / "checkpoints" / "best.pt")
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"brak checkpointu CRNN: {ckpt_path} — wytrenuj CRNN "
                "w crnn-ocr (tam: checkpoints/best.pt)")
        self.repo = repo
        self.ckpt_path = ckpt_path
        self.device = torch.device(device if device is not None else
                                  ("cuda" if torch.cuda.is_available()
                                   else "cpu"))
        predict, _, _ = _import_crnn(repo)
        raw = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model = predict.build_model_from_ckpt(raw, self.device)
        self.charset = predict.charset_from_ckpt(raw)
        self.itos = list(self.charset.itos)
        self.epoch = raw.get("epoch")
        self.val = raw.get("val")

    @torch.no_grad()
    def read(self, line: Tensor) -> str:
        x = check_line(line).unsqueeze(0)          # (1, 1, 32, W)
        logits = self.model(x.to(self.device))     # (1, T, C)
        _, _, greedy = _import_crnn(self.repo)
        return greedy.greedy_decode(logits.cpu(), self.charset)[0]


def cer(ref: str, hyp: str, repo: str | Path = DEFAULT_CRNN_REPO) -> float:
    """CER z crnn-ocr/metrics.py — jedno źródło definicji (rapidfuzz).

    repo: fallback DEFAULT_CRNN_REPO, gdy OCRReader nie był budowany;
    evaluate.py przekazuje jawne d3.crnn_repo z configu.
    """
    _, metrics, _ = _import_crnn(repo)
    return float(metrics.cer(ref, hyp))

"""Dewarp (S3): właściciel konwencji [0,1] float32 i H=32.

Model-free: linia bazowa wyznaczana z ATRAMENTU wycinka (nie z detekcji),
potem prostowanie i pasmo — zwykły kod, zero uczenia. Wzór resize'u z
LineDataset (crnn-ocr): W = max(4, round(w·32/h)) — jedno źródło prawdy
konwencji obrazka (docs/contracts.md, sekcje 1 i 6).

Kroki:
1. estymacja baseline: per kolumna NAJNIŻSZY ciemny piksel (<200 uint8 =
   podstawa znaków ≈ baseline typograficzny), robust prosta y = a + b·x
   (polyfit, odrzut residuów > max(3, percentyl 90), refit); min 4 kolumny
   z atramentem, brak -> fallback środek wycinka,
2. kąt nachylenia ang = atan2(b, 1); |ang| >= 0.05° -> obrót wycinka
   prostujący (PIL BILINEAR, fillcolor=255). Znak: slope b > 0 = linia
   schodzi w prawo (y w dół), prostuje obrót CCW o +ang w konwencji PIL
   (rotate(+deg)) — zweryfikowane testem prostowania,
3. pasmo [y_mid−26, y_mid+6] (BAND_ABOVE/BAND_BELOW z data/renderer.py)
   clamp do wycinka; degenerat (<4px) -> środek, wys. 32; resize do H=32
   wzorem loadera, /255 -> (1, 32, W) float32 [0,1].
"""

import math

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from data.renderer import BAND_ABOVE, BAND_BELOW

from .detect import DetectedLine

INK_THRESHOLD = 200        # uint8: piksel < 200 = atrament
MIN_INK_COLS = 4           # min kolumn z atramentem do fitu prostej
MIN_ANGLE = 0.05           # stopnie: mniejsze nachylenie nie warte rotacji
MIN_BAND_H = 4             # poniżej tego pasmo jest degeneratem
TARGET_H = 32              # konwencja sekcji 1 (jak data/line_dataset.py)
MIN_W = 4                  # minimalna szerokość wyjściowa


def _fit_baseline(img: np.ndarray) -> tuple[float, float]:
    """Robust prosta y = a + b·x po dolnych pikselach atramentu per kolumna."""
    h, w = img.shape
    xs, ys = [], []
    for x in range(w):
        dark = np.nonzero(img[:, x] < INK_THRESHOLD)[0]
        if len(dark):
            xs.append(x)
            ys.append(int(dark[-1]))         # najniższy = podstawa znaków
    if len(xs) < MIN_INK_COLS:              # brak atramentu -> środek
        return (h - 1) / 2.0, 0.0
    xs_arr, ys_arr = np.asarray(xs, dtype=np.float64), \
        np.asarray(ys, dtype=np.float64)
    b, a = np.polyfit(xs_arr, ys_arr, 1)    # y = a + b·x
    resid = np.abs(ys_arr - (a + b * xs_arr))
    thr = max(3.0, float(np.percentile(resid, 90)))
    keep = resid <= thr                     # odrzut odstających kolumn
    if int(keep.sum()) >= 2:
        b, a = np.polyfit(xs_arr[keep], ys_arr[keep], 1)
    return float(a), float(b)


def dewarp(line: DetectedLine) -> Tensor:
    """SUROWY wycinek uint8 -> (1, 32, W) float32 [0,1] — kontrakt sekcji 1."""
    img = np.asarray(line.image)
    if img.dtype != np.uint8:
        raise TypeError(f"wycinek musi być uint8 (surowy skan), jest {img.dtype}"
                        " — normalizację [0,1] robi dopiero dewarp")
    if img.ndim != 2:
        raise ValueError(f"wycinek musi być (h, w), jest {img.shape}")
    h, w = img.shape

    a, b = _fit_baseline(img)
    ang = math.atan2(b, 1.0)
    if abs(ang) >= math.radians(MIN_ANGLE):
        img = np.asarray(Image.fromarray(img).rotate(
            math.degrees(ang), resample=Image.BILINEAR, fillcolor=255))
        h, w = img.shape
    y_mid = a + b * (w - 1) / 2.0           # wys. baseline'u po rotacji

    top = int(round(y_mid)) - BAND_ABOVE
    bot = int(round(y_mid)) + BAND_BELOW + 1
    top, bot = max(0, top), min(h, bot)
    if bot - top < MIN_BAND_H:              # degenerat: środek, wys. 32
        top = max(0, h // 2 - TARGET_H // 2)
        bot = min(h, top + TARGET_H)
    band = img[top:bot]

    hb, wb = band.shape
    w_out = max(MIN_W, int(round(wb * TARGET_H / hb)))   # wzór loadera
    fixed = Image.fromarray(band).resize((w_out, TARGET_H),
                                         resample=Image.BILINEAR)
    arr = np.asarray(fixed, dtype=np.float32) / 255.0    # dopiero tu [0,1]
    return torch.from_numpy(arr).unsqueeze(0)            # (1, 32, W)

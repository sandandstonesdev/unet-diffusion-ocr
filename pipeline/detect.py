"""Inference detekcji (S2): strona -> maska -> lista DetectedLine.

Kontrakt (docs/contracts.md, sekcja 6): splitter NIE skaluje i NIE
normalizuje — surowe wycinki skanu uint8 przechodzą do dewarpu, który jest
jedynym właścicielem konwencji [0,1]/H=32. Postprocessing v0: threshold,
connected components (BFS, czysty python), filtry szerokości/pikseli,
pasmo wokół komponentu (BAND_ABOVE/BAND_BELOW z data/renderer.py — jedno
źródło prawdy geometrii baseline'u).
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from data.renderer import BAND_ABOVE, BAND_BELOW


@dataclass
class DetectedLine:
    image: np.ndarray            # (h, w) uint8, surowy wycinek skanu
    bbox: tuple[int, int, int, int]   # (x, y, w, h) w przestrzeni strony
    baselines: tuple[int, int]   # (x_start, x_end) w przestrzeni strony
    score: float                 # confidence detekcji (0-1)
    truncated: bool              # linia dotyka brzegu strony


def _components(binary: np.ndarray) -> list[list[tuple[int, int]]]:
    """Connected components (BFS, 8-sąsiedztwo, czysty python — bez scipy)."""
    h, w = binary.shape
    seen = np.zeros((h, w), dtype=bool)
    comps = []
    for y0, x0 in zip(*np.nonzero(binary), strict=False):
        if seen[y0, x0]:
            continue
        comp, queue = [], deque([(int(y0), int(x0))])
        seen[y0, x0] = True
        while queue:
            y, x = queue.popleft()
            comp.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < h and 0 <= nx < w and binary[ny, nx]
                            and not seen[ny, nx]):
                        seen[ny, nx] = True
                        queue.append((ny, nx))
        comps.append(comp)
    return comps


def detect_lines(prob, page, score_min: float,
                 min_len_px: int) -> list[DetectedLine]:
    """Mapa p (H,W) [0,1] + SUROWA strona uint8 -> list[DetectedLine].

    Normalizację [0,1] robi dopiero dewarp — tutaj strona musi być uint8
    (inaczej TypeError). Sortowanie po (y, x) = kolejność czytania.
    """
    prob = np.asarray(prob, dtype=np.float32)
    page = np.asarray(page)
    if page.dtype != np.uint8:
        raise TypeError("strona musi być uint8 — normalizację robi dopiero "
                        f"dewarp (jest {page.dtype})")
    if prob.ndim != 2 or page.ndim != 2:
        raise ValueError(f"prob i page muszą być (H,W): {prob.shape} / "
                         f"{page.shape}")
    if prob.shape != page.shape:
        raise ValueError(f"prob i page muszą mieć ten sam kształt: "
                         f"{prob.shape} vs {page.shape}")
    h, w = prob.shape

    lines = []
    for comp in _components(prob >= score_min):
        if len(comp) < 4:                      # mikro-szumy
            continue
        ys = [p[0] for p in comp]
        xs = [p[1] for p in comp]
        x0, x1 = min(xs), max(xs)
        if x1 - x0 + 1 < min_len_px:          # za krótkie podobieństwa
            continue
        top = max(0, min(ys) - BAND_ABOVE)    # pasmo wokół komponentu
        bot = min(h, max(ys) + BAND_BELOW)    # (bot wyłącznie, jak wycinek)
        if bot - top < 8:                      # minimum 8px wysokości
            bot = min(h, top + 8)
            if bot - top < 8:
                top = max(0, bot - 8)
        score = float(np.mean([prob[p] for p in comp]))
        truncated = (x0 <= 0 or x1 >= w - 1 or top <= 0 or bot >= h)
        lines.append(DetectedLine(
            image=page[top:bot, x0:x1 + 1].copy(),   # SUROWY wycinek
            bbox=(x0, top, x1 - x0 + 1, bot - top),
            baselines=(x0, x1),               # (x_start, x_end) strony
            score=score,
            truncated=truncated))
    lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))   # kolejność czytania
    return lines

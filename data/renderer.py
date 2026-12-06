"""Renderer syntetycznych stron + masek GT (S0) — dane detektora linii.

Strona = białe tło (1.0) z wklejonymi 1:1 liniami (1,32,W) [0,1] z data/raw
(bez skalowania: 32 px linii pasuje do H=32 dewarpu), obrócona o theta ~
U(-rotation_deg, +rotation_deg). Maska GT = baseline per piksel (~3 px),
rysowany PO rotacji z jawnie transformowanych końców — bez interpolacji,
więć manifest i maska są zgodne co do piksela.

Transformacja punktu (y w dół): p' = c + R(θ)·(p − c), R = [[cos,sin],
[−sin,cos]] — ta sama dla atramentu (grid_sample, odwrotnie: source =
c + R(−θ)·(p − c)) i dla geometrii manifestu (końce baseline'u, rogi
bboxa). Test spójności rotacji (tests/test_s.py) łapie empirycznie błąd
znaku w R: w kolumnach x_start/x_end maska musi mieć atrament ≤2 px od
baseline_y z manifestu.

Determinizm: rng = np.random.default_rng([seed, page_idx]) — ta sama para
daje bajtowo identyczną stronę, maskę i manifest (rotacja przez F.grid_sample
na CPU). Konwencje i decyzje: docs/contracts.md sekcja 6 + docs/s_gate.md.
"""

import numpy as np
import torch
import torch.nn.functional as F

LINE_H = 32              # wysokość wklejanej linii (konwencja sekcji 1)
BASELINE_IN_LINE = 26     # y baseline'u wewnątrz 32px linii (= top + 26)
BAND_ABOVE = 26           # pasmo wycinka NAD baseline'em — importuje splitter S2
BAND_BELOW = 6            # pasmo POD baseline'em — importują S2 (i dewarp S3)
MASK_THICKNESS = 3        # grubość pasa baseline'u na masce GT (~2-3 px)


def _rng(seed: int, page_idx: int) -> np.random.Generator:
    """Deterministyczny rng per (seed, page_idx) — ta sama para = ten sam ciąg."""
    return np.random.default_rng([int(seed), int(page_idx)])


def _transform_point(px: float, py: float, theta: float,
                     cy: float, cx: float) -> tuple[float, float]:
    """p' = c + R(θ)·(p − c), y w dół, R = [[cos,sin],[−sin,cos]]."""
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dx, dy = px - cx, py - cy
    return cx + cos_t * dx + sin_t * dy, cy - sin_t * dx + cos_t * dy


def _rotate_page(page: torch.Tensor, theta: float) -> torch.Tensor:
    """Obrót strony (1,H,W) [0,1] o theta wokół środka; tło poza obrazem = biel.

    grid_sample mapuje piksel WYJŚCIOWY na źródło: source = c + R(−θ)·(p − c)
    (odwrotność transformacji punktów _transform_point). Białe tło (1.0) przy
    padding_mode="zeros" robiłby czarne rogi — dlatego rotujemy 1−page
    (tło = 0) i odwracamy z powrotem: poza obrazem 0 → 1 = biel.
    """
    _, h, w = page.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32), indexing="ij")
    dx, dy = xs - cx, ys - cy
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
    src_x = cx + cos_t * dx - sin_t * dy          # c + R(−θ)·(p − c)
    src_y = cy + sin_t * dx + cos_t * dy
    grid = torch.stack([2 * src_x / (w - 1) - 1,
                        2 * src_y / (h - 1) - 1], dim=-1).unsqueeze(0)
    inv = F.grid_sample((1 - page).unsqueeze(0), grid, mode="bilinear",
                        padding_mode="zeros", align_corners=True)
    return (1 - inv).squeeze(0).clamp(0, 1)


def render_page(lines, seed: int, page_idx: int, *, page_h: int, page_w: int,
                margin: int, slot_min: int, slot_max: int, max_lines: int,
                rotation_deg: float) -> dict:
    """Pula linii (1,32,W) [0,1] -> strona + maska GT + manifest.

    out: {"page": (1,page_h,page_w) float32 [0,1],
          "mask": (1,page_h,page_w) float32 {0,1} (baseline per piksel),
          "manifest": [{baselines=(x_start,x_end), baseline_y=(y_lewa,y_prawa),
                       bbox=(x,y,w,h), truncated}],
          "theta": radiany, "n_lines": int}
    """
    max_w = page_w - 2 * margin
    pool = []
    for ln in lines:
        if ln.dim() != 3 or ln.shape[1] != LINE_H:
            raise ValueError(f"linia musi być (1,{LINE_H},W), jest {tuple(ln.shape)}")
        if ln.shape[-1] <= max_w:
            pool.append(ln)
    if not pool:
        raise ValueError(f"brak linii o W <= strona−2·margin = {max_w}px")

    rng = _rng(seed, page_idx)
    theta = float(rng.uniform(-rotation_deg, rotation_deg) * np.pi / 180.0)

    # -- kompozycja PRZED rotacją: białe tło, linie wklejane od góry ---------
    page = torch.ones(1, page_h, page_w, dtype=torch.float32)
    rects = []                                   # (x, y_top, w) przed rotacją
    y = margin + int(rng.integers(0, 9))         # jitter startu 0..8
    while len(rects) < max_lines and y + LINE_H <= page_h - margin:
        ln = pool[int(rng.integers(0, len(pool)))]
        w = int(ln.shape[-1])
        x = margin + int(rng.integers(0, max_w - w + 1))    # jitter x
        page[0, y:y + LINE_H, x:x + w] = torch.minimum(
            page[0, y:y + LINE_H, x:x + w], ln[0])           # atrament = min
        rects.append((x, y, w))
        y += int(rng.integers(slot_min, slot_max + 1))       # slot = pitch linii

    page = _rotate_page(page, theta)

    # -- maska GT + manifest PO rotacji (z transformowanych punktów) --------
    cy, cx = (page_h - 1) / 2.0, (page_w - 1) / 2.0
    mask = torch.zeros(1, page_h, page_w, dtype=torch.float32)
    manifest = []
    for x, y_top, w in rects:
        by = y_top + BASELINE_IN_LINE
        ends = [_transform_point(x, by, theta, cy, cx),
                _transform_point(x + w - 1, by, theta, cy, cx)]
        ends.sort(key=lambda p: p[0])             # rysowanie zawsze w lewo→prawo
        (bx0, by0), (bx1, by1) = ends
        half = MASK_THICKNESS // 2
        x_lo = max(0, int(round(bx0)))
        x_hi = min(page_w - 1, int(round(bx1)))
        span = bx1 - bx0
        for xi in range(x_lo, x_hi + 1):
            t = (xi - bx0) / span if span > 0 else 0.0
            yb = by0 + (by1 - by0) * t
            yc = int(round(yb))
            for dy in range(-half, half + 1):
                if 0 <= yc + dy < page_h:
                    mask[0, yc + dy, xi] = 1.0

        corners = [_transform_point(cx0, cy0, theta, cy, cx)
                   for cx0, cy0 in ((x, y_top), (x + w - 1, y_top),
                                    (x, y_top + LINE_H - 1),
                                    (x + w - 1, y_top + LINE_H - 1))]
        xs_t = [p[0] for p in corners]
        ys_t = [p[1] for p in corners]
        bx_lo, bx_hi = max(0, int(np.floor(min(xs_t)))), \
            min(page_w, int(np.ceil(max(xs_t))))
        by_lo, by_hi = max(0, int(np.floor(min(ys_t)))), \
            min(page_h, int(np.ceil(max(ys_t))))
        truncated = (min(xs_t) <= 0 or max(xs_t) >= page_w - 1
                     or min(ys_t) <= 0 or max(ys_t) >= page_h - 1)
        manifest.append({
            "baselines": (int(round(bx0)), int(round(bx1))),
            "baseline_y": (float(by0), float(by1)),
            "bbox": (bx_lo, by_lo, bx_hi - bx_lo, by_hi - by_lo),
            "truncated": bool(truncated),
        })
    return {"page": page, "mask": mask, "manifest": manifest,
            "theta": theta, "n_lines": len(manifest)}

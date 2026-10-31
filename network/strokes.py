"""Training digits re-measured the way the Spectrum's drawing screen measures them.

The UCI 8x8 counts come from pen-written 32x32 bitmaps with thick strokes. The showcase's digits are drawn with the
cursor keys on a 16x16 grid, one cell wide, each diagonal step made of two orthogonal ones. So the original 32x32
bitmaps (optdigits-orig) are reduced to 16x16 (a cell is inked if any of its 2x2 pixels is), thinned to one cell
(Zhang-Suen), made 4-connected like a keyboard stroke, and counted exactly as the Spectrum counts the screen:
input = 4 x (inked cells in each 2x2 block), 0-16.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DATA = Path("data/optdigits")


def bitmaps(name: str) -> tuple[np.ndarray, np.ndarray]:
    lines = (DATA / name).read_text().splitlines()
    out, labels, i = [], [], 0
    while i < len(lines):
        block = lines[i:i + 32]
        if len(block) == 32 and all(len(r) == 32 and set(r) <= {"0", "1"} for r in block) and i + 32 < len(lines):
            out.append([[c == "1" for c in r] for r in block])
            labels.append(int(lines[i + 32]))
            i += 33
        else:
            i += 1
    return np.array(out), np.array(labels)


def thin(g: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a boolean image."""
    g = np.pad(g.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = [np.roll(np.roll(g, -dy, 0), -dx, 1) for dy, dx in
                 ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            b = sum(p)
            seq = p + [p[0]]
            a = sum(((seq[k] == 0) & (seq[k + 1] == 1)).astype(int) for k in range(8))
            c1 = p[0] * p[2] * (p[4] if step == 0 else p[6])
            c2 = p[2] * p[4] * p[6] if step == 0 else p[0] * p[4] * p[6]
            kill = (g == 1) & (b >= 2) & (b <= 6) & (a == 1) & (c1 == 0) & (c2 == 0)
            if kill.any():
                g[kill] = 0
                changed = True
        if not changed:
            return g[1:-1, 1:-1].astype(bool)


def four_connect(g: np.ndarray) -> np.ndarray:
    """Where two cells touch only at a corner, ink one of the two cells between them (a keyboard staircase)."""
    g = g.copy()
    h, w = g.shape
    for y in range(h - 1):
        for x in range(w):
            for dx in (-1, 1):
                if 0 <= x + dx < w and g[y, x] and g[y + 1, x + dx] and not g[y, x + dx] and not g[y + 1, x]:
                    g[y, x + dx] = True
    return g


def grid16(b: np.ndarray) -> np.ndarray:
    return four_connect(thin(b.reshape(16, 2, 16, 2).any(axis=(1, 3))))


def features(g: np.ndarray) -> np.ndarray:
    """The Spectrum's measure: 4 x inked cells in each 2x2 block of the 16x16 grid, row by row."""
    return 4 * g.reshape(8, 2, 8, 2).sum(axis=(1, 3)).reshape(64)


def dataset(name: str, shifts: bool = False, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    bm, y = bitmaps(name)
    grids = [grid16(b) for b in bm]
    xs, ys = [features(g) for g in grids], list(y)
    if shifts:  # people don't draw in exactly the same place: copies moved by one cell
        rng = np.random.default_rng(seed)
        for g, lab in zip(grids, y):
            for _ in range(2):
                dy, dx = rng.integers(-1, 2, 2)
                s = np.roll(np.roll(g, dy, 0), dx, 1)
                xs.append(features(s))
                ys.append(lab)
    return np.array(xs), np.array(ys)

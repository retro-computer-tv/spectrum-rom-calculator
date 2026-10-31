"""Real people's handwriting, redrawn the way the Spectrum's drawing screen draws it.

UCI "Pen-Based Recognition of Handwritten Digits" (Alpaydin & Alimoglu 1998, CC BY 4.0): 44 writers each wrote 250
digits on a tablet that sampled the pen every 100 ms. pendigits-orig keeps the raw trajectories with pen-up and
pen-down, and each sample's writer number (.COMMENT digit writer index): writers 1-30 in the .tra file, a different
14 people in the .tes file.

A trajectory becomes a keyboard drawing: scaled to a size a person would draw on the 16x16 grid, placed somewhere on
it, simplified into the straight runs a cursor makes (Douglas-Peucker), and joined cell by cell with 8-connected
steps (the drawing screen moves diagonally when two direction keys are held). Every random choice comes from a
seeded generator, so a set is reproducible.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DATA = Path("data/pendigits")
N = 16


def parse(name: str) -> list[dict]:
    """[{label, writer, strokes: [array (n, 2) of x, y with y down]}] from a UNIPEN file."""
    out, cur, pts, down = [], None, [], False
    for line in (DATA / name).read_text().splitlines():
        if line.startswith(".SEGMENT"):
            cur = {"label": int(line.split('"')[1]), "strokes": []}
            out.append(cur)
        elif line.startswith(".COMMENT") and cur is not None:
            cur["writer"] = int(line.split()[2])
        elif line.startswith(".PEN_DOWN"):
            pts, down = [], True
        elif line.startswith(".PEN_UP"):
            if pts:
                cur["strokes"].append(np.array(pts, float) * (1, -1))  # tablet y points up
            down = False
        elif down and line.strip():
            x, y = line.split()
            pts.append((int(x), int(y)))
    return out


def simplify(p: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker: the corners a person steering a cursor would keep."""
    if len(p) < 3 or tol <= 0:
        return p
    a, b = p[0], p[-1]
    d = b - a
    n = np.hypot(*d)
    r = p - a
    dist = np.abs(d[0] * r[:, 1] - d[1] * r[:, 0]) / n if n else np.hypot(r[:, 0], r[:, 1])
    i = int(np.argmax(dist))
    if dist[i] <= tol:
        return np.array([a, b])
    return np.vstack([simplify(p[:i + 1], tol)[:-1], simplify(p[i:], tol)])


def line8(a, b) -> list[tuple[int, int]]:
    """Cells from a to b, each an 8-neighbour of the last (both keys held makes a diagonal step)."""
    (x0, y0), (x1, y1) = a, b
    n = max(abs(x1 - x0), abs(y1 - y0))
    return [(int(round(x0 + (x1 - x0) * k / n)), int(round(y0 + (y1 - y0) * k / n))) for k in range(1, n + 1)]


def line4(a, b) -> list[tuple[int, int]]:
    """Cells from a to b, each a 4-neighbour of the last (one key at a time)."""
    out, cur = [], a
    for c in line8(a, b):
        if c[0] != cur[0] and c[1] != cur[1]:
            out.append((c[0], cur[1]))
        out.append(c)
        cur = c
    return out


def elbow(a, b) -> list[tuple[int, int]]:
    """Cells from a to b the way two held keys move the cursor: diagonally until one coordinate matches, then
    straight on."""
    (x, y), (x1, y1) = a, b
    out = []
    while (x, y) != (x1, y1):
        x += (x1 > x) - (x1 < x)
        y += (y1 > y) - (y1 < y)
        out.append((x, y))
    return out


def keyboard_points(sample: dict, rng: np.random.Generator, size=(9, 15), affine: bool = False) -> list:
    """The corners a person steers the cursor through: each stroke as a list of (x, y) grid cells, scaled to a
    height in `size` cells (aspect kept, width capped at the grid), placed at random, simplified (Douglas-Peucker).
    affine: also a random slant, tilt and squash (training only)."""
    strokes = sample["strokes"]
    if affine:
        a = np.radians(rng.uniform(-12, 12))
        m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array(
            [[rng.uniform(0.75, 1.25), rng.uniform(-0.3, 0.3)], [0, 1]])
        strokes = [st @ m.T for st in strokes]
    pts = np.vstack(strokes)
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1)
    h = rng.uniform(*size)
    s = min(min(h, N - 1) / span[1], (N - 1) / span[0])
    ext = span * s
    off = np.array([rng.uniform(0, max(N - 1 - ext[0], 0)), rng.uniform(0, max(N - 1 - ext[1], 0))])
    tol = rng.uniform(0.2, 0.8)
    out = []
    for st in strokes:
        q = simplify((st - lo) * s + off, tol)
        cells = [tuple(min(max(int(round(v)), 0), N - 1) for v in pt) for pt in q]
        out.append([c for i, c in enumerate(cells) if i == 0 or c != cells[i - 1]])
    return out


def keyboard(sample: dict, rng: np.random.Generator, size=(9, 15), diag: float | None = 1.0,
             affine: bool = False, elbows: bool = False) -> np.ndarray:
    """A 16x16 boolean drawing of the sample as someone would key it in: keyboard_points joined cell by cell,
    8-connected with probability `diag` per segment (else 4-connected; None: a random habit per drawing).
    elbows: some segments drawn diagonal-first (two keys held), a random share per drawing."""
    if diag is None:  # this writer's habit: from mostly one key at a time to mostly diagonals
        diag = rng.uniform(0.3, 1.0)
    p_elbow = rng.uniform(0, 1) if elbows else 0.0
    g = np.zeros((N, N), bool)
    for stroke in keyboard_points(sample, rng, size, affine):
        cells = [stroke[0]]
        for a, b in zip(stroke, stroke[1:]):
            if elbows and rng.random() < p_elbow:
                cells += elbow(a, b)
            else:
                cells += (line8 if rng.random() < diag else line4)(a, b)
        for x, y in cells:
            g[y, x] = True
    return g


def split(seed: int = 7) -> dict[str, list[dict]]:
    """Writer-disjoint sets: 24 of the 30 .tra writers train, the other 6 validate, the 14 .tes writers test."""
    tra, tes = parse("pendigits-orig.tra"), parse("pendigits-orig.tes")
    rng = np.random.default_rng(seed)
    val_writers = set(rng.choice(np.arange(1, 31), 6, replace=False).tolist())
    return {"train": [s for s in tra if s["writer"] not in val_writers],
            "val": [s for s in tra if s["writer"] in val_writers],
            "test": tes, "val_writers": sorted(val_writers)}


def render(samples: list[dict], copies: int = 1, seed: int = 1, **kw) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    gs, ys = [], []
    for s in samples:
        for _ in range(copies):
            gs.append(keyboard(s, rng, **kw))
            ys.append(s["label"])
    return np.array(gs), np.array(ys)

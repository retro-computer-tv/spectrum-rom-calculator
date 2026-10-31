"""The Spectrum's self-portrait: a ray-traced ZX Spectrum 48K, to be drawn by its own ROM's calculator.

This is the reference in Python (float64, pixel by pixel, the arithmetic the calculator version will do), used to
design the picture before porting it: the wedge-shaped body on a table, the forty rubber keys as a pattern on the
top face, the rainbow stripe, the shadow on the table. Brightness becomes black or white through the 8x8 ordered
dither; each 8x8 character cell takes one ink colour from the material at its centre (the Spectrum's attributes, so
the colour clashes are the machine's own).

Units are centimetres; the computer's own frame: x across (0-23.3), z front to back (0-14.4), y up; its top face
rises from 1.2 cm at the front to 2.9 cm at the back.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "evidence" / "portrait"

W, D = 23.3, 14.4                     # width, depth
Y0, SLOPE = 1.2, 0.118                # top face: y = Y0 + SLOPE z
KEY = dict(x0=2.2, z0=2.4, pitch=1.9, size=1.35, rows=4, cols=10, stagger=(0.0, 0.48, 0.95, 0.48))
STRIPE = dict(x0=13.5, x1=23.3, z1=2.0, width=1.15, slant=1.0)  # four bands, front right of the top face, wide
                                      # enough that each gets its own 8x8 colour cells
LIGHT = np.array([-0.45, 0.85, -0.3]) / np.linalg.norm([-0.45, 0.85, -0.3])
CAM = dict(pos=(-3.0, 15.0, -22.0), look=(12.6, 0.5, 6.5), fov=0.72)
COLOURS = {"table": (0, 7, 0), "body": (0, 7, 0), "key": (0, 7, 0), "red": (0, 2, 1), "yellow": (0, 6, 1),
           "green": (0, 4, 1), "cyan": (0, 5, 1)}  # (paper, ink, bright) per material: Spectrum attributes


def camera(w: int, h: int):
    p, look = np.array(CAM["pos"]), np.array(CAM["look"])
    f = look - p
    f /= np.linalg.norm(f)
    r = np.cross([0.0, 1.0, 0.0], f)
    r /= np.linalg.norm(r)
    u = np.cross(f, r)
    s = 2 * math.tan(CAM["fov"] / 2) / w
    return p, f, r * s, u * s


def box_hit(o, d):
    """Entry into the wedge (x in [0,W], z in [0,D], y in [0, Y0+SLOPE z]): (t, face) or (None, None)."""
    t0, t1, face = 0.0, 1e9, None
    planes = [((-1, 0, 0), 0.0, "left"), ((1, 0, 0), -W, "right"), ((0, 0, -1), 0.0, "front"),
              ((0, 0, 1), -D, "back"), ((0, -1, 0), 0.0, "bottom"), ((0, 1, -SLOPE), -Y0, "top")]
    for n, c, name in planes:  # inside where n.x + c <= 0
        nd, no = np.dot(n, d), np.dot(n, o) + c
        if abs(nd) < 1e-12:
            if no > 0:
                return None, None
            continue
        t = -no / nd
        if nd < 0:
            if t > t0:
                t0, face = t, name
        elif t < t1:
            t1 = t
    return (t0, face) if t0 <= t1 and face else (None, None)


def top_material(x, z) -> str:
    k = KEY
    row = math.floor((z - k["z0"]) / k["pitch"])
    if 0 <= row < k["rows"]:
        u = x - k["x0"] - k["stagger"][k["rows"] - 1 - row]
        col = math.floor(u / k["pitch"])
        fu, fz = u - col * k["pitch"], z - k["z0"] - row * k["pitch"]
        if 0 <= col < k["cols"] and fu < k["size"] and fz < k["size"]:
            return "key"
    s = STRIPE
    if s["x0"] <= x <= s["x1"] and z <= s["z1"]:
        band = math.floor((x - s["x0"] - s["slant"] * z) / s["width"])
        if 0 <= band < 4:
            return ["red", "yellow", "green", "cyan"][band]
    return "body"


def shade(o, d, depth=0) -> tuple[float, str]:
    t, face = box_hit(o, d)
    if t is not None:
        p = o + t * d
        if face == "top":
            m = top_material(p[0], p[2])
            n = np.array([0, 1, -SLOPE]) / math.hypot(1, SLOPE)
            dif = max(0.0, float(n @ LIGHT))
            base = {"key": 0.78, "body": 0.035}.get(m, 0.95)
            return base * (0.35 + 0.65 * dif), m
        n = {"left": (-1, 0, 0), "right": (1, 0, 0), "front": (0, 0, -1), "back": (0, 0, 1)}.get(face, (0, -1, 0))
        return 0.03 + 0.10 * max(0.0, float(np.dot(n, LIGHT))), "body"
    if d[1] >= 0:
        return 0.0, "table"
    tt = -o[1] / d[1]
    p = o + tt * d
    lit = 0.62
    ts, _ = box_hit(p + 1e-4 * LIGHT, LIGHT)
    if ts is not None:
        lit *= 0.3
    fade = 1 / (1 + 0.0006 * tt * tt)
    return 0.18 + lit * fade, "table"


def bayer8() -> np.ndarray:
    b = np.array([[0, 2], [3, 1]])
    for _ in range(2):
        b = np.block([[4 * b, 4 * b + 2], [4 * b + 3, 4 * b + 1]])
    return b


def render(w: int = 256, h: int = 192):
    p, f, r, u = camera(w, h)
    br, mat = np.zeros((h, w)), np.empty((h, w), object)
    for py in range(h):
        for px in range(w):
            d = f + (px - w / 2) * r + (h / 2 - py) * u
            br[py, px], mat[py, px] = shade(p, d / np.linalg.norm(d))
    return br, mat


def to_spectrum(br, mat) -> Image.Image:
    base = [(0, 0, 0), (0, 0, 205), (205, 0, 0), (205, 0, 205), (0, 205, 0), (0, 205, 205), (205, 205, 0),
            (205, 205, 205)]
    bright = [(0, 0, 0), (0, 0, 255), (255, 0, 0), (255, 0, 255), (0, 255, 0), (0, 255, 255), (255, 255, 0),
              (255, 255, 255)]
    h, w = br.shape
    on = br * 64 - 0.5 > np.tile(bayer8(), (h // 8 + 1, w // 8 + 1))[:h, :w]
    img = np.zeros((h, w, 3), np.uint8)
    for cy in range(h // 8):
        for cx in range(w // 8):
            paper, ink, b = COLOURS[mat[cy * 8 + 4, cx * 8 + 4]]
            pal = bright if b else base
            cell = on[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8]
            img[cy * 8:cy * 8 + 8, cx * 8:cx * 8 + 8] = np.where(cell[..., None], pal[ink], pal[paper])
    return Image.fromarray(img)

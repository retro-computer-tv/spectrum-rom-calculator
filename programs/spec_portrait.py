"""The Spectrum's self-portrait, drawn by its own ROM: portrait.py's ray-traced ZX Spectrum 48K in the calculator's
language (calc.py). Every pixel is the ROM's arithmetic and the ROM's PLOT; each character cell whose centre lands
on the rainbow gets its colour by a POKE to the attributes.

For each pixel a ray leaves the camera. It may enter the computer's wedge (slabs for its sides, the sloping top as a
plane, the table as the floor): on the top face, the material at the hit point decides the shade (a key, the black
body or one of the rainbow's four bands, all worked out from the point's position, not from forty objects); on a
side, the face's own shade. Otherwise it meets the table, where a second ray towards the light asks the wedge again
for the shadow. `reference` is the same arithmetic in float64, compared pixel by pixel.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "challenge"))
import portrait as pt  # noqa: E402
from calc import Program  # noqa: E402
from scene import bayer8, lit_pixels  # noqa: E402

ORG, BAYER, ATT = 0x8000, 0xFD00, 0xFD40
BANKS = {"pix": 0xFE00, "ray": 0xFEA0}
ATTRS = [7, 7, 7, 64 + 2, 64 + 6, 64 + 4, 64 + 5]  # table, body, key, red, yellow, green, cyan (bright ink on black)


def consts(w: int, h: int) -> dict:
    p, f, r, u = pt.camera(w, h)
    L = pt.LIGHT
    n_top = np.array([0, 1, -pt.SLOPE]) / math.hypot(1, pt.SLOPE)
    dif = max(0.0, float(n_top @ L))
    side = {k: 0.03 + 0.10 * max(0.0, float(np.dot(n, L)))
            for k, n in {"BL": (-1, 0, 0), "BR": (1, 0, 0), "BF": (0, 0, -1), "BB": (0, 0, 1)}.items()}
    k, s = pt.KEY, pt.STRIPE
    return {"W": w, "H": h, "X0": 128 - w // 2, "YT": 87 + h // 2, "BAYER": BAYER, "ATT": ATT,
            "CX": p[0], "CY": p[1], "CZ": p[2], "FX": f[0], "FY": f[1], "FZ": f[2], "RX": r[0], "RY": r[1],
            "RZ": r[2], "UX": u[0], "UY": u[1], "UZ": u[2], "LX": L[0], "LY": L[1], "LZ": L[2],
            "WD": pt.W, "DP": pt.D, "Y0": pt.Y0, "SL": pt.SLOPE,
            "KX": k["x0"], "KZ": k["z0"], "KP": k["pitch"], "KS": k["size"],
            "SX": s["x0"], "SZ": s["z1"], "SW": s["width"],
            "BKEY": 0.78 * (0.35 + 0.65 * dif), "BBODY": 0.035 * (0.35 + 0.65 * dif),
            "BSTR": 0.95 * (0.35 + 0.65 * dif), **side}


def build(w: int, h: int) -> tuple[bytes, dict, Program]:
    p = Program(BANKS["pix"], consts=consts(w, h), banks=BANKS)
    main = p.proc("main", set_mem=True, bank="pix")
    row, pixel = p.proc("row", bank="pix"), p.proc("pixel", bank="pix")
    trace, box, top, table, mat, keys, stripe = (p.proc(n, bank="ray") for n in
                                                 ("trace", "box", "top", "table", "mat", "keys", "stripe"))
    main.let("py", 0).label("y").call("row").let("py", "py+1").jump_if("py<H", "y")

    # row: the ray through each pixel, handed to the ray bank on the calculator stack; br and m come back the same way
    row.lets(rb="BAYER+8*(py%8)", px=0, c8=0, hy="H/2-py")
    row.label("x").call("pixel").lets(px="px+1", c8="c8+1-8*(c8==7)").jump_if("px<W", "x")
    pixel.expr("FX+(px-W/2)*RX+hy*UX").expr("FY+(px-W/2)*RY+hy*UY").expr("FZ+(px-W/2)*RZ+hy*UZ")
    pixel.use("ray").call("trace").use("pix").put("m").op("delete").put("br").op("delete")
    pixel.jump_unless("br*64-0.5>peek(rb+c8)", "dark").plot("X0+px", "YT-py").label("dark")
    pixel.jump_unless("(m>2)*(py%8==4)*(c8==4)", "nc").poke("22528+32*int(py/8)+int(px/8)", "peek(ATT+m)")
    pixel.label("nc")

    # trace: stack [dx dy dz] -> [br m]
    trace.put("dz").op("delete").put("dy").op("delete").put("dx").op("delete")
    trace.lets(ox="CX", oy="CY", oz="CZ").call("box")
    trace.jump_unless("f", "miss").jump_unless("f==5", "side").call("top").jump("end")
    trace.label("side").lets(br="BL*(f==1)+BR*(f==2)+BF*(f==3)+BB*(f==4)", m=1).jump("end")
    trace.label("miss").lets(br=0, m=0).jump_unless("dy<0", "end").call("table")
    trace.label("end").expr("br").expr("m")

    # box: does the ray o + t d enter the wedge? f = the face it enters by (0 none, 1-4 sides, 5 top), at t0
    box.lets(t0=0, t1=1e9, f=0)
    box.lets(ta="(0-ox)/dx", tb="(WD-ox)/dx").jump_unless("dx<0", "xp").lets(ta="tb", tb="ta", e=2).jump("xe")
    box.label("xp").let("e", 1)
    box.label("xe").jump_unless("ta>t0", "xo").lets(t0="ta", f="e").label("xo").let("t1", "t1+(tb-t1)*(tb<t1)")
    box.lets(ta="(0-oz)/dz", tb="(DP-oz)/dz").jump_unless("dz<0", "zp").lets(ta="tb", tb="ta", e=4).jump("ze")
    box.label("zp").let("e", 3)
    box.label("ze").jump_unless("ta>t0", "zo").lets(t0="ta", f="e").label("zo").let("t1", "t1+(tb-t1)*(tb<t1)")
    box.lets(e="dy-SL*dz", ta="(Y0+SL*oz-oy)/(dy-SL*dz)")  # the sloping top: entered going down through it
    box.jump_unless("e<0", "tu").jump_unless("ta>t0", "tb").lets(t0="ta", f=5).jump("tb")
    box.label("tu").let("t1", "t1+(ta-t1)*(ta<t1)")
    box.label("tb").jump_unless("dy<0", "by").let("ta", "(0-oy)/dy").let("t1", "t1+(ta-t1)*(ta<t1)")
    box.label("by").let("f", "f*(t0<=t1)")

    # top: the material where the ray meets the top face, and its shade
    top.lets(x="ox+t0*dx", z="oz+t0*dz").call("mat")
    top.let("br", "BKEY*(m==2)+BBODY*(m==1)+BSTR*(m>2)")
    mat.let("m", 1).call("keys").jump_unless("m==1", "e").call("stripe").label("e")
    keys.let("r", "int((z-KZ)/KP)").jump_unless("(r>=0)*(r<4)", "e")
    keys.let("u", "x-KX-(0.48*(r==2)+0.95*(r==1)+0.48*(r==0))").let("c", "int(u/KP)")
    keys.jump_unless("(c>=0)*(c<10)*(u-c*KP<KS)*(z-KZ-r*KP<KS)", "e").let("m", 2).label("e")
    stripe.jump_unless("(x>=SX)*(z<=SZ)", "e").let("c", "int((x-SX-z)/SW)")
    stripe.jump_unless("(c>=0)*(c<4)", "e").let("m", "3+c").label("e")

    # table: the point under the ray, then a ray to the light for the shadow
    table.let("tt", "(0-CY)/dy").lets(ox="CX+tt*dx", oz="CZ+tt*dz", oy=0, dx="LX", dy="LY", dz="LZ")
    table.call("box").let("br", "0.18+0.62*(1-0.7*(f>0))/(1+0.0006*tt*tt)")
    return (*p.assemble(ORG), p)


def reference(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """The same arithmetic in float64: lit pixels and the material at each pixel."""
    c = consts(w, h)
    bay = bayer8()

    def box(o, d):
        t0, t1, f = 0.0, 1e9, 0
        for ax, size, faces in ((0, c["WD"], (1, 2)), (2, c["DP"], (3, 4))):
            ta, tb = (0 - o[ax]) / d[ax], (size - o[ax]) / d[ax]
            e = faces[0]
            if d[ax] < 0:
                ta, tb, e = tb, ta, faces[1]
            if ta > t0:
                t0, f = ta, e
            t1 = min(t1, tb)
        e = d[1] - c["SL"] * d[2]
        ta = (c["Y0"] + c["SL"] * o[2] - o[1]) / e
        if e < 0:
            if ta > t0:
                t0, f = ta, 5
        else:
            t1 = min(t1, ta)
        if d[1] < 0:
            t1 = min(t1, (0 - o[1]) / d[1])
        return (f if t0 <= t1 else 0), t0

    def material(x, z):
        r = math.floor((z - c["KZ"]) / c["KP"])
        if 0 <= r < 4:
            u = x - c["KX"] - (0.48 * (r == 2) + 0.95 * (r == 1) + 0.48 * (r == 0))
            col = math.floor(u / c["KP"])
            if 0 <= col < 10 and u - col * c["KP"] < c["KS"] and z - c["KZ"] - r * c["KP"] < c["KS"]:
                return 2
        if x >= c["SX"] and z <= c["SZ"]:
            b = math.floor((x - c["SX"] - z) / c["SW"])
            if 0 <= b < 4:
                return 3 + b
        return 1

    lit, mat = np.zeros((h, w), bool), np.zeros((h, w), int)
    o = (c["CX"], c["CY"], c["CZ"])
    for py in range(h):
        hy = h / 2 - py
        for px in range(w):
            d = [c["FX"] + (px - w / 2) * c["RX"] + hy * c["UX"], c["FY"] + (px - w / 2) * c["RY"] + hy * c["UY"],
                 c["FZ"] + (px - w / 2) * c["RZ"] + hy * c["UZ"]]
            f, t0 = box(o, d)
            if f == 5:
                m = material(o[0] + t0 * d[0], o[2] + t0 * d[2])
                br = c["BKEY"] * (m == 2) + c["BBODY"] * (m == 1) + c["BSTR"] * (m > 2)
            elif f:
                m, br = 1, c[["BL", "BR", "BF", "BB"][f - 1]]
            elif d[1] < 0:
                tt = (0 - c["CY"]) / d[1]
                g = (c["CX"] + tt * d[0], 0, c["CZ"] + tt * d[2])
                fs, _ = box(g, (c["LX"], c["LY"], c["LZ"]))
                m, br = 0, 0.18 + 0.62 * (1 - 0.7 * (fs > 0)) / (1 + 0.0006 * tt * tt)
            else:
                m, br = 0, 0.0
            mat[py, px] = m
            lit[py, px] = br * 64 - 0.5 > bay[8 * (py % 8) + px % 8]
    return lit, mat

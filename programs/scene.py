"""A ray-traced scene drawn by the ROM: a mirrored sphere on a chequered floor, with its shadow, in perspective.

Calculator language only (one RST 28h and one RET of ours per procedure); every pixel is the ROM's arithmetic and
the ROM's own PLOT. For each pixel a ray leaves the camera; it may hit the sphere (a quadratic: the square root
from the ROM's SQR at the start of each run of sphere pixels, then two Newton steps from the neighbouring pixel),
the floor (y = 0: one division, squares by INT), or the sky (brightness rises with height). On the floor a second
ray goes towards the light: if it meets the sphere (only the quadratic's sign is needed) the floor is in shadow. On
the sphere the ray is reflected: the reflection hits the floor (shadows included) or the sky, and is mixed with the
diffuse light and a highlight. Brightness becomes black or white through an 8x8 ordered-dither table.

`reference` is the same arithmetic in numpy; the Spectrum's picture is compared with it pixel by pixel.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calc import Program  # noqa: E402

ORG, AREA, BAYER = 0x8000, 0xFE00, 0xFD00
L = np.array([-0.6, 0.7, -0.4]) / np.linalg.norm([-0.6, 0.7, -0.4])  # towards the light
SCENE = dict(CAMY=1.5, CX=0.3, CY=1.0, CZ=4.0, TILT=0.25, LX=float(L[0]), LY=float(L[1]), LZ=float(L[2]),
             AMB=0.03, DIFF=0.85, REFL=0.25, SPEC=1.0, FL0=0.05, FL1=0.88, SHADE=0.85, FADE=0.6, NEAR=6.0,
             SKY0=0.16, SKY1=-0.35)


def bayer8() -> list[int]:
    b = np.array([[0, 2], [3, 1]])
    for _ in range(2):
        b = np.block([[4 * b, 4 * b + 2], [4 * b + 3, 4 * b + 1]])
    return b.flatten().tolist()


def consts(w: int, h: int) -> dict:
    s = 1.5 / w
    return {**SCENE, "W": w, "H": h, "S": s, "X0": 128 - w // 2, "YT": 87 + h // 2, "BAYER": BAYER,
            "OCX": -SCENE["CX"], "OCY": SCENE["CAMY"] - SCENE["CY"], "OCZ": -SCENE["CZ"],
            "KC": SCENE["CX"] ** 2 + (SCENE["CAMY"] - SCENE["CY"]) ** 2 + SCENE["CZ"] ** 2 - 1}


def build(w: int, h: int) -> tuple[bytes, dict, Program]:
    p = Program(AREA, consts=consts(w, h))
    main = p.proc("main", set_mem=True)
    row, trace, sphere, root, floor, shadow = (p.proc(n) for n in ("row", "trace", "sphere", "root", "floor",
                                                                   "shadow"))

    # main: one row at a time
    main.lets(py=0, fresh=1).label("y").call("row")
    main.let("py", "py+1").jump_if("py<H", "y")
    # row: the ray's height, the dither row, then every pixel; lit pixels are PLOTted
    row.lets(dy="(H/2-py)*S-TILT", rb="BAYER+8*(py%8)", px=0, c8=0).label("x")
    row.let("dx", "(px-W/2)*S").call("trace")
    row.jump_unless("br*64-0.5>peek(rb+c8)", "dark").plot("X0+px", "YT-py").label("dark")
    row.lets(px="px+1", c8="c8+1-8*(c8==7)").jump_if("px<W", "x")

    # trace: sphere (the camera ray's quadratic: b = oc.D, c fixed), else floor, else sky
    trace.lets(a="dx*dx+dy*dy+1", b="OCX*dx+OCY*dy+OCZ")
    trace.let("disc", "b*b-a*KC")
    trace.jump_unless("disc>0", "miss").call("sphere").jump("end")
    trace.label("miss").let("fresh", 1)
    trace.jump_unless("dy<0", "sky")
    trace.lets(ox=0, oy="CAMY", oz=0, fx="dx", fy="dy", fz=1).call("floor").let("br", "fb").jump("end")
    trace.label("sky").let("br", "SKY0+SKY1*dy")
    trace.label("end")

    # root: q = sqrt(disc); the ROM's SQR when the run of sphere pixels starts, then Newton from the last q
    root.jump_unless("fresh", "newton").lets(q="sqr(disc)", fresh=0).jump("done")
    root.label("newton").let("q", "(q+disc/q)/2").let("q", "(q+disc/q)/2")
    root.label("done")

    # sphere: hit point, normal (radius 1), diffuse, the reflected ray into the floor or the sky, a highlight
    sphere.call("root")
    sphere.let("t", "(0-b-q)/a")
    sphere.lets(ox="t*dx", oy="CAMY+t*dy", oz="t")  # the hit point, which is also the reflected ray's origin
    sphere.lets(nx="ox-CX", ny="oy-CY", nz="oz-CZ")
    sphere.let("dif", "nx*LX+ny*LY+nz*LZ").let("dif", "dif*(dif>0)")
    sphere.let("dn", "2*(dx*nx+dy*ny+nz)")
    sphere.lets(fx="dx-dn*nx", fy="dy-dn*ny", fz="1-dn*nz")
    sphere.let("sp", "(fx*LX+fy*LY+fz*LZ)*(1.5-0.5*a)").let("sp", "sp*(sp>0)")  # 1/|D| ~ 1.5-a/2 here
    sphere.let("sp", "sp*sp").let("sp", "sp*sp").let("sp", "sp*sp").let("sp", "sp*sp")
    sphere.jump_unless("fy<0", "up")
    sphere.call("floor").jump("mix")
    sphere.label("up").let("fb", "SKY0+SKY1*fy")
    sphere.label("mix").let("br", "AMB+DIFF*dif+REFL*fb+SPEC*sp")

    # floor: where the ray (o + t f) meets y = 0; squares of side 1; shadow; fading into grey with distance.
    # The calculator has 26 slots for us, so floor and shadow reuse ones the sphere no longer needs:
    # nx, nz = the floor point (x, z); dn = the square's number; ny, a = the point relative to the sphere; b = oc.L
    floor.let("t", "(0-oy)/fy")
    floor.lets(nx="ox+t*fx", nz="oz+t*fz")
    floor.let("dn", "int(nx)+int(nz)")
    floor.let("fb", "FL0+FL1*(dn-2*int(dn/2))")
    floor.call("shadow")
    floor.let("t", "t+oz-NEAR").let("fb", "0.45+(fb-0.45)/(1+FADE*t*(t>0))")  # crisp near, grey far

    # shadow: does the ray from the floor point towards the light meet the sphere? (sign of the quadratic only)
    shadow.lets(ny="nx-CX", a="nz-CZ")
    shadow.let("b", "ny*LX-CY*LY+a*LZ")
    shadow.jump_unless("b<0", "lit")
    shadow.jump_unless("b*b-(ny*ny+CY*CY+a*a-1)>0", "lit")
    shadow.let("fb", "fb*(1-SHADE)")
    shadow.label("lit")

    code, addrs = p.assemble(ORG)
    return code, addrs, p


def reference(w: int, h: int) -> np.ndarray:
    """The same arithmetic in float64: which pixels are lit (the Newton square root included)."""
    c = consts(w, h)
    g = lambda k: c[k]  # noqa: E731
    bay = bayer8()
    out = np.zeros((h, w), bool)

    def floor(ox, oy, oz, fx, fy, fz):
        t = -oy / fy
        gx, gz = ox + t * fx, oz + t * fz
        k = np.floor(gx) + np.floor(gz)
        fb = g("FL0") + g("FL1") * (k - 2 * np.floor(k / 2))
        sx, sz = gx - g("CX"), gz - g("CZ")
        bb = sx * g("LX") - g("CY") * g("LY") + sz * g("LZ")
        if bb < 0 and bb * bb - (sx * sx + g("CY") ** 2 + sz * sz - 1) > 0:
            fb *= 1 - g("SHADE")
        d = t + oz - g("NEAR")
        return 0.45 + (fb - 0.45) / (1 + g("FADE") * d * (d > 0))

    fresh, q = True, 0.0
    for py in range(h):
        dy = (h / 2 - py) * g("S") - g("TILT")
        for px in range(w):
            dx = (px - w / 2) * g("S")
            a = dx * dx + dy * dy + 1
            b = g("OCX") * dx + g("OCY") * dy + g("OCZ")
            disc = b * b - a * g("KC")
            if disc > 0:
                if fresh:
                    q, fresh = np.sqrt(disc), False
                else:
                    q = (q + disc / q) / 2
                    q = (q + disc / q) / 2
                t = (-b - q) / a
                hx, hy, hz = t * dx, g("CAMY") + t * dy, t
                nx, ny, nz = hx - g("CX"), hy - g("CY"), hz - g("CZ")
                dif = max(0.0, nx * g("LX") + ny * g("LY") + nz * g("LZ"))
                dn = 2 * (dx * nx + dy * ny + nz)
                fx, fy, fz = dx - dn * nx, dy - dn * ny, 1 - dn * nz
                sp = max(0.0, (fx * g("LX") + fy * g("LY") + fz * g("LZ")) * (1.5 - 0.5 * a)) ** 16
                fb = floor(hx, hy, hz, fx, fy, fz) if fy < 0 else g("SKY0") + g("SKY1") * fy
                br = g("AMB") + g("DIFF") * dif + g("REFL") * fb + g("SPEC") * sp
            else:
                fresh = True
                br = floor(0, g("CAMY"), 0, dx, dy, 1) if dy < 0 else g("SKY0") + g("SKY1") * dy
            out[py, px] = br * 64 - 0.5 > bay[8 * (py % 8) + px % 8]
    return out


def lit_pixels(mem, w: int, h: int) -> np.ndarray:
    x0 = 128 - w // 2
    out = np.zeros((h, w), bool)
    for py in range(h):
        sy = 175 - (87 + h // 2 - py)  # PLOT's y counts up from the bottom; screen row = 175 - y
        base = 0x4000 + ((sy & 0xC0) << 5) + ((sy & 7) << 8) + ((sy & 0x38) << 2)
        for px in range(w):
            x = x0 + px
            out[py, px] = bool(mem[base + (x >> 3)] & (0x80 >> (x & 7)))
    return out

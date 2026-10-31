"""A rotating 3D wireframe cube, turned and drawn by the ROM alone.

No machine code of ours except one RST 28h and one RET per procedure. Each frame the ROM's calculator rotates the
eight corners of a cube about two axes (SIN and COS are calculator literals), projects them, stores the screen
coordinates in a RAM table, then draws the twelve edges with the ROM's own PLOT (0x22DC) and line-DRAW (0x2477)
and clears the screen with the ROM's CLS (0x0D6B) for the next frame. The angle advances each frame, so the cube
spins.

One exception to "no machine code": line-DRAW uses the Z80's alternate registers (EXX at 0x24D6), and HL' is
where the calculator keeps its place in the bytecode, so calling it straight from the calculator sends execution
into the weeds (measured: ROM share fell to 0.6%). A 10-byte wrapper saves HL' around the call:
EXX; PUSH HL; EXX; CALL 0x2477; EXX; POP HL; EXX; RET.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calc import Program  # noqa: E402

ORG, AREA, VTAB, WRAP = 0x8000, 0xFE00, 0xFD00, 0xFCF0
VTAB2 = 0xFD20  # the smooth version keeps two corner tables: this frame's and the last
PLOT, DRAW, CLS = 0x22DC, 0x2477, 0x0D6B
WRAPPER = bytes([0xD9, 0xE5, 0xD9, 0xCD, DRAW & 0xFF, DRAW >> 8, 0xD9, 0xE1, 0xD9, 0xC9])
CORNERS = [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8)
         if sum(ca != cb for ca, cb in zip(CORNERS[a], CORNERS[b])) == 1]  # differ in one axis


def build(frames: int) -> tuple[bytes, dict, Program]:
    consts = dict(VTAB=VTAB, PLOT=PLOT, DRAW=DRAW, CLS=CLS, R=48, CX=128, CY=88, SPIN=0.13, NF=frames)
    p = Program(AREA, consts=consts)
    main = p.proc("main", set_mem=True)
    rot = p.proc("rot")
    draw = p.proc("draw")

    # rot: rotate the 8 corners by the current angle and store screen x,y in VTAB (2 bytes per vertex)
    rot.lets(ca="cos(ang)", sa="sin(ang)", cb="cos(ang*0.7)", sb="sin(ang*0.7)")
    for i, (x, y, z) in enumerate(CORNERS):
        rot.let("x1", f"({x})*ca-({z})*sa")          # yaw about Y
        rot.let("z1", f"({x})*sa+({z})*ca")
        rot.let("y2", f"({y})*cb-z1*sb")             # pitch about X
        rot.poke(f"VTAB+{2 * i}", "CX+R*x1")
        rot.poke(f"VTAB+{2 * i + 1}", "CY+R*y2")

    # draw: 12 edges, each a PLOT to the first corner and a relative line-DRAW to the second
    for a, b in EDGES:
        draw.call(PLOT, f"peek(VTAB+{2 * a})", f"peek(VTAB+{2 * a + 1})")
        draw.call(WRAP, f"peek(VTAB+{2 * b})-peek(VTAB+{2 * a})",
                  f"peek(VTAB+{2 * b + 1})-peek(VTAB+{2 * a + 1})")

    main.lets(ang=0, fr=0).label("loop")
    main.call(CLS)
    main.call("rot")
    main.call("draw")
    main.let("ang", "ang+SPIN").let("fr", "fr+1")
    main.jump_if("fr<NF", "loop")
    code, addrs = p.assemble(ORG)
    return code, addrs, p


def build_smooth(frames: int) -> tuple[bytes, dict, Program]:
    """No CLS and no blank screen: BASIC sets OVER 1, so PLOT and DRAW flip pixels (exclusive-or). Each frame the
    new cube is drawn over the old one and then the old one is drawn again, which removes it: the screen always
    shows a cube; edges are replaced one by one, new then old, so the cube moves edge by edge without ever
    showing two whole cubes. The two corner tables swap roles every frame. The angles advance by the rotation recurrence
    c' = c*cos(step) - s*sin(step), s' = s*cos(step) + c*sin(step) (four multiplies) instead of calling the ROM's
    SIN and COS for each angle every frame."""
    import math
    consts = dict(VTAB=VTAB, VTAB2=VTAB2, PLOT=PLOT, R=48, CX=128, CY=88, NF=frames,
                  C1=math.cos(0.13), S1=math.sin(0.13), C2=math.cos(0.091), S2=math.sin(0.091))
    p = Program(AREA, consts=consts)
    main, turn, rot, draw = p.proc("main", set_mem=True), p.proc("turn"), p.proc("rot"), p.proc("draw")
    for i, (x, y, z) in enumerate(CORNERS):  # rot: corners into the table at `new`
        rot.let("x1", f"({x})*ca-({z})*sa").let("z1", f"({x})*sa+({z})*ca").let("y2", f"({y})*cb-z1*sb")
        rot.poke(f"new+{2 * i}", "CX+R*x1").poke(f"new+{2 * i + 1}", "CY+R*y2")
    for a, b in EDGES:  # draw: each edge of the new cube (table `new`), then the same edge of the old one (`old`)
        for tab in ("new", "old"):
            draw.call(PLOT, f"peek({tab}+{2 * a})", f"peek({tab}+{2 * a + 1})")
            draw.call(WRAP, f"peek({tab}+{2 * b})-peek({tab}+{2 * a})",
                      f"peek({tab}+{2 * b + 1})-peek({tab}+{2 * a + 1})")
    main.lets(ca=1, sa=0, cb=1, sb=0, fr=0, new="VTAB", old="VTAB2")
    for i in range(16):  # the old table starts as all corners at the centre: its 'edges' are single points
        main.poke(f"VTAB2+{i}", "CX" if i % 2 == 0 else "CY")
    main.call("rot").call("draw")  # the first cube, plus the centre point flipped an even number of times
    main.label("loop").call("turn").call("rot")
    turn.lets(t="ca*C1-sa*S1", sa="sa*C1+ca*S1").let("ca", "t")
    turn.lets(t="cb*C2-sb*S2", sb="sb*C2+cb*S2").let("cb", "t")
    turn.lets(t="old", old="new").let("new", "t")  # swap the tables
    main.call("draw")  # edge by edge: the new edge flipped on, the old edge flipped back off
    main.let("fr", "fr+1").jump_if("fr<NF", "loop")
    code, addrs = p.assemble(ORG)
    return code, addrs, p

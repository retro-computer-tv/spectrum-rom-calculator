"""Read My Writing, version 2: draw a digit with the keys; the Spectrum reads it off its own screen and says it.

Everything that runs after RUN is the ROM's BASIC, the ROM's calculator running our calculator-language procedures
(calc.py: one RST 28h and one RET of ours per procedure), and the ROM routines those call (POKE, PAUSE, OUT). The
spoken word is played by a small Z80 player of ours (speech.py); that and the drawing's key tables are the only
non-calculator code and data besides the network's weights.

Drawing screen (procedure `ui`, a loop of one ROM PAUSE per pass): 5 6 7 8 move the cursor (two at once move
diagonally; held keys repeat), 0 lifts or lowers the pen, 9 is the rubber, C clears, ENTER reads. Keys are read
with the calculator's own IN literal and decoded through small tables. Each new cell clicks the speaker (ROM OUT).

Reading (procedure `rd`): scans the 16x16 grid's attribute bytes in display memory, finds the drawing's bounding
box, squares it up and counts the inked cells falling in each of 8x8 bins (recog.features 'box', the same
arithmetic), then runs the 64-24-10 network (recog.final, weights from a PC) and shows its working: the 8x8 picture
it sees, its 24 hidden neurons, a bar for each digit's probability (softmax, using the ROM's EXP) and the answer
drawn from the ROM's own font.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calc import Program  # noqa: E402

HERE = Path(__file__).resolve().parent
ATTR = 22528
GX, GY = 1, 3                           # the 16x16 grid's top-left character cell
CELL0 = ATTR + 32 * GY + GX
EMPTY, INKED = 15, 121                  # blue paper / bright white paper
MODE_INK = {0: 4, 1: 6, 2: 2}           # cursor colour: draw green, move yellow, rub red
PREV = (18, 3)                          # "what it sees": 8x8 cells at column 18, row 3
NEUR = (27, 3)                          # the 24 neurons: 3 columns x 8 rows
BARS = (18, 17)                         # digit k's bar: column 18+k, rising from row 17, 6 cells
BIG = (18, 3)                           # the answer, 8x8 cells (drawn over the picture at the end)
FONT_DIGITS = 0x3D80                    # the ROM's '0' glyph; digit d at +8d
DEB, DELAY, RATE = 2, 5, 2              # passes before the first move (time for a second key), repeat delay, rate

# memory: tables, buffers and the drawing screen below 0x8000; the network and the speech above it
TABLES = 0x6500                         # 7 x 96-byte key tables
INBUF = 0x67A0                          # 64 bin counts
LIST = 0x67E0                           # up to 256 inked cells (x, y)
RES, PCT, ACT = 0x69E0, 0x69E1, 0x69E2  # answer (10 = nothing drawn), confidence %, what ended the drawing loop
BANKS = {"ui": 0x6A00, "rd": 0x6AA0}
NET_BANKS = {"net": 0xFE00, "out": 0xFEA0}
UI_ORG = 0x6B40                         # drawing, scanning and answer procedures (contended RAM: they run briefly)
NET_ORG = 0x8000                        # the network's hidden layer and scores: uncontended RAM, then the speech
PDM_PERIOD = 280                        # speech: one bit every 280 T-states (12.5 kHz), pdm.py
VOICE = "el-claire-best"                # Claire, the channel's narrator (ElevenLabs, licensed:
VOICE_MARGIN = 0.015                    # her words are slower, so 15 ms of quiet kept around each (pdm.MARGIN)
SPEECH_DIR = Path("data/speech")


def key_tables() -> dict[str, bytes]:
    """Indexed by IN value - 160 (bits 5 and 7 always read 1; bit 6 is the EAR input and may be either)."""
    def t(f):
        return bytes(f(v) for v in range(160, 256))
    down = lambda v, b: not (v >> b) & 1  # noqa: E731
    return {"TDX": t(lambda v: int(down(v, 2))),                              # 61438: 0 9 8 7 6 -> 8 is right
            "TDY": t(lambda v: 1 + int(down(v, 4)) - int(down(v, 3))),        # 6 down, 7 up (stored +1)
            "TPN": t(lambda v: int(down(v, 0))),                              # 0: pen
            "TRB": t(lambda v: int(down(v, 1))),                              # 9: rubber
            "TLF": t(lambda v: int(down(v, 4))),                              # 63486: 1 2 3 4 5 -> 5 is left
            "TCL": t(lambda v: int(down(v, 3))),                              # 65278: CAPS Z X C V -> C
            "TEN": t(lambda v: int(down(v, 0)))}                              # 49150: ENTER L K J H


def table_addrs() -> dict[str, int]:
    return {name: TABLES + 96 * i - 160 for i, name in enumerate(key_tables())}  # "TDX + IN value"


def load_net(tag="24e") -> dict:
    return json.loads((HERE / "nets" / f"reader-{tag}.json").read_text())


def build(net: dict) -> tuple[dict[int, bytes], dict, Program]:
    """Returns {address: bytes} to load, the procedure addresses, and the Program."""
    hid = net["hidden"]
    consts = dict(CELL0=CELL0, LIST=LIST, INBUF=INBUF, RES=RES, PCT=PCT, ACT=ACT, Q1=net["q1"],
                  INVQ2=1 / net["q2"], FONT=FONT_DIGITS, GRID=ATTR + 32 * GY, **table_addrs())
    p = Program(BANKS["ui"], consts=consts, banks={**BANKS, **NET_BANKS})
    ui_procs(p)
    net_procs(p, net)  # before read_procs, which calls into it
    read_procs(p)
    return layout(p, hid)


def layout(p: Program, hid: int) -> tuple[dict[int, bytes], dict, Program]:
    """Two code areas: everything but the network at UI_ORG, the network at NET_ORG. Procedure addresses are
    shared, so calls between the areas work."""
    net_names = [n for n, pr in p.procs.items() if pr.bank == "net"]
    ui_names = [n for n in p.procs if n not in net_names]
    room = NET_ORG - UI_ORG - sum(p.procs[n].size() for n in ui_names)
    for n in [n for n in net_names if n.startswith("in")]:  # spare room below 0x8000 takes some network code
        if p.procs[n].size() <= room:
            room -= p.procs[n].size()
            ui_names.append(n)
            net_names.remove(n)
    addrs, a = {}, UI_ORG
    for n in ui_names:
        addrs[n] = a
        a += p.procs[n].size()
    ui_end = a
    a = NET_ORG
    for n in net_names:
        addrs[n] = a
        a += p.procs[n].size()
    net_end = a
    for pr in p.procs.values():
        if pr.cur != pr.exit_bank:
            raise ValueError(f"{pr.name}: ends in bank {pr.cur}, declared {pr.exit_bank}")
    ui_code = b"".join(p.procs[n].bytes_at(addrs[n], addrs) for n in ui_names)
    net_code = b"".join(p.procs[n].bytes_at(addrs[n], addrs) for n in net_names)
    if ui_end > NET_ORG:
        raise ValueError(f"drawing code ends at {ui_end:#x}")
    tables = b"".join(key_tables().values())
    blobs = {UI_ORG: ui_code, NET_ORG: net_code, TABLES: tables}
    addrs["_ui_end"], addrs["_net_end"] = ui_end, net_end
    return blobs, addrs, p


def use_voice(voice: str = VOICE) -> None:
    """Point pdm at a voice's ten recordings (and its trim)."""
    import pdm
    pdm.WORDS = SPEECH_DIR / voice if voice else SPEECH_DIR
    pdm.MARGIN = VOICE_MARGIN if voice else 0.03


def speech(net_end: int, voice: str = VOICE) -> dict:
    """The ten spoken digits (pdm.py) and their player, after the network, below the network's banks."""
    import pdm
    use_voice(voice)
    player_at = NET_BANKS["net"] - 160
    player = pdm.assemble(PDM_PERIOD, player_at)
    bank, info = pdm.bank(PDM_PERIOD, net_end)
    if net_end + len(bank) > player_at:
        raise ValueError(f"speech ends at {net_end + len(bank):#x}, player at {player_at:#x}")
    return {"blobs": {net_end: bank, player_at: player}, "index": net_end, "player": player_at,
            "ptr": player_at + len(player) - 2, "info": {**info, "player_bytes": len(player)}}


# the drawing screen ----------------------------------------------------------------------------------------
def ui_procs(p: Program) -> None:
    init, ui, keys, move, step, show, modes, restore = (p.proc(n, bank="ui") for n in
                                                        ("init", "ui", "keys", "move", "step", "show", "modes",
                                                         "restore"))
    init.use("ui")
    init.lets(x=7, y=7, mode=1, under=0, held=0, cd=DEB, pp=0, pr=0, om=-1)  # the pen starts lifted
    # ui: one pass per frame until ENTER (act 1) or C (act 2)
    ui.use("ui")
    ui.poke("ACT", 0)
    ui.lets(pe="peek(TEN+inp(49150))", pc="peek(TCL+inp(65278))", om=-1)  # a key still held doesn't count
    ui.let("under", f"peek(CELL0+32*y+x)>{EMPTY}")  # what is under the cursor now (BASIC may have cleared it)
    ui.call("show")
    ui.label("loop").pause(1).call("keys")
    ui.jump_if("peek(ACT)", "done")
    ui.call("move").call("show").jump("loop")
    ui.label("done").call("restore")

    keys.let("k", "inp(61438)")
    keys.lets(dx="peek(TDX+k)-peek(TLF+inp(63486))", dy="peek(TDY+k)-1", pn="peek(TPN+k)", rb="peek(TRB+k)",
              cl="peek(TCL+inp(65278))", en="peek(TEN+inp(49150))")
    keys.jump_unless("en>pe", "noen").poke("ACT", 1).label("noen")
    keys.jump_unless("cl>pc", "nocl").poke("ACT", 2).label("nocl")
    keys.jump_unless("pn>pp", "nopn").let("mode", "mode!=1").label("nopn")
    keys.jump_unless("rb>pr", "norb").let("mode", "2*(mode!=2)").label("norb")
    keys.lets(pe="en", pc="cl", pp="pn", pr="rb")

    # move: the first step waits DEB passes (so two keys pressed together give a diagonal), then DELAY, then RATE
    move.jump_unless("abs(dx)+abs(dy)", "idle")
    move.let("cd", "cd-1").jump_if("cd>0", "end")
    move.call("step").jump("end")
    move.label("idle").lets(held=0, cd=DEB)
    move.label("end")
    step.lets(nx="x+dx-(x+dx>15)+(x+dx<0)", ny="y+dy-(y+dy>15)+(y+dy<0)", cd=f"{DELAY}+{RATE - DELAY}*held",
              held=1)
    step.jump_if("(nx==x)*(ny==y)", "end")
    step.call("restore")
    step.lets(x="nx", y="ny", under=f"peek(CELL0+32*y+x)>{EMPTY}")
    step.call("out", 254, 17).call("out", 254, 1)  # a click: the speaker bit up and down (border stays blue)
    step.label("end")

    # show: the pen marks the cell under the cursor; the cursor flashes between the cell and the mode's colour
    show.let("under", "(mode==0)+under*(mode==1)")
    show.poke("CELL0+32*y+x", f"128+112*under+8+{MODE_INK[0]}+2*(mode==1)-2*(mode==2)")
    show.jump_if("mode==om", "same").call("modes").label("same").let("om", "mode")

    # modes: light the active word of " DRAW  MOVE  RUB" under the grid
    row = ATTR + 32 * (GY + 16)
    for m, (col, n, paper) in enumerate([(2, 4, 4), (8, 4, 6), (14, 3, 2)]):
        modes.let("t", f"7+(mode=={m})*{64 + 8 * paper - 7}")
        for c in range(n):
            modes.poke(row + col + c, "t")

    restore.poke("CELL0+32*y+x", f"{EMPTY}+{INKED - EMPTY}*under")


# reading the screen ----------------------------------------------------------------------------------------
def read_procs(p: Program, finish=None) -> None:
    """finish(measure): what happens once the bins are counted (default: scale, run the network, show the answer)."""
    rd, measure, scanrow, cell, binit = (p.proc(n, bank="rd") for n in ("rd", "measure", "scanrow", "cell", "binit"))
    rd.use("rd")
    rd.poke("RES", 10)
    rd.lets(n=0, x0=16, x1=-1, y0=16, y1=-1, yy=0)
    rd.label("row").poke("GRID+32*yy", 70).call("scanrow").poke("GRID+32*yy", 7)  # the frame lights as it reads
    rd.let("yy", "yy+1").jump_if("yy<16", "row")
    rd.jump_unless("n", "none").call("measure").label("none")
    measure.lets(w="x1-x0+1", h="y1-y0+1")
    measure.let("s", "w+(h-w)*(h>w)")
    inbuf = p.consts.get("INBUF", INBUF)
    for i in range(64):
        measure.poke(inbuf + i, 0)
    measure.let("j", 0).label("bins").call("binit").jump_if("j<n", "bins")
    if finish is not None:
        finish(measure)
    else:
        measure.expr("8/(s*Q1)")  # the first layer's scale, carried to the network's bank on the calculator stack
        measure.use("net").put("kk").op("delete")
        measure.call("hidden").call("scores").call("verdict")
        measure.use("rd")

    scanrow.let("base", "CELL0+32*yy")
    for c in range(16):
        scanrow.jump_unless(f"peek(base+{c})>{EMPTY}", f"s{c}").call("cell", str(c)).label(f"s{c}")
    cell.put("xx").op("delete")  # the column, passed on the calculator stack
    cell.poke("LIST+2*n", "xx").poke("LIST+2*n+1", "yy")
    cell.lets(n="n+1", x0="x0+(xx-x0)*(xx<x0)", x1="x1+(xx-x1)*(xx>x1)", y0="y0+(yy-y0)*(yy<y0)", y1="yy")

    # binit: one listed cell into its bin; integer arithmetic throughout (recog.features 'box')
    binit.lets(xx="peek(LIST+2*j)", yy="peek(LIST+2*j+1)")
    binit.let("i", "8*int(4*(2*(yy-y0)+s-h+1)/s)+int(4*(2*(xx-x0)+s-w+1)/s)")
    binit.poke("INBUF+i", "peek(INBUF+i)+1")
    binit.let("j", "j+1")


# the network -------------------------------------------------------------------------------------------------
def net_procs(p: Program, net: dict) -> None:
    hid = net["hidden"]
    w1q, b1, w2q, b2q = net["w1q"], net["b1"], net["w2q"], net["b2q"]
    t1, t2, t3 = net["neuron_levels"]
    hidden = p.proc("hidden", bank="net")
    scores = p.proc("scores", bank="net", exit_bank="out")
    verdict, bar, big, bigrow = (p.proc(n, bank="out") for n in ("verdict", "bar", "big", "bigrow"))
    ins = [p.proc(f"in{i}", bank="net") for i in range(64)]

    def term(acc, v, w):
        return f"{acc}+{v}*{w!r}" if w >= 0 else f"{acc}-{v}*{-w!r}"

    for i, q in enumerate(ins):  # in_i: the bin's count (x) times its 24 integer weights, added to the neurons
        for j in range(hid):
            if w1q[i][j]:
                q.let(f"h{j}", term(f"h{j}", "x", w1q[i][j]))
    for j in range(hid):
        hidden.let(f"h{j}", 0)
    for i in range(64):
        px, py = PREV[0] + i % 8, PREV[1] + i // 8
        hidden.let("x", f"peek({INBUF + i})").jump_unless("x>0", f"z{i}").call(f"in{i}")
        hidden.poke(ATTR + 32 * py + px, "72+32*(x>1)+16*(x>2)").label(f"z{i}")  # the picture it sees
    for j in range(hid):
        nx, ny = NEUR[0] + j % 3, NEUR[1] + j // 3
        hidden.let(f"h{j}", f"h{j}*kk+{b1[j]!r}").let(f"h{j}", f"h{j}*(h{j}>0)")
        hidden.poke(ATTR + 32 * ny + nx, f"(h{j}>0)*72+(h{j}>{t1})*16+(h{j}>{t2})*24+(h{j}>{t3})*8")

    for k in range(10):  # each score left on the calculator stack...
        e = repr(b2q[k])
        for j in range(hid):
            if w2q[j][k]:
                e = term(e, f"h{j}", w2q[j][k])
        scores.expr(e)
    scores.use("out")  # ...and taken off it into the next bank
    for k in reversed(range(10)):
        scores.put(f"o{k}").op("delete")

    verdict.lets(best="o0", bi=0)
    for k in range(1, 10):
        verdict.let("f", f"o{k}>best").lets(bi=f"bi+({k}-bi)*f", best=f"best+(o{k}-best)*f")
    verdict.let("sum", 0)
    for k in range(10):
        verdict.let(f"o{k}", f"exp((o{k}-best)*INVQ2)").let("sum", f"sum+o{k}")
    verdict.poke("RES", "bi").poke("PCT", "int(100/sum+0.5)")
    for k in range(10):
        verdict.lets(k=k, hb=f"int(o{k}/sum*6+0.5)").call("bar")
    verdict.poke(f"{ATTR + 32 * (BARS[1] + 1) + BARS[0]}+bi", 240)  # the winner's label flashes
    verdict.call("big")
    answer_bodies(bar, big, bigrow)


def answer_procs(p: Program, bank: str) -> None:
    """bar (digit k's bar, hb cells high, the winner bi brighter) and big (the answer bi in the ROM's font)."""
    answer_bodies(*(p.proc(n, bank=bank) for n in ("bar", "big", "bigrow")))


def answer_bodies(bar, big, bigrow) -> None:
    bar.lets(r=0, c="104+8*(k==bi)").jump_unless("hb", "end").label("cell")  # BASIC cleared the bars' cells
    bar.poke(f"{ATTR + 32 * BARS[1] + BARS[0]}+k-32*r", "c")
    bar.let("r", "r+1").jump_if("r<hb", "cell").label("end")
    big.let("r", 0).label("row").call("bigrow").let("r", "r+1").jump_if("r<8", "row")
    bigrow.lets(b="peek(FONT+8*bi+r)", c=0).label("bit")
    bigrow.let("on", "b>127")
    bigrow.poke(f"{ATTR + 32 * BIG[1] + BIG[0]}+32*r+c", "112*on")
    bigrow.lets(b="2*(b-128*on)", c="c+1").jump_if("c<8", "bit")

"""The Enigma, in the ROM calculator's language (calc.py), and the search for a message's starting position.

Given the day's key (wheel order, rings, plugboard) and a crib (the words a signal is guessed to begin with), the
Spectrum tries every starting position of the four rotors, 26^4 = 456,976 of them: steps the rotors as the machine
does, enciphers the first ciphertext letter, and compares it with the crib's first letter; only on a match does it
go on to the next. Most positions fail on the first letter.

Tables in memory (one byte each): the plugboard; each rotor's wiring forwards and backwards, doubled (52 bytes) so
"letter + offset" needs no remainder; the reflector; MOD, 0-77 mod 26, so "wiring - offset + 26" needs none either.
A pass through rotor k: c = MOD[F_k[c + s_k] - s_k + 26], with s_k = position - ring (mod 26).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "challenge"))
import enigma as ref  # noqa: E402
from calc import Program  # noqa: E402

ORG = 0x8000
TAB = 0x7000                           # tables, then the ciphertext, the crib and the output
BANK = 0xF000
N_ROT = 4


def layout(key: dict, cipher: str, crib: str) -> tuple[dict[int, bytes], dict]:
    e = ref.Enigma(key["reflector"], key["rotors"], key["rings"], key["plugs"])
    a, blobs, at = TAB, {}, {}

    def put(name, data):
        nonlocal a
        at[name], blobs[a] = a, bytes(data)
        a += len(data)
    put("PLUG", e.plug)
    for k in range(N_ROT):
        put(f"F{k}", e.fwd[k] * 2)
        put(f"B{k}", e.back[k] * 2)
    put("REFL", e.refl)
    put("MOD", [v % 26 for v in range(78)])
    put("CIPH", [ord(c) - 65 for c in cipher])
    put("CRIB", [ord(c) - 65 for c in crib])
    put("OUT", [0] * len(cipher))
    put("FLAGS", [0] * 8)  # 0 found, 1 most crib letters matched in the block, 2-5 where, 6-7 the block (p0, p1)
    at["N"], at["NCRIB"] = len(cipher), len(crib)
    at["RINGS"] = [ord(c) - 65 for c in key["rings"]]
    at["NOTCH"] = [sorted(n)[0] if n else 99 for n in e.notch]  # one notch each (rotors I-V)
    return blobs, at


ATTR = 0x5800
STRIP_ROW, STRIP_COL = 15, 6           # rotor k's alphabet on row 15 + k from column 6; its position lit
NORMAL, LIT = 4, 48                    # green letters; the position black on yellow


def build(key: dict, cipher: str, crib: str, display: bool = True) -> tuple[dict[int, bytes], dict, Program]:
    """display: the two right-hand rotors' positions lit in their alphabet strips as they move (BASIC lights the
    two left-hand ones between blocks)."""
    blobs, at = layout(key, cipher, crib)
    consts = {k: v for k, v in at.items() if isinstance(v, int)}
    p = Program(BANK, consts=consts)
    rings, notch = at["RINGS"], at["NOTCH"]
    offs = p.proc("offs")  # s_k = p_k - ring_k (mod 26)
    for k in range(1, N_ROT):
        offs.let(f"s{k}", f"peek(MOD+q{k}+{26 - rings[k]})")
    stp = p.proc("stp")  # the right three rotors step, with the middle rotor's double step
    stp.jump_unless(f"q2=={notch[2]}", "nm").lets(q2="peek(MOD+q2+1)", q1="peek(MOD+q1+1)").jump("r")
    stp.label("nm").jump_unless(f"q3=={notch[3]}", "r").let("q2", "peek(MOD+q2+1)")
    stp.label("r").let("q3", "peek(MOD+q3+1)").call("offs")
    enc = p.proc("enc")  # c -> its Enigma image at the current offsets
    enc.let("c", "peek(PLUG+c)")
    for k in reversed(range(N_ROT)):
        enc.let("c", f"peek(MOD+peek(F{k}+c+s{k})-s{k}+26)")
    enc.let("c", "peek(REFL+c)")
    for k in range(N_ROT):
        enc.let("c", f"peek(MOD+peek(B{k}+c+s{k})-s{k}+26)")
    enc.let("c", "peek(PLUG+c)")
    dec = p.proc("dec", set_mem=True)  # the whole message from the position in FLAGS+2..5
    dec.lets(**{f"q{k}": f"peek(FLAGS+{2 + k})" for k in range(N_ROT)})
    dec.let("s0", f"peek(MOD+q0+{26 - rings[0]})").call("offs").let("i", 0)
    dec.label("l").call("stp").let("c", "peek(CIPH+i)").call("enc").poke("OUT+i", "c")
    dec.let("i", "i+1").jump_if("i<N", "l")
    tri = p.proc("try")  # does the crib come out from position p0..p3? i = crib letters matched
    tri.lets(q0="p0", q1="p1", q2="p2", q3="p3", i=0).call("offs")
    tri.label("l").call("stp").let("c", "peek(CIPH+i)").call("enc")
    tri.jump_unless("c==peek(CRIB+i)", "x").let("i", "i+1").jump_if("i<NCRIB", "l")
    tri.label("x")
    best = p.proc("best")  # the longest partial match of the block, for BASIC to show
    best.jump_unless("i>peek(FLAGS+1)", "e").poke("FLAGS+1", "i")
    for k in range(N_ROT):
        best.poke(f"FLAGS+{2 + k}", f"p{k}")
    best.label("e")
    strip = [ATTR + 32 * (STRIP_ROW + k) + STRIP_COL for k in range(N_ROT)]
    row = p.proc("row")  # the right-hand rotor's 26 positions; stops on a hit (FLAGS+0 = 1)
    row.let("p3", 0).label("r")
    if display:
        row.poke(f"{strip[3]}+p3", LIT)
    row.call("try").jump_if("i>=NCRIB", "hit").call("best")
    if display:
        row.poke(f"{strip[3]}+p3", NORMAL)
    row.let("p3", "p3+1").jump_if("p3<26", "r").jump("end")
    row.label("hit").call("best").poke("FLAGS", 1)
    row.label("end")
    blk = p.proc("block", set_mem=True)  # all 676 positions of the two right rotors for the current p0, p1
    blk.lets(p0="peek(FLAGS+6)", p1="peek(FLAGS+7)")  # BASIC chooses the block
    blk.let("s0", f"peek(MOD+p0+{26 - rings[0]})").poke("FLAGS+1", 0).let("p2", 0)
    blk.label("m")
    if display:
        blk.poke(f"{strip[2]}+p2", LIT)
    blk.call("row").jump_if("peek(FLAGS)", "end")
    if display:
        blk.poke(f"{strip[2]}+p2", NORMAL)
    blk.let("p2", "p2+1").jump_if("p2<26", "m")
    blk.label("end")
    return blobs, at, p


def assemble(p: Program) -> tuple[bytes, dict]:
    return p.assemble(ORG)

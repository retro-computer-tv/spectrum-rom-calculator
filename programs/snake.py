"""Snake, written entirely in the ROM's calculator language.

The program contains no machine code of its own except one RST 28h (enter the calculator) and one RET per
procedure. Everything else is calculator literals: arithmetic, PEEK of LAST-K for the keys, PEEK of the attribute
cells for collisions, and USR calls (a calculator literal too) into the ROM's own POKE, BEEP and PAUSE commands.

The board is the attribute grid. A snake cell's attribute is green paper plus, in the ink bits, the direction to
the next cell towards the head (1 right, 2 left, 3 down, 4 up), so the tail follows the body without a list.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calc import Program  # noqa: E402

ORG, AREA, KT = 0x8000, 0xFE00, 0xFD00  # KT: 256-byte table, LAST-K code -> direction
ATTR, WALL, FOOD, BODY, HEAD, CRASH = 22528, 72, 214, 32, 120, 215  # white head; food flashes red/yellow, a crash red/white
FONT = 0x3D80  # the ROM's '0' glyph
K = dict(ATTR=ATTR, WALL=WALL, FOOD=FOOD, BODY=BODY, HEAD=HEAD, CRASH=CRASH, KT=KT, FONT=FONT)


def key_table() -> bytes:
    """q a o p, the cursor keys 7 6 5 8, and CAPS+5..8 (the codes a PC's arrow keys give in emulators)."""
    t = bytearray(256)
    for d, codes in {4: (113, 55, 11), 3: (97, 54, 10), 2: (111, 53, 8), 1: (112, 56, 9)}.items():
        for c in codes:
            t[c] = d
    return bytes(t)


def delta(d: str) -> str:
    """Address step for direction d: right +1, left -1, down +32, up -32."""
    return f"(({d})==1)-(({d})==2)+32*((({d})==3)-(({d})==4))"


def build() -> tuple[bytes, dict, Program]:
    p = Program(AREA, consts=K)
    main = p.proc("main", set_mem=True)
    keys, move, step, eat, food, tail, walls, digits = (p.proc(n) for n in ("keys", "move", "step", "eat", "food",
                                                                           "tail", "walls", "digits"))

    # walls: rows 1 and 23, columns 0 and 31
    walls.let("i", 0).label("row")
    walls.poke("ATTR+32+i", "WALL").poke("ATTR+736+i", "WALL")
    walls.let("i", "i+1").jump_if("i<32", "row")
    walls.let("i", 1).label("col")
    walls.poke("ATTR+32*i", "WALL").poke("ATTR+32*i+31", "WALL")
    walls.let("i", "i+1").jump_if("i<24", "col")

    # keys: the last key pressed (LAST-K, kept by the ROM's keyboard interrupt) through the table; no reversing
    keys.let("n", "peek(KT+peek(23560))")
    keys.jump_if("(n==0) or (n+d==3) or (n+d==7)", "same")
    keys.let("d", "n").label("same")

    # food: the ROM's own RND formula, computed here (seed = (75*(seed+1)) mod 65537 - 1), until an empty cell
    food.label("again")
    food.let("seed", "(75*(seed+1))%65537-1")
    food.let("f", "ATTR+32*(2+seed%21)+1+(seed//21)%30")
    food.jump_if("peek(f)!=0", "again")
    food.poke("f", "FOOD")

    # tail: read its direction, clear it, step
    tail.let("t", "peek(ta)-BODY")
    tail.poke("ta", 0)
    tail.let("ta", f"ta+{delta('t')}")

    # digits: the score in the top right corner, drawn from the ROM's font into the screen's pixel bytes
    digits.lets(tens="score//10", units="score%10", r=0).label("row")
    digits.poke("16384+30+256*r", "peek(FONT+8*tens+r)").poke("16384+31+256*r", "peek(FONT+8*units+r)")
    digits.let("r", "r+1").jump_if("r<8", "row")

    # move: the old head becomes body (its attribute's ink bits remember the way on), step, look at the new cell
    move.poke("ha", "BODY+d")
    move.let("ha", f"ha+{delta('d')}")
    move.let("v", "peek(ha)")
    move.jump_if("v==FOOD", "eat")
    move.jump_if("v!=0", "dead")
    move.call("step").jump("done")
    move.label("eat").call("eat").jump("done")
    move.label("dead")
    move.poke("ha", "CRASH").let("alive", 0)
    move.label("done")
    step.poke("ha", "HEAD").call("tail")
    step.call("out", 254, 16).call("out", 254, 0)  # a click per step: the speaker bit up and down
    eat.poke("ha", "HEAD").let("score", "score+1").call("digits")
    eat.beep("0.015", "12+score")
    eat.let("speed", "3-(score>4)-(score>12)")  # faster as it grows
    eat.call("food")

    main.poke(23560, 0)  # forget the key that started the game
    main.lets(seed="peek(23672)+256*peek(23673)", score=0, alive=1, d=1, speed=3)  # seed from the frame counter
    main.call("walls").call("digits")
    main.lets(ta="ATTR+32*12+14", ha="ATTR+32*12+16")
    main.poke("ta", "BODY+1").poke("ta+1", "BODY+1").poke("ha", "HEAD")
    main.call("food")
    main.label("loop")
    main.call("keys").call("move").pause("speed")
    main.jump_if("alive", "loop")
    main.beep("0.4", "-20")
    code, addrs = p.assemble(ORG)
    return code, addrs, p


BASIC = ["10 BORDER 0: PAPER 0: INK 0: BRIGHT 0: CLS",
         '20 PRINT AT 0,0; PAPER 1; INK 7; BRIGHT 1;" SNAKE  CALCULATOR CODE  SCORE  "',
         f"30 RANDOMIZE USR {ORG}",
         '40 PRINT AT 11,10; PAPER 2; INK 7; BRIGHT 1;" GAME OVER "',
         '50 PRINT AT 13,6; PAPER 0; INK 6;" PRESS A KEY TO PLAY ": PAUSE 0: GO TO 10']


class Player:
    """Plays through the keyboard matrix like a careful player: towards the food by the shortest free path, but
    only into a space big enough for the snake; otherwise into the largest space."""

    KEY = {1: "p", 2: "o", 3: "a", 4: "q"}
    STEP = {1: 1, 2: -1, 3: 32, 4: -32}

    def __init__(self):
        self.prev, self.key, self.left = None, None, 0

    def __call__(self, m, n):
        if self.left:  # finish the key press: the ROM's keyboard interrupt puts it in LAST-K
            self.left -= 1
            m.keyrows = hold(self.key)
            return
        mem = m.sim.memory
        a = [mem[ATTR + i] for i in range(768)]
        ha = self.var(m, "ha") - ATTR
        if not 33 <= ha < 735 or a[ha] != HEAD or ha == self.prev:
            return
        self.prev = ha  # decide once per step, just after it
        length = sum(1 for v in a if BODY < v <= BODY + 4) + 1
        free = lambda c: 0 <= c < 768 and a[c] in (0, FOOD)  # noqa: E731
        food = [i for i, v in enumerate(a) if v == FOOD]
        best, choice = None, None
        for d, s in self.STEP.items():
            c = ha + s
            if not free(c):
                continue
            room = self.area(a, c)
            dist = self.dist(a, c, food[0]) if food else None
            key = (room >= length + 2, dist is not None, -(dist or 0), room)
            if best is None or key > best:
                best, choice = key, d
        if choice is not None and choice != self.var(m, "d"):
            self.key, self.left = self.KEY[choice], 1
            m.keyrows = hold(self.key)

    @staticmethod
    def var(m, name):
        from zxfloat import decode
        slot = PROG.slots[name]
        return int(decode(bytes(m.sim.memory[AREA + 5 * slot:AREA + 5 * slot + 5])))

    @staticmethod
    def area(a, start):
        seen, q = {start}, deque([start])
        while q:
            c = q.popleft()
            for s in (1, -1, 32, -32):
                nb = c + s
                if 0 <= nb < 768 and nb not in seen and a[nb] in (0, FOOD):
                    seen.add(nb)
                    q.append(nb)
        return len(seen)

    @staticmethod
    def dist(a, start, goal):
        prev, q = {start: 0}, deque([start])
        while q:
            c = q.popleft()
            if c == goal:
                return prev[c]
            for s in (1, -1, 32, -32):
                nb = c + s
                if 0 <= nb < 768 and nb not in prev and a[nb] in (0, FOOD):
                    prev[nb] = prev[c] + 1
                    q.append(nb)
        return None


CODE, ADDRS, PROG = build()

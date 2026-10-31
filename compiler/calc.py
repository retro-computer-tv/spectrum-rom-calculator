"""A compiler for the Spectrum ROM's hidden calculator language.

The 48K ROM's floating-point calculator (RST 28h, CALCULATE at 0x335B) runs a byte-coded stack language: 66
literals (arithmetic, functions, comparisons, jumps, a loop counter, 32 memory slots, PEEK, IN and USR). BASIC
itself uses it for every sum. This module turns readable source (Python expressions) into those bytes.

A Program is a list of procedures. Each procedure is laid out as

    EF            RST 28h   (Z80: enter the calculator)
    ...           calculator literals
    38 C9         end-calc, RET (Z80)

so the only Z80 instructions of ours are one RST 28h and one RET per procedure. A procedure calls another with
`stk <address>; usr-no; delete` (the ROM's USR is itself a calculator literal), and calls ROM routines the same way:
POKE (0x1E80), PLOT (0x22DC), BEEP (0x03F8), PAUSE (0x1F3A), OUT (0x1E7A).

Memory: st-mem/get-mem address MEM+5n for n up to 31. The ROM resets MEM (0x5C68) at every BASIC statement, so a
program's entry procedure first POKEs MEM to point at its own 160-byte area: 32 variables. Slots 0-5 are left to the
ROM (n-mod-m, BEEP, SIN, SQR, PRINT-FP use mem-0..5), ours start at 6.
"""
from __future__ import annotations

import ast
from fractions import Fraction

LIT = {
    "jump-true": 0x00, "exchange": 0x01, "delete": 0x02, "subtract": 0x03, "multiply": 0x04, "division": 0x05,
    "to-power": 0x06, "or": 0x07, "and": 0x08, "le": 0x09, "ge": 0x0A, "ne": 0x0B, "gt": 0x0C, "lt": 0x0D,
    "eq": 0x0E, "addition": 0x0F, "negate": 0x1B, "sin": 0x1F, "cos": 0x20, "tan": 0x21, "asn": 0x22, "acs": 0x23,
    "atn": 0x24, "ln": 0x25, "exp": 0x26, "int": 0x27, "sqr": 0x28, "sgn": 0x29, "abs": 0x2A, "peek": 0x2B,
    "in": 0x2C, "usr-no": 0x2D, "not": 0x30, "duplicate": 0x31, "n-mod-m": 0x32, "jump": 0x33, "stk-data": 0x34,
    "dec-jr-nz": 0x35, "less-0": 0x36, "greater-0": 0x37, "end-calc": 0x38, "truncate": 0x3A,
}
CONST = {0: 0xA0, 1: 0xA1, Fraction(1, 2): 0xA2, 10: 0xA4}  # stk-zero, stk-one, stk-half, stk-ten
ROM = {"poke": 0x1E80, "plot": 0x22DC, "beep": 0x03F8, "pause": 0x1F3A, "out": 0x1E7A, "cls": 0x0D6B}
MEM, MEMBOT = 0x5C68, 0x5C92
FUNCS = {"int": "int", "abs": "abs", "sqr": "sqr", "sin": "sin", "cos": "cos", "tan": "tan", "atn": "atn",
         "exp": "exp", "ln": "ln", "sgn": "sgn", "peek": "peek", "inp": "in", "usr": "usr-no"}
BIN = {ast.Add: "addition", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "division", ast.Pow: "to-power"}
# The comparison literals 09-0E can't be used in a literal stream: CALCULATE loads B from BREG before calling the
# routine, and `compare` takes its operation from B, so every one of them would do BREG's comparison (only BASIC's
# fp-calc-2 path sets B). Comparisons are compiled as a subtraction and a sign test, which is what the ROM does too.
CMP = {ast.Lt: ("less-0",), ast.Gt: ("greater-0",), ast.LtE: ("greater-0", "not"), ast.GtE: ("less-0", "not"),
       ast.Eq: ("not",), ast.NotEq: ("not", "not")}


def stk_data(x) -> bytes:
    """stk-data operand bytes for x: small-integer form for integers in range (the ROM's fast paths), else the
    shortest compressed float (first byte: mantissa length-1 in bits 7-6, exponent-0x50 in bits 5-0, or 0 and the
    exponent in the next byte)."""
    x = Fraction(x)
    if x.denominator == 1 and -65535 <= x <= 65535:
        v = int(x) & 0xFFFF
        sign = 0xFF if x < 0 else 0
        mant = bytes([sign, v & 0xFF, v >> 8])
        while mant and mant[-1] == 0:
            mant = mant[:-1]
        mant = mant or b"\0"
        # exponent byte 0xB0 + 0x50 wraps to 0x00: the small-integer form
        return bytes([(len(mant) - 1) << 6, 0xB0]) + mant
    import sys
    from pathlib import Path
    from zxfloat import encode_full
    b = encode_full(x)
    mant = b[1:]
    while len(mant) > 1 and mant[-1] == 0:
        mant = mant[:-1]
    e = (b[0] - 0x50) & 0xFF
    head = (len(mant) - 1) << 6
    return (bytes([head | e]) if 0 < e < 0x40 else bytes([head, e])) + mant


class Proc:
    """One calculator procedure: literals, labels and pending jumps."""

    def __init__(self, prog: Program, name: str, bank: str = "main", exit_bank: str | None = None):
        self.prog, self.name = prog, name
        self.out: list = []  # ints, ("rel", label), ("addr", proc) placeholders
        self.bank, self.exit_bank = bank, exit_bank or bank  # MEM bank on entry and on return
        self.cur = bank  # the bank st-mem/get-mem refer to at this point of the code

    # low level ---------------------------------------------------------------------------------------------
    def op(self, *names):
        for n in names:
            self.out.append(LIT[n] if isinstance(n, str) else n)
        return self

    def const(self, x):
        x = Fraction(x)
        if x in CONST:
            self.out.append(CONST[x])
        else:
            self.out += [LIT["stk-data"], *stk_data(x)]
        return self

    def label(self, name):
        self.out.append(("label", name))
        return self

    def jump(self, label):
        self.out += [LIT["jump"], ("rel", label)]
        return self

    def jump_if(self, src, label):
        self.expr(src)
        self.out += [LIT["jump-true"], ("rel", label)]
        return self

    def jump_unless(self, src, label):
        self.expr(src)
        self.out += [LIT["not"], LIT["jump-true"], ("rel", label)]
        return self

    # values ------------------------------------------------------------------------------------------------
    def get(self, name):
        self.out.append(0xE0 + self.prog.slot(name, self.cur))
        return self

    def put(self, name):
        self.out.append(0xC0 + self.prog.slot(name, self.cur))
        return self

    def use(self, bank):
        """Point MEM at another bank's 32 slots (values on the calculator stack are unaffected)."""
        area = self.prog.banks[bank]
        self.poke(MEM, area & 0xFF).poke(MEM + 1, area >> 8)
        self.cur = bank
        return self

    def let(self, name, src):
        self.expr(src)
        self.put(name)
        self.op("delete")
        return self

    def lets(self, **kw):
        for k, v in kw.items():
            self.let(k, str(v))
        return self

    def expr(self, src):
        self._node(ast.parse(str(src), mode="eval").body)
        return self

    def _node(self, n):
        if isinstance(n, ast.Constant):
            self.const(n.value)
        elif isinstance(n, ast.Name):
            if n.id in self.prog.consts:
                self.const(self.prog.consts[n.id])
            else:
                self.get(n.id)
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) and isinstance(n.right, ast.Constant) \
                and n.right.value == 2:
            self._node(n.left)
            self.op("duplicate", "multiply")
        elif isinstance(n, ast.BinOp) and type(n.op) in BIN:
            self._node(n.left)
            self._node(n.right)
            self.op(BIN[type(n.op)])
        elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Mod, ast.FloorDiv)):
            self._node(n.left)
            self._node(n.right)
            self.op("n-mod-m")  # leaves N mod M, INT(N/M)
            self.op("delete") if isinstance(n.op, ast.Mod) else self.op("exchange", "delete")
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            self._node(n.operand)
            self.op("negate")
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            self._node(n.operand)
            self.op("not")
        elif isinstance(n, ast.Compare) and len(n.ops) == 1:
            self._node(n.left)
            self._node(n.comparators[0])
            self.op("subtract", *CMP[type(n.ops[0])])
        elif isinstance(n, ast.BoolOp):
            self._node(n.values[0])
            for v in n.values[1:]:
                self._node(v)
                self.op("and" if isinstance(n.op, ast.And) else "or")
        elif isinstance(n, ast.Call) and n.func.id in FUNCS:
            for a in n.args:
                self._node(a)
            self.op(FUNCS[n.func.id])
        elif isinstance(n, ast.Call) and n.func.id in self.prog.procs:
            self.call(n.func.id, *n.args)
        else:
            raise SyntaxError(f"calc: can't compile {ast.dump(n)}")

    # calls -------------------------------------------------------------------------------------------------
    def call(self, target, *args, keep=False):
        """Push args, then the routine's address, then usr-no. The ROM routine pops its own operands; usr-no
        leaves BC on the stack, which is deleted unless keep."""
        for a in args:
            self._node(a) if isinstance(a, ast.AST) else self.expr(a)
        if isinstance(target, int):
            self.const(target)
        elif target in self.prog.procs:  # a procedure: address known only at layout, so a fixed-length integer
            callee = self.prog.procs[target]
            if callee.bank != self.cur:
                raise ValueError(f"{self.name}: calls {target} (bank {callee.bank}) with bank {self.cur} in use")
            self.out += [LIT["stk-data"], 0x80, 0xB0, 0x00, ("lo", target), ("hi", target)]
        else:
            self.const(ROM[target])
        self.op("usr-no")
        if not keep:
            self.op("delete")
        if isinstance(target, str) and target in self.prog.procs:
            self.cur = self.prog.procs[target].exit_bank
        return self

    def poke(self, addr, val):
        return self.call("poke", addr, val)

    def plot(self, x, y):
        return self.call("plot", x, y)

    def beep(self, dur, pitch):
        return self.call("beep", dur, pitch)

    def pause(self, frames):
        return self.call("pause", frames)

    # layout ------------------------------------------------------------------------------------------------
    def size(self) -> int:
        return 3 + sum(1 for x in self.out if not (isinstance(x, tuple) and x[0] == "label"))

    def bytes_at(self, org: int, addrs: dict) -> bytes:
        body, labels, fix = [], {}, []
        for x in self.out:
            if isinstance(x, tuple) and x[0] == "label":
                labels[x[1]] = org + 1 + len(body)
            elif isinstance(x, tuple):
                fix.append((len(body), x))
                body.append(0)
            else:
                body.append(x)
        for i, (kind, ref) in fix:
            if kind == "rel":
                d = labels[ref] - (org + 1 + i)
                if not -128 <= d <= 127:
                    raise ValueError(f"{self.name}: jump to {ref} out of range ({d})")
                body[i] = d & 0xFF
            else:
                body[i] = addrs[ref] & 0xFF if kind == "lo" else addrs[ref] >> 8
        return bytes([0xEF, *body, 0x38, 0xC9])


class Program:
    """banks: extra 160-byte areas of 32 slots each (name -> address). A procedure works in one bank at a time;
    `use` switches MEM, and calls check that the callee expects the bank in use."""

    def __init__(self, mem_area: int, consts: dict | None = None, banks: dict | None = None):
        self.mem_area = mem_area  # 160 bytes for 32 slots
        self.banks = {"main": mem_area, **(banks or {})}
        self.consts = consts or {}
        self.procs: dict[str, Proc] = {}
        self.bank_slots: dict[str, dict[str, int]] = {b: {} for b in self.banks}
        self.slots = self.bank_slots["main"]

    def slot(self, name: str, bank: str = "main") -> int:
        slots = self.bank_slots[bank]
        if name not in slots:
            if len(slots) >= 26:
                raise ValueError(f"calc: more than 26 variables in bank {bank}")
            slots[name] = 6 + len(slots)
        return slots[name]

    def proc(self, name: str, set_mem: bool = False, bank: str = "main", exit_bank: str | None = None) -> Proc:
        if name in ROM:
            raise ValueError(f"calc: procedure name {name!r} is a ROM routine's name")
        p = Proc(self, name, bank, exit_bank)
        self.procs[name] = p
        if set_mem:  # POKE MEM, so st-mem/get-mem use our 32 slots
            area = self.banks[bank]
            p.poke(MEM, area & 0xFF).poke(MEM + 1, area >> 8)
        return p

    def assemble(self, org: int) -> tuple[bytes, dict]:
        for p in self.procs.values():
            if p.cur != p.exit_bank:
                raise ValueError(f"{p.name}: ends in bank {p.cur}, declared {p.exit_bank}")
        addrs, a = {}, org
        for name, p in self.procs.items():
            addrs[name] = a
            a += p.size()
        code = b"".join(p.bytes_at(addrs[n], addrs) for n, p in self.procs.items())
        return code, addrs

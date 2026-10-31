"""The Spectrum's five-byte floating-point form: exponent, then a 32-bit mantissa whose top bit is the sign."""
from __future__ import annotations

from fractions import Fraction


def encode_full(x: Fraction) -> bytes:
    x = Fraction(x)
    if x == 0:
        return bytes(5)
    s = 0x80 if x < 0 else 0
    a = abs(x)
    e = a.numerator.bit_length() - a.denominator.bit_length() + 128
    while Fraction(2) ** (e - 128) <= a:
        e += 1
    while Fraction(2) ** (e - 129) > a:
        e -= 1
    m = a * Fraction(2) ** (160 - e)
    q = int(m + Fraction(1, 2))
    if q >= 1 << 32:
        q >>= 1
        e += 1
    return bytes([e, ((q >> 24) & 0x7F) | s, (q >> 16) & 0xFF, (q >> 8) & 0xFF, q & 0xFF])

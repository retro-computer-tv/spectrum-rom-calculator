"""A reference Enigma (Wehrmacht I/M3 and naval M4) in Python, checked against a real message: the U-264 signal of
19 November 1942 first broken by the M4 Project in 2006 (bytereef.org/m4-project-first-break.html).
"""
from __future__ import annotations

A = ord("A")
ROTORS = {  # wiring, turnover notch(es)
    "I": ("EKMFLGDQVZNTOWYHXUSPAIBRCJ", "Q"), "II": ("AJDKSIRUXBLHWTMCQGZNPYFVOE", "E"),
    "III": ("BDFHJLCPRTXVZNYEIWGAKMUSQO", "V"), "IV": ("ESOVPZJAYQUIRHXLNFTGKDCMWB", "J"),
    "V": ("VZBRGITYUPSDNHLXAWMJQOFECK", "Z"), "VI": ("JPGVOUMFYQBENHZRDKASXLICTW", "ZM"),
    "VII": ("NZJHGRCXMYSWBOUFAIVLPEKQDT", "ZM"), "VIII": ("FKQHTLXOCBJSPDZRAMEWNIUYGV", "ZM"),
    "Beta": ("LEYJVCNIXWPBQMDRTAKZGFUHOS", ""), "Gamma": ("FSOKANUERHMBTIYCWLQPZXVGJD", ""),
}
REFLECTORS = {"B": "YRUHQSLDPXNGOKMIEBFZCWVJAT", "C": "FVPJIAOYEDRZXWGCTKUQSBNMHL",
              "B-thin": "ENKQAUYWJICOPBLMDXZVFTHRGS", "C-thin": "RDOBJNTKVEHMLFCWZAXGYIPSUQ"}

U264 = {
    "reflector": "B-thin", "rotors": ["Beta", "II", "IV", "I"], "rings": "AAAV", "start": "VJNA",
    "plugs": "AT BL DF GJ HM NW OP QY RZ VX",
    "cipher": ("nczwvusxpnyminhzxmqxsfwxwlkjahshnmcoccakuqpmkcsmhkseinjusblkiosxckubhmllx"
               "csjusrrdvkohulxwccbgvliyxeoahxrhkkfvdrewezlxobafgyujqukgrtvukameurbveksuh"
               "hvoyhabcjwmaklfklmyfvnrizrvvrtkofdanjmolbgffleoprgtflvrhowopbekvwmuqfmpwp"
               "armfhagkxiibg").upper(),
    "plain": ("vonvonjlooksjhffttteinseinsdreizwoyyqnnsneuninhaltxxbeiangriffunterwasser"
              "gedruecktywabosxletztergegnerstandnulachtdreinuluhrmarquantonjotaneunacht"
              "seyhsdreiyzwozwonulgradyachtsmystossenachxeknsviermbfaelltynnnnnnoooviery"
              "sichteinsnull").upper(),
}


class Enigma:
    """rotors left to right (an M4's Greek wheel first; it never steps). Positions and rings as letters."""

    def __init__(self, reflector: str, rotors: list[str], rings: str, plugs: str = ""):
        self.refl = [ord(c) - A for c in REFLECTORS[reflector]]
        self.names = rotors
        self.fwd = [[ord(c) - A for c in ROTORS[r][0]] for r in rotors]
        self.back = [[0] * 26 for _ in rotors]
        for k, w in enumerate(self.fwd):
            for i, o in enumerate(w):
                self.back[k][o] = i
        self.notch = [{ord(c) - A for c in ROTORS[r][1]} for r in rotors]
        self.rings = [ord(c) - A for c in rings]
        self.plug = list(range(26))
        for pair in plugs.split():
            a, b = ord(pair[0]) - A, ord(pair[1]) - A
            self.plug[a], self.plug[b] = b, a
        self.pos = [0] * len(rotors)

    def set(self, start: str) -> None:
        self.pos = [ord(c) - A for c in start]

    def step(self) -> None:
        """The three right-hand rotors, with the middle rotor's double step."""
        p, n = self.pos, len(self.pos)
        r, m, l_ = n - 1, n - 2, n - 3
        if p[m] in self.notch[m]:
            p[m] = (p[m] + 1) % 26
            p[l_] = (p[l_] + 1) % 26
        elif p[r] in self.notch[r]:
            p[m] = (p[m] + 1) % 26
        p[r] = (p[r] + 1) % 26

    def letter(self, c: int) -> int:
        self.step()
        c = self.plug[c]
        for k in reversed(range(len(self.fwd))):
            s = self.pos[k] - self.rings[k]
            c = (self.fwd[k][(c + s) % 26] - s) % 26
        c = self.refl[c]
        for k in range(len(self.fwd)):
            s = self.pos[k] - self.rings[k]
            c = (self.back[k][(c + s) % 26] - s) % 26
        return self.plug[c]

    def text(self, s: str) -> str:
        return "".join(chr(self.letter(ord(ch) - A) + A) for ch in s)


def u264() -> Enigma:
    m = U264
    e = Enigma(m["reflector"], m["rotors"], m["rings"], m["plugs"])
    e.set(m["start"])
    return e

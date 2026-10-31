"""Compile the programs and check them against the tapes in run/: python build.py

Each program's bytes are compiled from its source and looked for in its tape, so you can change a program, see what the
compiler makes of it, and know the unchanged ones are exactly what the tapes hold. Needs Python 3.11+ and numpy.
"""
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in ("compiler", "programs", "network"):
    sys.path.insert(0, str(HERE / folder))


def tape_data(name: str) -> bytes:
    """Every data block of a .tap, joined."""
    raw = (HERE / "run" / f"{name}.tap").read_bytes()
    out, i = bytearray(), 0
    while i < len(raw):
        n = struct.unpack_from("<H", raw, i)[0]
        block = raw[i + 2:i + 2 + n]
        if block[0] == 0xFF:
            out += block[1:-1]
        i += 2 + n
    return bytes(out)


def check(name: str, code: bytes) -> bool:
    found = code in tape_data(name)
    print(f"{name}: {len(code):,} bytes compiled, {'the same as' if found else 'NOT the same as'} {name}.tap")
    return found


def main() -> int:
    ok = True
    import snake
    ok &= check("snake", snake.CODE)
    import scene
    code, _, _ = scene.build(256, 176)
    ok &= check("raytrace", code)
    import wireframe
    code, _, _ = wireframe.build_smooth(100000)
    ok &= check("cube", code)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

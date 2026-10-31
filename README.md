# The ZX Spectrum's ROM calculator, as a language

Programs written in the byte-coded language of the 48K Spectrum's ROM calculator, the one BASIC uses for its sums, and the compiler that makes them. From the Retro Computer TV film *The Computer Hidden Inside the ZX Spectrum*.

Nothing here needs a modified machine. Each tape is a BASIC loader plus our code, and the ROM does the rest.

## Run them

Load any tape from `run/` in an emulator with a 48K Spectrum selected (Fuse, ZEsarUX, Spectaculator, Speccy and others): open the file, and most emulators start it for you. If not, type `LOAD ""` and press ENTER.

On a real 48K, play the `.wav` beside the tape into the EAR socket and type `LOAD ""`.

| Tape | What it does | Time on a 48K |
|---|---|---|
| `run/readmywriting.tap` | Draw a digit with the keys. The Spectrum reads it, shows its working and says it. | 6 to 7 s a digit |
| `run/selftaught.tap` | The same, with the network the Spectrum trained itself. | about 7 s a digit |
| `run/snake.tap` | Snake. Q, A, O, P, or 5, 6, 7, 8, or the arrow keys. | |
| `run/cube.tap` | A spinning wireframe cube, drawn without flicker. | |
| `run/raytrace.tap` | A mirrored sphere on a chequered floor, full screen. | about 71 minutes |
| `run/enigma.tap` | Finds U-264's message setting, given the day's key and a crib, and types the decode. | about 8 h 35 min |
| `run/portrait.tap` | A ray-traced ZX Spectrum 48K, drawn by its own ROM. | about 2 h 30 min |

Read My Writing's keys: 5, 6, 7 and 8 move (two at once for a diagonal). 0 lifts or lowers the pen, which starts lifted. 9 is the rubber, C clears, ENTER reads. Draw it big.

The tapes hold none of the ROM. Emulators include it under Amstrad's permission. A real Spectrum has its own.

## The language

The ROM's calculator runs bytes called literals on a stack of five-byte numbers. A procedure here looks like this:

```
EF            RST 28h: enter the calculator
...           calculator literals
38 C9         end-calc, then RET
```

A procedure calls another with the literal `usr-no`, and calls the ROM's own PLOT, POKE and BEEP the same way. Reading the keys, moving, testing and drawing all happen in literals. The things that get in the way:

- A jump reaches 127 bytes at most, so long procedures are split.
- The six comparison literals all read a register that only BASIC's own route sets, so a comparison is compiled as a subtraction and a sign test.
- The calculator addresses 32 memory slots at a time, so large programs switch between banks of them.
- The ROM's line routine overwrites the register that holds the calculator's place. The cube needs ten bytes of Z80 around that one call. The speech player, 148 bytes, is the other piece of working Z80.

## What's here

| Folder | Contents |
|---|---|
| `compiler/` | `calc.py`, which turns readable source into literals |
| `programs/` | The programs' sources |
| `network/` | How the reader's network was trained on a PC, and its weights |
| `run/` | The tapes, ready to load, and a `.wav` of each |

## Building

`python build.py` compiles Snake, the cube and the ray tracer from source and checks the bytes against the tapes. It needs Python 3.11 or later with numpy.

## Credits

The calculator is Steve Vickers's work at Nine Tiles, on John Grant's BASIC. Ian Logan and Frank O'Hara documented it in *The Complete Spectrum ROM Disassembly* (1983), and Toni Baker wrote about programming it.

Reading handwriting on a Spectrum has precedents: Artyom Beilis's network (2019) and José Daniel Fernández Santos's book *Artificial Intelligence for the Z80*.

The reader's training data is the UCI Pen-Based Recognition of Handwritten Digits (Alpaydin and Alimoglu, 1998) and Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, 1998), both CC BY 4.0. The network's weights derive from them.

The Enigma message is U-264's signal, first broken in 2006 by Stefan Krah's M4 Project.

Our code is under the MIT licence.

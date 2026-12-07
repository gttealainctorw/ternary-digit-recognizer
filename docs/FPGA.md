# The recognizer on an FPGA

The `fpga/` folder runs the whole pipeline in VHDL on an **ALINX AX301** board
(Intel Cyclone IV EP4CE6F17C8: 6 272 logic elements, 30 M9K memory blocks,
30 9-bit multipliers, 50 MHz clock). The XIAO ESP32S3 Sense is only the
camera: it crops the central 116 × 116 square and sends the raw pixels over a
UART. The FPGA does everything else (3 × 3 mean, flat background, Otsu
threshold, blob cleanup with union-find, robust box, OR reduction, shear
deskew, centering, 14 × 14 counting, and the ternary network), shows the
digit and its margin on its 7-segment displays and sends every intermediate
value to the PC.

Every stage is checked **bit for bit against the Python reference** in
`python/preprocess.py` and `python/ternary_net.py`. The comparisons use
integers, not tolerances.

![Real XIAO frames processed by the FPGA](media/fpga_camera.png)

*Two real camera frames sent to the FPGA. Top: a 9 surrounded by 14 noise
blobs. The FPGA removes them and recognizes the 9 with margin 2 634. Bottom: a
3 with 22 blobs, recognized with margin 2 216. The box and the 196 inputs are
what the FPGA reported, and they equal Python's.*

## Stages

The design was built in five stages, and the frames of earlier stages still
work, so each part can be tested on its own from the PC.

| Stage | What the FPGA does | Who prepares its input |
|---|---|---|
| 1 | Board test: LEDs, displays and UART echo (`fpga/board_test/`) | — |
| 2 | The ternary network 196 → 256 → 10 | The XIAO preprocesses and sends the 196 inputs |
| 3 | Regular preprocessing: 3 × 3 mean, flat background, **exact Otsu threshold** and ink mask | The PC sends the 116 × 116 image |
| 4 | Blob cleanup (union-find labeling in hardware), box, deskew and the 196 inputs | The PC sends the image |
| 5 | **Everything**, with the camera wired straight to the FPGA | The XIAO only takes the picture and sends 13 456 pixels at 2 Mbaud |

```
PC   ─► uart_rx ─┐
                 ├─► frame parser ─► preprocess ─mask─► normalize ─196 inputs─► digit_net ─► displays
XIAO ─► uart_rx ─┘   (arbitration,   (mean, Otsu,      (union-find, box,      (196→256→10)
                      quiet rule)     mask, CRCs)       deskew, 14×14)
                                          │                  │                     │
                                          └──────────────────┴─────────────────────┴─► answer sender ─► uart_tx ─► PC
```

## Results

* **6 153 of 6 272 logic elements (98 %)**, 236 032 memory bits in 29 of 30
  M9K blocks, and 21 of 30 9-bit multipliers. Timing is met at 50 MHz with
  +2.5 ns setup slack (slow 85 °C model) and +0.13 ns hold slack.
* **11.5 images per second** with the camera. Almost all of that time is the
  UART: the image takes 67.3 ms to arrive at 2 Mbaud. Preprocessing runs at
  the pace of the arriving pixels, and the cleanup, normalization and network
  finish about 6.7 ms after the last pixel.
* The network is **serial**: one input per clock, about 210 clocks per hidden
  neuron and about 55 000 clocks (1.1 ms) per image. A single multiplier
  serves the 10 classes of layer 2.

| Module | Logic functions | Registers | Memory bits | 9-bit multipliers |
|---|---:|---:|---:|---:|
| `preprocess` | 1 596 | 878 | 87 296 | 16 |
| `normalize` | 2 548 | 1 153 | 27 648 | 4 |
| `digit_net` | 768 | 379 | 118 016 | 1 |
| `uart_rx` (PC) | 31 | 33 | 0 | 0 |
| `uart_rx` (XIAO) | 28 | 32 | 0 | 0 |
| `uart_tx` | 35 | 21 | 0 | 0 |
| top-level logic | 922 | 344 | 3 072 | 0 |
| **Total** | **5 928** | **2 840** | **236 032** | **21** |

*Per-module numbers are Quartus synthesis estimates; the 6 153 LEs are after
fitting.*

### Verification

| Test | Cases | Result |
|---|---|---|
| `tb_net` (ModelSim) | 500 inputs (250 MNIST, 250 simulated photos) | 0 different from Python, 53 517 clocks per image |
| `tb_preprocess` (ModelSim) | one camera frame, twice | threshold, contrast, CRC-32 of *s* and *f*, and ink count equal |
| `tb_normalize` (ModelSim) | 14 masks, including the hardest cases | 0 errors in all fields and the 196 inputs |
| `tb_digits_fpga`, PC mode (ModelSim) | 4 `B6` images | 0 bytes different |
| `tb_digits_fpga`, XIAO mode (ModelSim) | 4 images, garbage and an extra image | 0 bytes different; garbage ignored, extra image discarded |
| Network alone on the board (`A5` frames) | 12 000 inputs | 0 different from Python |
| Preprocessing on the board (`B5` frames) | 436 images × 2 | 0 differences in threshold, contrast, CRCs, ink and mask |
| Stage 4 on the board (`B6` frames from the PC) | 436 images × 2 | 0 differences in every field of `5D` |
| Camera wired to the FPGA, compared with Python | 50 images, twice | 0 different (1 damaged on the XIAO's USB, skipped) |
| Camera with a digit in front of it | 30 images | 28 compared, 28 equal (2 damaged on the USB) |
| Camera, live | 10 s, twice | 115 answers (11.5/s), 0 errors |
| Invalid frames | bad checksum, truncated frame | answers `EE` |

The board rows were measured with the original version of this design, of
which `fpga/recognizer/` is a translation: same logic, and the same resources
and timing after compilation. The 436 images of the board tests are a
superset of the 340 frames in `data/camera/`.

## Frames

Input frames can arrive on either port; answers always go out on the PC UART
(921 600 baud). The XIAO port runs at 2 000 000 baud.

| Frame | Payload | What it does and the answer |
|---|---|---|
| `A5` | 74 bytes (input *i* in bits 3*i*..3*i*+2) and their sum | the network only; answers `5A` (digit, margin and 10 scores) |
| `A6` | — | the XIAO sees no digit; answers `5B` |
| `B5` | 13 456 pixels | regular preprocessing; answers `5C` (thresholds, CRC-32 of *s* and *f*, ink count and the mask) |
| `B6` | 13 456 pixels | everything; answers `5D` (251 bytes: thresholds, flags, blobs, box, the 196 inputs and the same as `5A`) |
| `C0` / `C1` | — | from the PC only: ignore / listen to the XIAO again |
| (error) | bad sum or truncated frame | answers `EE` |

The XIAO sends images almost nonstop and nobody tells it when the FPGA is
ready, so the frame parser has four extra rules:

* **Quiet rule.** A counter measures the time without bytes from the XIAO, up
  to 2 ms. A XIAO frame can only start after that silence, so pixels that
  happen to be `A5` or `B6` are never taken for headers if the FPGA wakes up
  in the middle of an image.
* **Busy and discard.** `in_progress` is set when an image is accepted and
  cleared when its answer has been sent. An image that arrives while it is
  set is received but does not enter the preprocessing (`discard` = 1) and
  gets no answer.
* **PC priority.** A byte from the PC always wins and drops a half-received
  XIAO frame; otherwise the PC could not even send `C0` to silence the XIAO.
* **Display.** If a `B6` image comes out empty (no contrast or too many
  blobs), the displays show a dash and a blank margin.

![ModelSim simulation of the XIAO port](media/fpga_xiao_port.png)

*ModelSim simulation of the XIAO port (UART sped up 16× to shorten the
simulation). The half image at the start opens no frame, the extra image is
received with `discard` set and gets no answer, and every answer equals
Python's byte for byte.*

## Inside the modules

**`preprocess`** receives the pixels as they arrive and computes
`v = 255 − pixel`, the 3 × 3 mean (multiplying by 7282 ≈ 2¹⁶/9), the local mean
in a radius-19 window (a sequential restoring divider), the histogram, the Otsu
threshold and the ink mask. It works on dual-port synchronous RAMs with a
25-state FSM and a return register that lets it call the divider as a
subroutine. Each pixel is thresholded with the previous frame's threshold as
soon as it is computed, so *f* never has to be stored.

Otsu picks the *t* that maximizes *num²/(w₀w₁)*. Instead of dividing, the FPGA
compares two candidates by **cross-multiplying exact integers**:
*num_a² d_b > num_b² d_a*. The 68-bit *num²* and *w₀w₁* come from the embedded
multipliers in one clock, and the 94-bit cross products are computed and
subtracted serially with a 70-bit adder. On all 340 frames in `data/camera/`,
this gives the same threshold as Otsu in double precision.

**`normalize`** turns the mask into the 196 network inputs in seven steps, with
a 75-state FSM. It is the largest module:

1. **Labeling pass.** Each ink pixel takes the label of an already-seen
   neighbor (N, NE, W or NW) or a new one. When two neighbors carry different
   labels, their roots are joined, the larger pointing to the smaller
   (*union-find*). Each label accumulates its size and box.
2. From the last label to the first, each label adds its size and box to its
   parent's, which is always smaller. The roots end up with the whole blob,
   with no stack and no recursion.
3. Blobs touching two sides of the image are deleted. The largest blob is the
   digit, and the others join it if they are near or large, until nothing
   changes.
4. **Second pass.** The same labels are regenerated, rejected pixels are
   cleared from the mask, and the row and column projections give a box that
   leaves out 1 % of the ink on each side.
5. OR reduction to a longer side of 20 pixels, with the moments *N*, *Sx*,
   *Sy*, *Sxy* and *Syy*.
6. Each row is shifted by `rdiv(N·y − Sy, N)` to correct the slant, clamped
   to ±20, and the image is centered by its center of mass.
7. Each of the 196 inputs counts its 4 pixels of the 28 × 28 field and is
   written into the network's input memory.

All the blob information lives in **one 512 × 54-bit RAM** (3 M9K blocks):
labels 1 to 383, a line buffer with the labels of the previous row, and the
ink and shift of each row of the reduced image. An image with more than 383
provisional labels sets an *overflow* flag and gives an empty output. No test
image reaches that; the worst, pure noise, needs 375.

**`digit_net`** reads one ROM word per hidden neuron: the two 196-bit masks of
the ternary weights (*P* for +1, *N* for −1), the bias and the row of 10
layer-2 weights. It adds or subtracts one input per clock, applies the
clamped ReLU, and accumulates the 10 scores with a single multiplier, one
class per clock. At the end it finds the winner and the runner-up for the
margin. `gen_vhdl.py` writes the ROM (`model_pkg.vhd`) from
`model/model.npz`.

## Wiring

```
XIAO D6 (GPIO43, TX)  ->  AX301 J1 pin 3 (FPGA T14)
XIAO GND              ->  AX301 J1 pin 1 (GND)
PC                    ->  AX301 USB-UART (CP2102, 921 600 baud)
```

Both boards run at 3.3 V, so no level shifter is needed. Load
`arduino/direct_camera/direct_camera.ino` on the XIAO for stage 5, or
`arduino/fpga_camera/fpga_camera.ino` for stage 2 (the XIAO preprocesses and
the FPGA runs only the network).

## Build, load and test

With Quartus Prime Lite 17.1, from `fpga/recognizer/`:

```bash
python gen_vhdl.py                 # network ROM (model_pkg.vhd) and vectors.txt from model/model.npz
quartus_sh --flow compile digits_fpga
quartus_pgm -c "USB-Blaster [USB-0]" -m JTAG -o "p;output_files/digits_fpga.sof"
```

The board tests need `pyserial` and run from the repository root (COM8 is
the FPGA's port and COM9 the XIAO's; change them to yours):

```bash
python fpga/recognizer/test_uart.py COM8              # the network alone (A5 frames)
python fpga/recognizer/test_preprocess.py COM8        # stage 3 (B5 frames)
python fpga/recognizer/test_stage4.py COM8            # stages 3 and 4 with the network (B6 frames)
python fpga/recognizer/test_camera.py COM8 COM9 50    # stage 5: the camera against Python
python fpga/recognizer/test_camera.py --live COM8 10  # listen to the FPGA for 10 seconds
```

### Simulation

The ModelSim testbenches are `tb_net.vhd`, `tb_preprocess.vhd`,
`tb_normalize.vhd` and `tb_digits_fpga.vhd`. The last one has a `XIAO` mode
that simulates the camera port. Their vectors come from Python:

```bash
python fpga/recognizer/gen_vhdl.py          # vectors.txt          (tb_net)
python fpga/recognizer/ref_preprocess.py    # sim/image_pp.txt     (tb_preprocess)
python fpga/recognizer/ref_stage4.py        # sim/vectors_stage4.txt (tb_normalize)
python fpga/recognizer/test_stage4.py --vectors   # sim/vectors_top.txt (tb_digits_fpga)
```

Then, from `fpga/recognizer/`:

```bash
vlib sim/work && vmap work sim/work
vcom -2008 model_pkg.vhd net.vhd uart.vhd preprocess.vhd normalize.vhd digits_fpga.vhd tb_*.vhd
vsim -c work.tb_net -do "run -all; quit -f"        # all 12 000 inputs: about 30 minutes
vsim -c work.tb_digits_fpga -gXIAO=true -do "run -all; quit -f"
```

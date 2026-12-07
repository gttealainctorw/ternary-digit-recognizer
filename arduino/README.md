# Tests on the XIAO ESP32S3 Sense (Arduino IDE)

## IDE setup

* Board: **XIAO_ESP32S3** (Espressif `esp32` core, version 3.x).
* Tools → PSRAM: **OPI PSRAM** (the camera stores its frames there).
* Serial monitor: **115200 baud**.

If the board does not appear on any port, try another USB-C cable (some only
charge). If it still does not appear, hold the **B** (BOOT) button while
connecting the cable, then release it.

## Test 1: `verify_xiao`

Checks that the ESP32 computes **exactly** the same as Python on 160 images
stored in the program (100 from MNIST, 40 simulated 96 × 96 photos and 20 empty
sheets), and measures how long it takes. Expected result:

```
preprocessing different from Python: 0
prediction different from Python:    0
```

in all three sets, and `no digit: 20` in `empty`. Times measured at 240 MHz:
preprocessing 3.00 ms (28 × 28) and 16.2 ms (96 × 96); network 2.2 to 2.3 ms.

## Test 2: `digit_camera`

Recognizes the digit the camera sees and prints it on the serial monitor:

```
SEEN 7   (frame: 7, margin 2314, ink 61 px; preprocessing 23.1 ms, network 2.41 ms)
```

The sketch analyzes the central 116 × 116 square (without 2 pixels on each edge
of the sensor) and shows a digit only when it comes out the same in 3
consecutive frames with a margin of at least 600.

* Write the digit with a dark marker on white paper so that it fills the center
  of the image, at about 10–20 cm. There should be no other objects inside the
  central square.
* `SEEN -` means "not sure" or "no digit".
* Command **a**: prints the 14 × 14 network inputs. Useful to check whether the
  digit comes out upside down or mirrored; commands **h** and **v** fix that.
* Command **f**: sends the image in hexadecimal for analysis on the PC.
* Commands **s** and **p**: turn on and off the continuous streaming of the
  image and the reading (about 6 times per second). The PC viewer uses them:
  `python tools/camera_viewer.py --port COM9` (close the IDE's serial monitor
  first).

## With the FPGA (ALINX AX301)

The next two sketches work with the design in `fpga/recognizer/` loaded on the
AX301 (see [docs/FPGA.md](../docs/FPGA.md)). The wiring is the same for both;
both boards run at 3.3 V and no level shifter is needed:

```
XIAO D6 (GPIO43, TX)  ->  AX301 J1 pin 3 (FPGA T14)
XIAO GND              ->  AX301 J1 pin 1 (GND)
```

The XIAO only transmits, on `Serial1` at **2,000,000 baud** 8N1. The FPGA
answers on its own USB-UART (CP2102, 921,600 baud), not through the XIAO.

### Test 3: `fpga_camera` (stage 2)

Same as `digit_camera`, and it also sends every preprocessed frame to the FPGA
so the network runs there:

* `A5`, 74 bytes with the 196 inputs (input *i* in bits 3*i*..3*i*+2) and the
  sum of the 74 bytes;
* `A6` if there is no digit.

The FPGA shows the digit on its displays and the XIAO keeps printing its own on
the serial monitor, so they can be compared at a glance. The commands are those
of `digit_camera`. It uses the same library (`digits.c`, `digits.h`,
`digits_model.h`), copied by `python/prepare_arduino.py`.

### Test 4: `direct_camera` (stage 5)

The XIAO no longer preprocesses or classifies: it is only the camera. It
captures grayscale at 160 × 120, crops the central 116 × 116 square and sends it
**raw** to the FPGA as a `B6` frame (the header and the 13,456 pixels row by
row). The FPGA does all the preprocessing and the network, shows the digit and
the margin on its displays and answers with a `5D` frame on its PC port.

Between one image and the next the sketch waits 20 ms: the FPGA needs about
6.7 ms to finish after the last pixel and 2.7 ms for its answer, and it only
accepts a new image after 2 ms of silence on the line. That gives about
**11.5 images per second**; the serial monitor prints the count now and then.

Serial-monitor commands (USB, 115,200 baud):

* **f**: captures one image, sends it to the FPGA and also to the PC in
  hexadecimal (`IMG 116 116 sum number`, 116 rows, `END`). Used by
  `fpga/recognizer/test_camera.py` to compare the FPGA's answer with Python.
* **d** / **c**: stop and resume the continuous sending to the FPGA.
* **s** / **p**: turn on and off the continuous image streaming to the PC (for
  `tools/camera_viewer.py`).
* **h** / **v**: horizontal mirror and vertical flip.

To test it against Python, with the IDE's serial monitor closed:

```
python fpga/recognizer/test_camera.py COM8 COM9 50     # COM8 = FPGA, COM9 = XIAO
python fpga/recognizer/test_camera.py --live COM8 10   # only listens to the FPGA
```

The XIAO's USB sometimes loses pieces or stalls for a few seconds under heavy
traffic. That is why every image carries a sum and a sequence number, and the
test skips the ones that arrive damaged. What the FPGA receives goes through
another pin and is not affected.

## Regenerating the files

`digits.c`, `digits.h`, `digits_model.h` and `test_vectors.h` are generated from
the `c/` folder. After retraining:

```
python python/train.py
python python/camera_sim.py
python python/prepare_arduino.py
```

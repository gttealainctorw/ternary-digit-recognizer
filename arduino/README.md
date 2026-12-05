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

## Regenerating the files

`digits.c`, `digits.h`, `digits_model.h` and `test_vectors.h` are generated from
the `c/` folder. After retraining:

```
python python/train.py
python python/camera_sim.py
python python/prepare_arduino.py
```

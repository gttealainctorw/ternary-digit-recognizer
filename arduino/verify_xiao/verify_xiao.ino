/*
 * Test 1 on the XIAO ESP32S3: does the microcontroller compute exactly the same
 * as Python, and how long does it take?
 *
 * It carries 160 test images (100 from MNIST, 40 simulated 96 x 96 photos and
 * 20 empty sheets) with the 196 inputs and the class Python computed. For each
 * one it repeats the preprocessing and the network and compares bit for bit.
 *
 * Board: XIAO_ESP32S3. Serial monitor at 115200 baud. The results repeat every
 * 15 s in case the monitor is opened late.
 *
 * digits.c, digits.h, digits_model.h and test_vectors.h are copied or generated
 * by python/prepare_arduino.py: do not edit them here.
 */
#include "digits.h"
#include "test_vectors.h"

static uint8_t input[DIG_INPUTS];

static void run_set(const TestSet &c)
{
  const int px = c.width * c.height;
  int diff_pre = 0, diff_pred = 0, correct = 0, empty = 0;
  uint32_t t_pre = 0, t_net = 0;

  for (int i = 0; i < c.n; i++) {
    int32_t margin;
    uint32_t t0 = micros();
    int ink = digits_preprocess(c.images + (size_t)px * i, c.width, c.height, c.light_ink, input);
    uint32_t t1 = micros();
    int pred = digits_classify(input, &margin);
    uint32_t t2 = micros();
    t_pre += t1 - t0;
    t_net += t2 - t1;

    if (memcmp(input, c.inputs + (size_t)DIG_INPUTS * i, DIG_INPUTS) != 0) diff_pre++;
    if (pred != c.predictions[i]) diff_pred++;
    if (pred == c.labels[i]) correct++;
    if (ink == 0) empty++;
  }

  Serial.printf("%-7s %3d images of %dx%d\n", c.name, c.n, c.width, c.height);
  Serial.printf("        preprocessing different from Python: %d\n", diff_pre);
  Serial.printf("        prediction different from Python:    %d\n", diff_pred);
  Serial.printf("        no digit: %d   correct: %d\n", empty, correct);
  Serial.printf("        mean time: preprocessing %.2f ms, network %.3f ms\n",
                t_pre / 1000.0 / c.n, t_net / 1000.0 / c.n);
}

static void run_tests()
{
  Serial.printf("\n=== digits verification on %s at %lu MHz ===\n", ESP.getChipModel(), (unsigned long)getCpuFrequencyMhz());
  for (const TestSet &c : TEST_SETS) run_set(c);
  Serial.println("(In 'empty' the label is 10: what matters is 'no digit'.)");
}

void setup()
{
  Serial.begin(115200);
  uint32_t start = millis();
  while (!Serial && millis() - start < 5000) delay(10);
  delay(500);
  run_tests();
}

void loop()
{
  delay(15000);
  run_tests();
}

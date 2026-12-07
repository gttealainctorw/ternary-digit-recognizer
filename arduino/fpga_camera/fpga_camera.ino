/*
 * Test 3: XIAO ESP32S3 Sense + FPGA (ALINX AX301).
 *
 * Same as digit_camera, and it also sends every preprocessed frame to the FPGA
 * over a UART (Serial1, 2,000,000 baud 8N1, TX only) so that the network runs there:
 *   A5, 74 bytes (input i in bits 3i..3i+2), sum of the 74 bytes
 *   A6 if there is no digit
 * The FPGA shows the digit on its displays; the XIAO still computes its own
 * and prints it on the serial monitor, for comparison.
 *
 * Wiring (both boards run at 3.3 V, no level shifter needed):
 *   XIAO D6 (GPIO43, TX)  ->  AX301 J1 pin 3 (FPGA T14)
 *   XIAO GND              ->  AX301 J1 pin 1 (GND)
 *
 * What follows is the original comment of digit_camera:
 *
 * Test 2 on the XIAO ESP32S3 Sense: recognizes the digit the camera sees.
 *
 * Captures grayscale at 160 x 120, analyzes the central 116 x 116 square
 * (without the sensor edges) and prints the digit, the margin and the timings
 * on the serial monitor. A digit counts as "seen" when it comes out the same in
 * STABLE_FRAMES consecutive frames with margin >= MIN_MARGIN. Until then '-' is shown.
 *
 * Serial-monitor commands (115200 baud):
 *   a  prints the 14 x 14 network inputs as text (what the network "sees")
 *   f  sends the 116 x 116 crop in hexadecimal (to analyze it on the PC)
 *   s  streaming mode: sends the image and the reading ~6 times per second
 *      (used by tools/camera_viewer.py)     p  stops streaming
 *   h  horizontal mirror on/off      v  vertical flip on/off
 *
 * For good results: a dark digit on light paper filling the center of the
 * image, at 10-20 cm, with no other objects inside the central square.
 *
 * Board: XIAO_ESP32S3 with "PSRAM: OPI PSRAM".
 * digits.c, digits.h and digits_model.h are copied by python/prepare_arduino.py.
 */
#include "esp_camera.h"
#include "digits.h"

// Camera pins of the XIAO ESP32S3 Sense.
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  10
#define SIOD_GPIO_NUM  40
#define SIOC_GPIO_NUM  39
#define Y9_GPIO_NUM    48
#define Y8_GPIO_NUM    11
#define Y7_GPIO_NUM    12
#define Y6_GPIO_NUM    14
#define Y5_GPIO_NUM    16
#define Y4_GPIO_NUM    18
#define Y3_GPIO_NUM    17
#define Y2_GPIO_NUM    15
#define VSYNC_GPIO_NUM 38
#define HREF_GPIO_NUM  47
#define PCLK_GPIO_NUM  13

static const int     CROP_SIDE     = 120;   // maximum side of the central square that is analyzed
static const int32_t MIN_MARGIN    = 600;   // calibrated on simulated photos: accepts ~91 %, ~99 % correct
static const int     STABLE_FRAMES = 3;
static const int     SENSOR_EDGE   = 2;     // sensor-edge pixels that are ignored

static uint8_t crop[CROP_SIDE * CROP_SIDE];
static uint8_t input[DIG_INPUTS];
static int side = CROP_SIDE;
static bool mirror = false, flip = false;
static bool streaming = false;                  // streaming mode: image + reading ~6 times per second
static const uint32_t STREAM_PERIOD_MS = 150;

static const int FPGA_TX_PIN = D6;              // GPIO43

// Packs the 196 inputs (0..4) into 74 bytes and sends them to the FPGA.
static void send_to_fpga(bool has_digit)
{
  if (!has_digit) { Serial1.write(0xA6); return; }
  uint8_t frame[1 + 74 + 1] = {0xA5};
  uint8_t *data = frame + 1;
  for (int i = 0; i < DIG_INPUTS; i++)
    for (int b = 0; b < 3; b++)
      if ((input[i] >> b) & 1) {
        int bit = 3 * i + b;
        data[bit >> 3] |= 1 << (bit & 7);
      }
  uint8_t sum = 0;
  for (int k = 0; k < 74; k++) sum += data[k];
  frame[75] = sum;
  Serial1.write(frame, sizeof frame);
}

static bool start_camera()
{
  camera_config_t c = {};
  c.pin_pwdn = PWDN_GPIO_NUM;   c.pin_reset = RESET_GPIO_NUM;  c.pin_xclk = XCLK_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_d7 = Y9_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d4 = Y6_GPIO_NUM;
  c.pin_d3 = Y5_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d0 = Y2_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.ledc_timer = LEDC_TIMER_0;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_GRAYSCALE;
  c.frame_size = FRAMESIZE_QQVGA;              // 160 x 120
  c.jpeg_quality = 12;
  if (psramFound()) {
    c.fb_count = 2; c.fb_location = CAMERA_FB_IN_PSRAM; c.grab_mode = CAMERA_GRAB_LATEST;
  } else {
    c.fb_count = 1; c.fb_location = CAMERA_FB_IN_DRAM;  c.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  }
  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("Camera init error: 0x%x\n", err);
    return false;
  }
  return true;
}

static void apply_orientation()
{
  sensor_t *s = esp_camera_sensor_get();
  s->set_hmirror(s, mirror);
  s->set_vflip(s, flip);
  Serial.printf("mirror=%d flip=%d\n", mirror, flip);
}

static void print_input()
{
  static const char shades[] = " .+#@";         // 0..4 ink pixels per cell
  Serial.println("+----------------------------+");
  for (int y = 0; y < 14; y++) {
    Serial.print('|');
    for (int x = 0; x < 14; x++) {
      char t = shades[input[y * 14 + x]];
      Serial.print(t); Serial.print(t);
    }
    Serial.println('|');
  }
  Serial.println("+----------------------------+");
}

static void send_crop()
{
  static const char hex[] = "0123456789abcdef";
  static char line[2 * CROP_SIDE + 1];
  Serial.printf("IMG %d %d\n", side, side);
  for (int y = 0; y < side; y++) {              // one write per row: fast over USB
    for (int x = 0; x < side; x++) {
      uint8_t v = crop[y * side + x];
      line[2 * x] = hex[v >> 4];
      line[2 * x + 1] = hex[v & 15];
    }
    line[2 * side] = '\n';
    Serial.write((const uint8_t *)line, 2 * side + 1);
  }
  Serial.println("END");
}

void setup()
{
  Serial.begin(115200);
  uint32_t start = millis();
  while (!Serial && millis() - start < 5000) delay(10);
  Serial1.begin(2000000, SERIAL_8N1, -1, FPGA_TX_PIN);  // TX only, to the FPGA
  Serial.println("\nDigit recognizer - XIAO ESP32S3 Sense + FPGA");
  if (!start_camera()) { while (true) delay(1000); }
  apply_orientation();
  Serial.println("Commands: a (show input), f (send image), s/p (streaming on/off), h (mirror), v (flip)");
}

void loop()
{
  static int candidate = -1, repeats = 0, shown = -2;
  static uint32_t last_report = 0, last_send = 0;

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { Serial.println("No frame from the camera"); delay(100); return; }

  // Central square, without SENSOR_EDGE pixels on each edge: the first sensor
  // row comes out ~40 levels darker and the algorithm would take it for ink.
  side = min(CROP_SIDE, (int)min(fb->width, fb->height) - 2 * SENSOR_EDGE);
  int x0 = (fb->width - side) / 2, y0 = (fb->height - side) / 2;
  for (int y = 0; y < side; y++)
    memcpy(crop + y * side, fb->buf + (size_t)(y0 + y) * fb->width + x0, side);
  esp_camera_fb_return(fb);

  int32_t margin = 0;
  uint32_t t0 = micros();
  int ink = digits_preprocess(crop, side, side, 0, input);
  uint32_t t1 = micros();
  int digit = ink > 0 ? digits_classify(input, &margin) : -1;
  uint32_t t2 = micros();
  send_to_fpga(ink > 0);

  // It only counts as seen if it repeats with enough margin.
  int current = (digit >= 0 && margin >= MIN_MARGIN) ? digit : -1;
  if (current == candidate) repeats++;
  else { candidate = current; repeats = 1; }
  int seen = repeats >= STABLE_FRAMES ? candidate : shown;

  bool send_image = streaming && millis() - last_send >= STREAM_PERIOD_MS;
  if (seen != shown || millis() - last_report > 1000 || send_image) {
    if (seen >= 0) Serial.printf("SEEN %d", seen); else Serial.print("SEEN -");
    Serial.printf("   (frame: %d, margin %ld, ink %d px; preprocessing %.1f ms, network %.2f ms)\n",
                  digit, (long)margin, ink, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0);
    shown = seen;
    last_report = millis();
  }
  if (send_image) { send_crop(); last_send = millis(); }

  while (Serial.available()) {
    switch (Serial.read()) {
      case 'a': print_input(); break;
      case 'f': send_crop(); break;
      case 's': streaming = true; break;
      case 'p': streaming = false; break;
      case 'h': mirror = !mirror; apply_orientation(); break;
      case 'v': flip = !flip; apply_orientation(); break;
    }
  }
}

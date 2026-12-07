/*
 * Stage 5: the camera of the XIAO ESP32S3 Sense feeds the FPGA (ALINX AX301) directly.
 *
 * The XIAO no longer preprocesses or classifies: it captures grayscale at
 * 160 x 120, crops the central 116 x 116 square (without 2 pixels of each
 * sensor edge; the first row comes out darker) and sends it raw to the FPGA:
 *   B6, 13,456 bytes (the image row by row)
 * over Serial1 at 2,000,000 baud, 8N1, TX only. The FPGA does all the
 * preprocessing and the network, shows the digit on its displays and answers
 * on its PC port with the 5D frame.
 *
 * Between one image and the next it waits PAUSE_US: after the last pixel the
 * FPGA finishes the blob cleanup and the network in about 6 ms and its 5D
 * answer takes another 2.7 ms. If an image arrived earlier, the FPGA would
 * drop it (harmless: only that frame is lost).
 *
 * Wiring (the same as fpga_camera; both boards run at 3.3 V):
 *   XIAO D6 (GPIO43, TX)  ->  AX301 J1 pin 3 (FPGA T14)
 *   XIAO GND              ->  AX301 J1 pin 1 (GND)
 *
 * Serial-monitor commands (USB, 115200 baud):
 *   f  captures one image, sends it to the FPGA and also to the PC in hexadecimal
 *      ('IMG 116 116 sum number', 116 rows, 'END')
 *      (used by fpga/recognizer/test_camera.py to compare with Python)
 *   d  stops the continuous sending to the FPGA    c  resumes it
 *   s  image streaming to the PC (for tools/camera_viewer.py)
 *   p  stops the image streaming
 *   h  horizontal mirror on/off                    v  vertical flip on/off
 *
 * Board: XIAO_ESP32S3 with "PSRAM: OPI PSRAM".
 */
#include "esp_camera.h"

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

static const int      SIDE        = 116;         // what the FPGA expects
static const int      PIXELS      = SIDE * SIDE;
static const uint32_t BAUD        = 2000000;     // CLKS_XIAO = 25 in the FPGA
static const uint32_t PAUSE_US    = 20000;
static const int      FPGA_TX_PIN = D6;          // GPIO43
static const uint32_t STREAM_PERIOD_MS = 150;

static uint8_t frame[1 + PIXELS] = {0xB6};
static uint8_t *crop = frame + 1;
static bool mirror = false, flip = false;
static bool continuous = true;                   // sends every image to the FPGA
static bool streaming = false;                   // image to the PC ~6 times per second
static bool image_requested = false;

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

// The crop in hexadecimal, one row per write (fast over USB). The header
// carries the pixel sum and the number of the image requested with 'f' (0 in
// streaming mode), so the PC notices if something was lost or delayed.
static void send_crop(uint32_t number)
{
  static const char hex[] = "0123456789abcdef";
  static char line[2 * SIDE + 1];
  uint32_t sum = 0;
  for (int i = 0; i < PIXELS; i++) sum += crop[i];
  Serial.printf("IMG %d %d %lu %lu\n", SIDE, SIDE, (unsigned long)sum, (unsigned long)number);
  for (int y = 0; y < SIDE; y++) {
    for (int x = 0; x < SIDE; x++) {
      uint8_t v = crop[y * SIDE + x];
      line[2 * x] = hex[v >> 4];
      line[2 * x + 1] = hex[v & 15];
    }
    line[2 * SIDE] = '\n';
    Serial.write((const uint8_t *)line, 2 * SIDE + 1);
  }
  Serial.println("END");
}

static void handle_commands()
{
  while (Serial.available()) {
    switch (Serial.read()) {
      case 'f': image_requested = true; break;
      case 'd': continuous = false; Serial.println("sending to the FPGA stopped"); break;
      case 'c': continuous = true;  Serial.println("sending to the FPGA continuous"); break;
      case 's': streaming = true; break;
      case 'p': streaming = false; break;
      case 'h': mirror = !mirror; apply_orientation(); break;
      case 'v': flip = !flip; apply_orientation(); break;
    }
  }
}

void setup()
{
  Serial.begin(115200);
  Serial.setTxTimeoutMs(1000);   // with 100 ms (the default) pieces of the image get lost
  uint32_t start = millis();
  while (!Serial && millis() - start < 5000) delay(10);
  Serial1.begin(BAUD, SERIAL_8N1, -1, FPGA_TX_PIN);    // TX only, to the FPGA
  Serial.println("\nCamera straight to the FPGA (stage 5) - XIAO ESP32S3 Sense");
  if (!start_camera()) { while (true) delay(1000); }
  apply_orientation();
  Serial.println("Commands: f (one image to the FPGA and the PC), d/c (stop/continue), "
                 "s/p (image streaming to the PC on/off), h (mirror), v (flip)");
}

void loop()
{
  static uint32_t send_end = 0, last_stream = 0, last_report = 0, count = 0, requested = 0;

  handle_commands();
  bool asked = image_requested;
  if (!continuous && !asked) { delay(2); return; }

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { Serial.println("No frame from the camera"); delay(100); return; }
  if (fb->width < SIDE || fb->height < SIDE) {
    Serial.printf("Frame of %d x %d, too small\n", fb->width, fb->height);
    esp_camera_fb_return(fb);
    delay(1000);
    return;
  }
  int x0 = (fb->width - SIDE) / 2, y0 = (fb->height - SIDE) / 2;
  for (int y = 0; y < SIDE; y++)
    memcpy(crop + y * SIDE, fb->buf + (size_t)(y0 + y) * fb->width + x0, SIDE);
  esp_camera_fb_return(fb);

  while (micros() - send_end < PAUSE_US) {}      // let the FPGA finish the previous one
  Serial1.write(frame, sizeof frame);
  Serial1.flush();                               // until the last bit is out
  send_end = micros();
  count++;

  if (asked) {
    image_requested = false;
    send_crop(++requested);
  } else if (streaming && millis() - last_stream >= STREAM_PERIOD_MS) {
    send_crop(0);
    last_stream = millis();
  }
  if (continuous && millis() - last_report >= 2000) {
    if (last_report)
      Serial.printf("%.1f images per second to the FPGA\n",
                    1000.0 * count / (millis() - last_report));
    count = 0;
    last_report = millis();
  }
}

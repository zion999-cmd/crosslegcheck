/*  Arduino Micro - 12 FSR software-enhanced reader
    Features:
    - Oversampling per channel (OVERSAMPLE_COUNT)
    - Discard-first-read on channel switch
    - Per-channel calibration table (shared example, replace with your real tables)
    - Linear interpolation lookup (calTable)
    - Exponential smoothing (alpha)
    - Serial output: "v1,v2,...,v12;"
    - OLED two-page display, button on D5 to flip pages
    - Output rate ~100 ms (configurable)
*/

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

const int sensorPins[12] = { A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11 };
const int buttonPin = 5;
int page = 0;
unsigned long lastBtn = 0;

// Oversampling parameters
const int OVERSAMPLE_COUNT = 4;  // 减少到8次以提高速度
const int DISCARD_FIRST = 1;     // 每通道切换后丢弃首读
const int READ_DELAY_US = 50;    // 减少到50微秒以提高速度

// Output timing
const unsigned long OUTPUT_INTERVAL_MS = 20;  // 每20ms输出一条（50Hz）

// Smoothing
float smoothVals[12];
const float SMOOTH_ALPHA = 1;  // 0.05~0.2 常用，越小越平滑越慢响应

// Example shared calibration table (replace with your actual per-channel tables)
// Here we use a shared table of N points (ascending adc)
struct CalPoint {
  int adc;
  float gram;
};
const int CAL_N = 86;
CalPoint calTable[CAL_N] = {
  { 25, 50 }, { 86, 100 }, { 122, 200 }, { 238, 300 }, { 304, 400 }, { 351, 500 }, { 411, 600 }, { 452, 700 }, { 497, 800 }, { 521, 900 }, { 547, 1000 }, { 558, 1100 }, { 568, 1200 }, { 573, 1300 }, { 576, 1400 }, { 582, 1500 }, { 587, 1600 }, { 600, 1700 }, { 619, 1800 }, { 625, 1900 }, { 629, 2000 }, { 631, 2100 }, { 633, 2200 }, { 634, 2300 }, { 636, 2400 }, { 637, 2500 }, { 639, 2600 }, { 641, 2700 }, { 645, 2800 }, { 647, 2900 }, { 648, 3000 }, { 650, 3100 }, { 652, 3200 }, { 654, 3300 }, { 659, 3400 }, { 663, 3500 }, { 667, 3600 }, { 671, 3700 }, { 676, 3800 }, { 678, 3900 }, { 684, 4000 }, { 686, 4100 }, { 688, 4200 }, { 690, 4300 }, { 692, 4400 }, { 695, 4500 }, { 697, 4600 }, { 699, 4700 }, { 700, 4800 }, { 701, 4900 }, { 702, 5000 }, { 703, 5100 }, { 704, 5200 }, { 705, 5300 }, { 706, 5400 }, { 707, 5500 }, { 708, 5600 }, { 709, 5700 }, { 710, 5800 }, { 711, 5900 }, { 712, 6000 }, { 713, 6100 }, { 714, 6200 }, { 715, 6300 }, { 716, 6400 }, { 717, 6500 }, { 718, 6600 }, { 719, 6700 }, { 720, 6800 }, { 721, 6900 }, { 722, 7000 }, { 723, 7100 }, { 724, 7200 }, { 725, 7300 }, { 726, 7400 }, { 727, 7500 }, { 728, 7600 }, { 729, 7700 }, { 730, 7800 }, { 731, 7900 }, { 732, 8000 }, { 733, 8100 }, { 734, 8200 }, { 735, 8300 }, { 736, 8400 }, { 737, 8500 }
};

// Per-channel: if you have per-channel tables, use array of tables instead.
// For simplicity we use the same calTable here. Replace as needed.

unsigned long lastOutput = 0;

// --- utility: oversample ADC (returns float average) ---
float readSensor(int pin, int samples, bool discardFirst = true) {
  if (discardFirst) {
    analogRead(pin);  // discard
    delayMicroseconds(READ_DELAY_US);
  }
  long sum = 0;
  for (int i = 0; i < samples; i++) {
    sum += analogRead(pin);
    delayMicroseconds(READ_DELAY_US);
  }
  return (float)sum / (float)samples;  // average as float (has fractional)
}

// --- interpolation on calTable (linear) ---
// Accepts float rawADC (may be fractional from oversampling avg)
float mapADCtoGram(float rawADC) {
  // clamp edges
  if (rawADC <= calTable[0].adc) return calTable[0].gram * (rawADC / (float)calTable[0].adc);  // linear near zero
  if (rawADC >= calTable[CAL_N - 1].adc) return calTable[CAL_N - 1].gram;

  // find bucket
  for (int i = 0; i < CAL_N - 1; i++) {
    float r1 = calTable[i].adc;
    float r2 = calTable[i + 1].adc;
    if (rawADC >= r1 && rawADC <= r2) {
      float g1 = calTable[i].gram;
      float g2 = calTable[i + 1].gram;
      float t = (rawADC - r1) / (r2 - r1);
      return g1 + t * (g2 - g1);
    }
  }
  return 0.0;
}

void showPage(float grams[12]) {
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);
  display.print("FSR Readings - Page ");
  display.println(page + 1);
  int start = page * 6;
  for (int i = 0; i < 6; i++) {
    int idx = start + i;
    if (idx >= 12) break;
    display.setCursor(0, 12 + i * 8);
    if (idx < 9)
      display.print("S0");  // align single digit
    else
      display.print("S");
    display.print(idx + 1);
    display.print(": ");
    int display_val = (int)grams[idx];
    if (display_val < 20) {
      display_val = 0;  // 20g以下显示0
    }
    display.print(display_val);
    display.print(" g");
  }
  display.display();
}

void setup() {
  Serial.begin(115200);
  pinMode(buttonPin, INPUT_PULLUP);

  // OLED
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    // fail silently - but block
    // while (1);
  }
  display.clearDisplay();
  display.setTextSize(2);
  display.setCursor(0, 20);
  display.println("FSR OK");
  display.display();
  delay(600);

  // init smoothing baseline (read once)
  for (int i = 0; i < 12; i++) {
    float v = readSensor(sensorPins[i], OVERSAMPLE_COUNT, true);
    smoothVals[i] = v;
    // 确保初始值不为负
    if (smoothVals[i] < 0) smoothVals[i] = 0;
  }
  lastOutput = millis();
}

void loop() {
  float grams[12];
  // Read all channels with oversample and smoothing
  for (int i = 0; i < 12; i++) {
    float raw = readSensor(sensorPins[i], OVERSAMPLE_COUNT, true);
    smoothVals[i] = SMOOTH_ALPHA * raw + (1 - SMOOTH_ALPHA) * smoothVals[i];
    grams[i] = mapADCtoGram(smoothVals[i]);
  }

  // Output at desired interval (100ms)
  unsigned long now = millis();
  if (now - lastOutput >= OUTPUT_INTERVAL_MS) {
    // Serial CSV: v1,v2,...,v12; - 20g以下输出0
    for (int i = 0; i < 12; i++) {
      int output_val = (int)grams[i];
      if (output_val < 20) {
        output_val = 0;  // 20g以下输出0
      }
      Serial.print(output_val);
      if (i < 11) Serial.print(",");
    }
    Serial.println(";");
    lastOutput = now;

    // display
    showPage(grams);
  }

  // button debounce page flip
  if (digitalRead(buttonPin) == LOW) {
    if (millis() - lastBtn > 250) {
      page = (page + 1) % 2;
      lastBtn = millis();
    }
  }
}

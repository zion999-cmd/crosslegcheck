/*  Arduino Micro - 12 FSR reader (optimized, no smoothing, non-blocking OLED)
    - Oversampling per channel (OVERSAMPLE_COUNT)
    - ADC->gram mapping via calTable, values <20g -> 0
    - Serial output: single-line "v1,v2,...,v12;" (one printf, atomic per frame)
    - OLED: partial update only (only redraw changed lines), refresh every OLED_UPDATE_INTERVAL_MS
    - Button D5 to flip pages (debounced)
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
uint8_t page = 0;
unsigned long lastBtn = 0;

// ----采样参数----
const int OVERSAMPLE_COUNT = 4;     // 4 次采样
const bool DISCARD_FIRST = true;    // 丢弃第一读以切换通道稳定
const int READ_DELAY_US = 50;       // 每次采样间隔（微秒）

// ----输出频率控制----
const unsigned long SERIAL_SEND_INTERVAL_MS = 20;  // 50Hz (主采样不变)
unsigned long lastSerialMillis = 0;

const unsigned long OLED_UPDATE_INTERVAL_MS = 200; // OLED 刷新周期
unsigned long lastOLEDMillis = 0;

// ----校准表（保持你原来的点）----
struct CalPoint { int adc; float gram; };
const int CAL_N = 86;
CalPoint calTable[CAL_N] = {
  { 25, 50 }, { 86, 100 }, { 122, 200 }, { 238, 300 }, { 304, 400 }, { 351, 500 }, { 411, 600 },{ 452, 700 }, { 497, 800 }, { 521, 900 }, { 547, 1000 }, { 558, 1100 }, { 568, 1200 },{ 573, 1300 }, { 576, 1400 }, { 582, 1500 }, { 587, 1600 }, { 600, 1700 }, { 619, 1800 },{ 625, 1900 }, { 629, 2000 }, { 631, 2100 }, { 633, 2200 }, { 634, 2300 }, { 636, 2400 },{ 637, 2500 }, { 639, 2600 }, { 641, 2700 }, { 645, 2800 }, { 647, 2900 }, { 648, 3000 },{ 650, 3100 }, { 652, 3200 }, { 654, 3300 }, { 659, 3400 }, { 663, 3500 }, { 667, 3600 },{ 671, 3700 }, { 676, 3800 }, { 678, 3900 }, { 684, 4000 }, { 686, 4100 }, { 688, 4200 },{ 690, 4300 }, { 692, 4400 }, { 695, 4500 }, { 697, 4600 }, { 699, 4700 }, { 700, 4800 },{ 701, 4900 }, { 702, 5000 }, { 703, 5100 }, { 704, 5200 }, { 705, 5300 }, { 706, 5400 },{ 707, 5500 }, { 708, 5600 }, { 709, 5700 }, { 710, 5800 }, { 711, 5900 }, { 712, 6000 },{ 713, 6100 }, { 714, 6200 }, { 715, 6300 }, { 716, 6400 }, { 717, 6500 }, { 718, 6600 },{ 719, 6700 }, { 720, 6800 }, { 721, 6900 }, { 722, 7000 }, { 723, 7100 }, { 724, 7200 },{ 725, 7300 }, { 726, 7400 }, { 727, 7500 }, { 728, 7600 }, { 729, 7700 }, { 730, 7800 },{ 731, 7900 }, { 732, 8000 }, { 733, 8100 }, { 734, 8200 }, { 735, 8300 }, { 736, 8400 },{ 737, 8500 }
};

// ---- ADC 读取（oversample）----
float readSensor(int pin) {
  if (DISCARD_FIRST) {
    analogRead(pin); // 丢弃首读以稳定 MUX
    delayMicroseconds(READ_DELAY_US);
  }
  long sum = 0;
  for (int i = 0; i < OVERSAMPLE_COUNT; i++) {
    sum += analogRead(pin);
    delayMicroseconds(READ_DELAY_US);
  }
  return (float)sum / (float)OVERSAMPLE_COUNT;
}

// ---- ADC->克 映射，并在内部做 <20g 归零 ----
float mapADCtoGram(float rawADC) {
  // 小于第一个点，视为 0
  if (rawADC <= calTable[0].adc) return 0.0f;
  // 大于最大点，返回最大克数
  if (rawADC >= calTable[CAL_N - 1].adc) {
    return (calTable[CAL_N - 1].gram < 20.0f) ? 0.0f : calTable[CAL_N - 1].gram;
  }

  // 线性插值
  for (int i = 0; i < CAL_N - 1; i++) {
    float r1 = (float)calTable[i].adc;
    float r2 = (float)calTable[i + 1].adc;
    if (rawADC >= r1 && rawADC <= r2) {
      float g1 = calTable[i].gram;
      float g2 = calTable[i + 1].gram;
      float t = (rawADC - r1) / (r2 - r1);
      float gram = g1 + t * (g2 - g1);
      return (gram < 20.0f) ? 0.0f : gram;
    }
  }
  return 0.0f;
}

// ---- OLED 差分刷新：只刷新变化的行 ----
void showPartialUpdate(float grams[12]) {
  static int lastVals[12];
  static int lastPage = -1;
  static bool inited = false;

  if (!inited) {
    for (int i = 0; i < 12; ++i) lastVals[i] = -1;
    lastPage = -1;
    inited = true;
  }

  // 页面切换时强制整屏刷新
  if (page != lastPage) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);
    display.print("FSR Readings - Page ");
    display.println((int)page + 1);
    // 强制所有行重绘
    for (int i = 0; i < 12; ++i) lastVals[i] = -1;
    lastPage = page;
  }

  int start = page * 6;
  for (int i = 0; i < 6; ++i) {
    int idx = start + i;
    if (idx >= 12) break;
    int currentVal = (int)(grams[idx] + 0.5f); // 四舍五入为整数
    if (currentVal < 20) currentVal = 0;

    if (currentVal != lastVals[idx]) {
      // 清除该行（假设行高 10）
      display.fillRect(0, 12 + i * 8, SCREEN_WIDTH, 8, SSD1306_BLACK);
      display.setCursor(0, 12 + i * 8);
      if (idx < 9) display.print("S0"); else display.print("S");
      display.print(idx + 1);
      display.print(": ");
      display.print(currentVal);
      display.print(" g");
      lastVals[idx] = currentVal;
    }
  }

  // 发一次显示刷新（I2C 上会花点时间，但只在间隔触发）
  display.display();
}

// ---- 串口一次性打包并输出 12 个值 ----
void outputToSTM(float grams[12]) {
  // 预估每个数最多 5 字符，加逗号，总长度 < 100 字节（安全）
  static char uartBuf[128];
  int idx = 0;

  for (int i = 0; i < 12; ++i) {
    int v = (int)(grams[i] + 0.5f);
    if (v < 20) v = 0; // <20g 输出 0
    // 使用 snprintf 的返回值会比较慢，直接 sprintf 足够
    idx += sprintf(&uartBuf[idx], "%d,", v);
    // 保护：如果超出缓冲区，停止追加
    if (idx > (int)sizeof(uartBuf) - 16) break;
  }
  // 把最后一个逗号替换为分号（如果存在）
  if (idx > 0 && uartBuf[idx - 1] == ',') uartBuf[idx - 1] = ';';
  uartBuf[idx] = '\0';
  Serial.println(uartBuf);
}

// ---- Setup & Loop ----
void setup() {
  Serial.begin(115200);
  pinMode(buttonPin, INPUT_PULLUP);

  // 给 I2C / OLED 电源一些启动时间
  delay(200);
  Wire.begin();

  // 尝试初始化 OLED（如果失败，仍继续，但不崩溃）
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    // OLED 初始化失败：保持串口正常输出，屏幕不显示
    // 但是不要阻塞，打印提示
    Serial.println("OLED init fail at 0x3C");
  } else {
    display.clearDisplay();
    display.setTextSize(2);
    display.setCursor(0, 20);
    display.print("FSR Ready");
    display.display();
    delay(200);
  }

  lastSerialMillis = millis();
  lastOLEDMillis = millis();
}

void loop() {
  float grams[12];

  // 读取 12 个传感器（无平滑）
  for (int i = 0; i < 12; ++i) {
    float adc = readSensor(sensorPins[i]);
    grams[i] = mapADCtoGram(adc); // 内部会把 <20g -> 0
  }

  unsigned long now = millis();

  // 串口输出（高优先级，严格按间隔输出）
  if (now - lastSerialMillis >= SERIAL_SEND_INTERVAL_MS) {
    outputToSTM(grams);
    lastSerialMillis = now;
  }

  // OLED 差分更新（低优先级，不阻塞串口）
  if (now - lastOLEDMillis >= OLED_UPDATE_INTERVAL_MS) {
    // 如果 OLED 无法初始化（display.begin 失败），display.display() 不会工作
    // showPartialUpdate 内部会调用 display.display()
    showPartialUpdate(grams);
    lastOLEDMillis = now;
  }

  // 按键翻页（简单去抖）
  if (digitalRead(buttonPin) == LOW) {
    if (millis() - lastBtn > 200) {
      page = (page + 1) % 2;
      lastBtn = millis();
      // 强制下一次 OLED 整页刷新：通过修改 lastVals（由 showPartialUpdate 管理）
      // 简单方式：直接调用一次显示更新（即时）
      showPartialUpdate(grams);
    }
  }

  // 不要在 loop 里添加阻塞 delay，保持高响应
}

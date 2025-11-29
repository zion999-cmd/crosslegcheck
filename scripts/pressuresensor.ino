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

// ----采样参数----
const int OVERSAMPLE_COUNT = 4;     
const bool DISCARD_FIRST = true; 
const int READ_DELAY_US = 50;       

// ----输出频率控制----
const unsigned long SERIAL_SEND_INTERVAL_MS = 20;  // 50Hz
unsigned long lastSerialMillis = 0;

const unsigned long OLED_UPDATE_INTERVAL_MS = 250; // 每250ms刷新OLED
unsigned long lastOLEDMillis = 0;

// ----校准表----
struct CalPoint { int adc; float gram; };
const int CAL_N = 86;
CalPoint calTable[CAL_N] = {
  { 25, 50 }, { 86, 100 }, { 122, 200 }, { 238, 300 }, { 304, 400 }, { 351, 500 }, { 411, 600 }, { 452, 700 }, { 497, 800 }, { 521, 900 }, { 547, 1000 }, { 558, 1100 }, { 568, 1200 }, { 573, 1300 }, { 576, 1400 }, { 582, 1500 }, { 587, 1600 }, { 600, 1700 }, { 619, 1800 }, { 625, 1900 }, { 629, 2000 }, { 631, 2100 }, { 633, 2200 }, { 634, 2300 }, { 636, 2400 }, { 637, 2500 }, { 639, 2600 }, { 641, 2700 }, { 645, 2800 }, { 647, 2900 }, { 648, 3000 }, { 650, 3100 }, { 652, 3200 }, { 654, 3300 }, { 659, 3400 }, { 663, 3500 }, { 667, 3600 }, { 671, 3700 }, { 676, 3800 }, { 678, 3900 }, { 684, 4000 }, { 686, 4100 }, { 688, 4200 }, { 690, 4300 }, { 692, 4400 }, { 695, 4500 }, { 697, 4600 }, { 699, 4700 }, { 700, 4800 }, { 701, 4900 }, { 702, 5000 }, { 703, 5100 }, { 704, 5200 }, { 705, 5300 }, { 706, 5400 }, { 707, 5500 }, { 708, 5600 }, { 709, 5700 }, { 710, 5800 }, { 711, 5900 }, { 712, 6000 }, { 713, 6100 }, { 714, 6200 }, { 715, 6300 }, { 716, 6400 }, { 717, 6500 }, { 718, 6600 }, { 719, 6700 }, { 720, 6800 }, { 721, 6900 }, { 722, 7000 }, { 723, 7100 }, { 724, 7200 }, { 725, 7300 }, { 726, 7400 }, { 727, 7500 }, { 728, 7600 }, { 729, 7700 }, { 730, 7800 }, { 731, 7900 }, { 732, 8000 }, { 733, 8100 }, { 734, 8200 }, { 735, 8300 }, { 736, 8400 }, { 737, 8500 }
};

// ----ADC读取----
float readSensor(int pin) {
  if (DISCARD_FIRST) {
    analogRead(pin);
    delayMicroseconds(READ_DELAY_US);
  }

  long sum = 0;
  for (int i = 0; i < OVERSAMPLE_COUNT; i++) {
    sum += analogRead(pin);
    delayMicroseconds(READ_DELAY_US);
  }
  return (float)sum / OVERSAMPLE_COUNT;
}

// ----ADC→克 重映射----
float mapADCtoGram(float raw) {
  if (raw <= calTable[0].adc) return 0;
  if (raw >= calTable[CAL_N - 1].adc) return calTable[CAL_N - 1].gram;

  for (int i = 0; i < CAL_N - 1; i++) {
    if (raw >= calTable[i].adc && raw <= calTable[i+1].adc) {
      float t = (raw - calTable[i].adc) / (calTable[i+1].adc - calTable[i].adc);
      float gram = calTable[i].gram + t * (calTable[i+1].gram - calTable[i].gram);
      return gram < 20 ? 0 : gram;
    }
  }
  return 0;
}

void setup() {
  Serial.begin(115200);
  pinMode(buttonPin, INPUT_PULLUP);

  display.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  display.clearDisplay();
  display.setTextSize(2);
  display.setCursor(0,20);
  display.print("FSR Ready");
  display.display();
  delay(400);
}

void outputToSTM(float grams[]) {
  static char uartBuf[96];
  int idx = 0;

  for (int i = 0; i < 12; i++)
    idx += sprintf(&uartBuf[idx], "%d,", (int)grams[i]);

  uartBuf[idx - 1] = ';';       // replace last comma with ;
  Serial.println(uartBuf);
}

void updateOLED(float grams[]) {
  display.clearDisplay();
  display.setTextSize(1);
  display.setCursor(0,0);
  display.print("Page ");
  display.print(page+1);

  int start = page * 6;
  for (int i = 0; i < 6; i++) {
    int id = start + i;
    if (id >= 12) break;
    display.setCursor(0, 12 + i * 9);
    display.print("S");
    display.print(id+1);
    display.print(": ");
    display.print((int)grams[id]);
    display.print(" g");
  }
  display.display();
}

void loop() {
  float grams[12];

  for (int i = 0; i < 12; i++)
    grams[i] = mapADCtoGram(readSensor(sensorPins[i]));

  unsigned long now = millis();

  if (now - lastSerialMillis >= SERIAL_SEND_INTERVAL_MS) {
    outputToSTM(grams);
    lastSerialMillis = now;
  }

  if (now - lastOLEDMillis >= OLED_UPDATE_INTERVAL_MS) {
    updateOLED(grams);
    lastOLEDMillis = now;
  }

  if (!digitalRead(buttonPin)) {
    delay(150);
    page = (page + 1) % 2;
  }
}

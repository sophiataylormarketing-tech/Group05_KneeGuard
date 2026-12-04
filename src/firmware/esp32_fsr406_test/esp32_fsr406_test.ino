/*
 * esp32_fsr406_test.ino — KneeGuard FSR 406 Square Force Sensor Test on D4 (GPIO 4)
 *
 * Pin Selection:
 * - D4 (GPIO 4) is used as the analog input (ADC2 Channel 0).
 * - Wi-Fi is turned off so ADC2 functions as a standard 12-bit ADC (0 - 4095).
 *
 * Voltage Divider Circuit:
 * - FSR 406 Lead 1  --------> ESP32 3.3V rail
 * - FSR 406 Lead 2  --------> Junction point:
 *                                |--> ESP32 D4 (GPIO 4)
 *                                |--> 10k Ohm resistor to ESP32 GND rail
 *
 * Behavior:
 * - Unpressed: R_fsr ~ infinity -> Voltage ~ 0V -> ADC ~ 0
 * - Light press: R_fsr drops -> Voltage rises -> ADC increases
 * - Full press: R_fsr < 1k -> Voltage near 3.3V -> ADC near 4095
 */

#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"
#include <WiFi.h> // To explicitly disable Wi-Fi so ADC2 works cleanly

#define FSR_PIN 4 // D4 on ESP32 DevKit V1 (ADC2_CH0)

int baselineADC = 0;

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0); // Disable brownout resets
  WiFi.mode(WIFI_OFF);                        // Ensure ADC2 on D4 is completely free

  Serial.begin(115200);
  while (!Serial) delay(10);

  Serial.println("\n==============================================");
  Serial.println("  KneeGuard: FSR 406 Test on D4 (GPIO 4)");
  Serial.println("==============================================");

  analogReadResolution(12);       // 12-bit resolution: 0 to 4095
  analogSetAttenuation(ADC_11db); // 11dB attenuation: 0 to ~3.3V

  Serial.println("Calibrating tare (zero load)... keep sensor unweighted.");
  delay(1000);

  // Take 50 samples to compute the resting zero offset
  long sum = 0;
  for (int i = 0; i < 50; i++) {
    sum += analogRead(FSR_PIN);
    delay(20);
  }
  baselineADC = sum / 50;

  Serial.print("[+] Baseline tare offset = ");
  Serial.println(baselineADC);
  Serial.println("Now press the FSR 406 square pad with your hand or foot!\n");
  delay(1000);
}

void loop() {
  // Average 8 consecutive samples for a smooth, noise-filtered reading
  long readingSum = 0;
  for (int i = 0; i < 8; i++) {
    readingSum += analogRead(FSR_PIN);
    delay(2);
  }
  int rawADC = readingSum / 8;

  // Subtract tare offset
  int netADC = rawADC - baselineADC;
  if (netADC < 0) netADC = 0;

  // Approximate voltage (0.00V to 3.30V)
  float voltage = (rawADC / 4095.0f) * 3.3f;

  // Percentage load (0% to 100%)
  float loadPercent = (netADC / 4000.0f) * 100.0f;
  if (loadPercent > 100.0f) loadPercent = 100.0f;

  // Text-based visual load bar
  int barLength = (int)(loadPercent / 5.0f); // 0 to 20 '#' marks
  char bar[25];
  for (int i = 0; i < 20; i++) {
    bar[i] = (i < barLength) ? '#' : '-';
  }
  bar[20] = '\0';

  Serial.print("D4 RawADC: ");
  Serial.print(rawADC);
  Serial.print(" | Volt: ");
  Serial.print(voltage, 2);
  Serial.print("V | Load: [");
  Serial.print(bar);
  Serial.print("] ");
  Serial.print(loadPercent, 1);
  Serial.println("%");

  delay(50); // 20 Hz update rate
}

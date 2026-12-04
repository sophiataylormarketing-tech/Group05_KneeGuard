/*
 * esp32_kneeguard_bridge.ino — KneeGuard Dual BNO055 + FSR Production Bridge
 * 
 * Hardware Wiring (Shared I2C Bus):
 * - Sensor 1 (Thigh BNO055): 
 *     VIN -> 3.3V | GND -> GND | SDA -> D21 | SCL -> D22 | ADD -> GND (0x28)
 * - Sensor 2 (Shank BNO055): 
 *     VIN -> 3.3V | GND -> GND | SDA -> D21 | SCL -> D22 | ADD -> 3.3V (0x29)
 * - Foot Force (FSR 406):
 *     Lead 1 -> 3.3V | Lead 2 -> ESP32 D4 + 10k pull-down to GND
 * 
 * All other pins (INT, RST, BOOT): Leave DISCONNECTED.
 */

#include <Wire.h>
#include <WiFi.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BNO055.h>
#include <utility/imumaths.h>

#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

#define I2C_SDA 21
#define I2C_SCL 22
#define FSR_PIN 4

#define STREAM_INTERVAL_MS 20 // 50 Hz
#define FSR_OVERSAMPLE_COUNT 16
#define FSR_TARE_THRESHOLD 35 // ADC count deadband above baseline to reject pin floating noise
#define I2C_MAX_CONSECUTIVE_ERRORS 25 // 500ms before bus recovery

Adafruit_BNO055 bno1 = Adafruit_BNO055(1, 0x28, &Wire);
Adafruit_BNO055 bno2 = Adafruit_BNO055(2, 0x29, &Wire);

bool bno1_ok = false;
bool bno2_ok = false;
uint8_t addr_thigh = 0x28;
uint8_t addr_shank = 0x29;

int bno1_err_count = 0;
int bno2_err_count = 0;

float q1[4] = {1.0f, 0.0f, 0.0f, 0.0f}; // Thigh
float q2[4] = {1.0f, 0.0f, 0.0f, 0.0f}; // Shank

int fsrBaseline = 0;
int fsrRollingBuffer[FSR_OVERSAMPLE_COUNT];
int fsrRollingIndex = 0;
long fsrRollingSum = 0;
bool fsrRollingFilled = false;

void i2cBusRecovery() {
  Wire.end();
  pinMode(I2C_SDA, INPUT_PULLUP);
  pinMode(I2C_SCL, OUTPUT);
  for (int i = 0; i < 9; i++) {
    digitalWrite(I2C_SCL, LOW);
    delayMicroseconds(10);
    digitalWrite(I2C_SCL, HIGH);
    delayMicroseconds(10);
  }
  pinMode(I2C_SDA, OUTPUT);
  digitalWrite(I2C_SDA, LOW);
  delayMicroseconds(10);
  digitalWrite(I2C_SCL, HIGH);
  delayMicroseconds(10);
  digitalWrite(I2C_SDA, HIGH);
  delayMicroseconds(10);

  pinMode(I2C_SDA, INPUT_PULLUP);
  pinMode(I2C_SCL, INPUT_PULLUP);
  Wire.setPins(I2C_SDA, I2C_SCL);
  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(100000);
  Wire.setTimeOut(100);
}

float computeRelativeAngleDeg(const float* qa, const float* qb) {
  float magA = sqrtf(qa[0]*qa[0] + qa[1]*qa[1] + qa[2]*qa[2] + qa[3]*qa[3]);
  float magB = sqrtf(qb[0]*qb[0] + qb[1]*qb[1] + qb[2]*qb[2] + qb[3]*qb[3]);
  if (magA < 1e-4f || magB < 1e-4f) return 0.0f;
  float dot = (qa[0]*qb[0] + qa[1]*qb[1] + qa[2]*qb[2] + qa[3]*qb[3]) / (magA * magB);
  dot = fabs(dot);
  if (dot > 1.0f) dot = 1.0f;
  return 2.0f * acosf(dot) * (180.0f / 3.14159265f);
}

bool isValidOrientation(const imu::Quaternion& q) {
  if (isnan(q.w()) || isnan(q.x()) || isnan(q.y()) || isnan(q.z())) return false;
  float normSq = q.w()*q.w() + q.x()*q.x() + q.y()*q.y() + q.z()*q.z();
  // Valid unit quaternion should have norm near 1.0
  if (normSq < 0.5f || normSq > 2.0f) return false;
  // Default unread/identity state [1, 0, 0, 0] represents driver reset / unread registers
  if (q.w() == 1.0f && q.x() == 0.0f && q.y() == 0.0f && q.z() == 0.0f) return false;
  return true;
}

int readFSROversampled() {
  long burstSum = 0;
  for (int i = 0; i < FSR_OVERSAMPLE_COUNT; i++) {
    burstSum += analogRead(FSR_PIN);
    delayMicroseconds(50);
  }
  int avgSample = burstSum / FSR_OVERSAMPLE_COUNT;

  if (!fsrRollingFilled) {
    fsrRollingBuffer[fsrRollingIndex] = avgSample;
    fsrRollingSum += avgSample;
    fsrRollingIndex++;
    if (fsrRollingIndex >= FSR_OVERSAMPLE_COUNT) {
      fsrRollingFilled = true;
      fsrRollingIndex = 0;
    }
    return avgSample;
  }

  fsrRollingSum -= fsrRollingBuffer[fsrRollingIndex];
  fsrRollingBuffer[fsrRollingIndex] = avgSample;
  fsrRollingSum += avgSample;
  fsrRollingIndex = (fsrRollingIndex + 1) % FSR_OVERSAMPLE_COUNT;

  return (int)(fsrRollingSum / FSR_OVERSAMPLE_COUNT);
}

void tareFSR() {
  long sum = 0;
  for (int i = 0; i < 64; i++) {
    sum += analogRead(FSR_PIN);
    delay(5);
  }
  fsrBaseline = sum / 64;
  for (int i = 0; i < FSR_OVERSAMPLE_COUNT; i++) {
    fsrRollingBuffer[i] = fsrBaseline;
  }
  fsrRollingSum = (long)fsrBaseline * FSR_OVERSAMPLE_COUNT;
  fsrRollingFilled = true;
  fsrRollingIndex = 0;
}

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
  WiFi.mode(WIFI_OFF);

  Serial.begin(115200);
  delay(1000);

  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);
  tareFSR();

  i2cBusRecovery();
  delay(200);

  // 1. Initialize Sensor at 0x28
  bno1 = Adafruit_BNO055(1, 0x28, &Wire);
  if (bno1.begin()) {
    bno1_ok = true;
    bno1.setExtCrystalUse(true);
  }

  delay(50);

  // 2. Initialize Sensor at 0x29
  bno2 = Adafruit_BNO055(2, 0x29, &Wire);
  if (bno2.begin()) {
    bno2_ok = true;
    bno2.setExtCrystalUse(true);
  }

  Serial.println("\n[+] KneeGuard ESP32 Dual BNO055 Bridge Online.");
  Serial.println("  Thigh [0x28]: " + String(bno1_ok ? "ONLINE" : "OFFLINE"));
  Serial.println("  Shank [0x29]: " + String(bno2_ok ? "ONLINE" : "OFFLINE"));
  Serial.println("  FSR [D4]:     ONLINE");
  Serial.println("$KG_READY,Thigh: " + String(bno1_ok ? "ONLINE [0x28]" : "OFFLINE") + 
                 ", Shank: " + String(bno2_ok ? "ONLINE [0x29]" : "OFFLINE") + "\n");
  delay(1000);
}

unsigned long lastStreamTime = 0;

void loop() {
  unsigned long now = millis();

  if (now - lastStreamTime >= STREAM_INTERVAL_MS) {
    lastStreamTime = now;

    if (bno1_ok) {
      imu::Quaternion quat1 = bno1.getQuat();
      if (isValidOrientation(quat1)) {
        q1[0] = quat1.w();
        q1[1] = quat1.x();
        q1[2] = quat1.y();
        q1[3] = quat1.z();
        bno1_err_count = 0;
      } else {
        bno1_err_count++;
      }
    }

    if (bno2_ok) {
      imu::Quaternion quat2 = bno2.getQuat();
      if (isValidOrientation(quat2)) {
        q2[0] = quat2.w();
        q2[1] = quat2.x();
        q2[2] = quat2.y();
        q2[3] = quat2.z();
        bno2_err_count = 0;
      } else {
        bno2_err_count++;
      }
    }

    // Bus recovery if consecutive bus read errors occur (e.g. 25 frames ~ 500ms)
    if (bno1_err_count > I2C_MAX_CONSECUTIVE_ERRORS || bno2_err_count > I2C_MAX_CONSECUTIVE_ERRORS) {
      i2cBusRecovery();
      if (bno1_ok) bno1.begin();
      if (bno2_ok) bno2.begin();
      bno1_err_count = 0;
      bno2_err_count = 0;
    }

    // Read and calibrate FSR with oversampling and baseline threshold
    int rawFSR = readFSROversampled();
    int calibratedFSR = rawFSR - fsrBaseline;
    if (calibratedFSR <= FSR_TARE_THRESHOLD) {
      calibratedFSR = 0;
    } else {
      calibratedFSR = calibratedFSR - FSR_TARE_THRESHOLD;
    }

    float relAngle = (bno1_ok && bno2_ok) ? computeRelativeAngleDeg(q1, q2) : 0.0f;

    // Stream Protocol V2: $KG,timestamp,rel_angle,w1,x1,y1,z1,w2,x2,y2,z2,fsr
    Serial.print("$KG,");
    Serial.print(now);
    Serial.print(",");
    Serial.print(relAngle, 2);
    Serial.print(",");
    Serial.print(q1[0], 4);
    Serial.print(",");
    Serial.print(q1[1], 4);
    Serial.print(",");
    Serial.print(q1[2], 4);
    Serial.print(",");
    Serial.print(q1[3], 4);
    Serial.print(",");
    Serial.print(q2[0], 4);
    Serial.print(",");
    Serial.print(q2[1], 4);
    Serial.print(",");
    Serial.print(q2[2], 4);
    Serial.print(",");
    Serial.print(q2[3], 4);
    Serial.print(",");
    Serial.println(calibratedFSR);
  }
}

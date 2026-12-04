/*
 * esp32_bno055_dual.ino — KneeGuard Dual BNO055 Bring-Up Test
 *
 * Hardware Wiring (Shared I2C Bus):
 * - Both Sensors VIN -> ESP32 3V3
 * - Both Sensors GND -> ESP32 GND
 * - Both Sensors SDA -> ESP32 GPIO 21 (D21)
 * - Both Sensors SCL -> ESP32 GPIO 22 (D22)
 *
 * Address Selection (The ONLY difference between boards):
 * - Sensor 1 (Thigh): ADD pin -> ESP32 GND (Address: 0x28 or 0x29)
 * - Sensor 2 (Shank): ADD pin -> ESP32 3V3 (Address: 0x29 or 0x28)
 *
 * All other pins (INT, RST, BOOT): Leave DISCONNECTED.
 */

#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BNO055.h>
#include <utility/imumaths.h>

#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

#define I2C_SDA 21
#define I2C_SCL 22

Adafruit_BNO055 bno1 = Adafruit_BNO055(1, 0x28, &Wire);
Adafruit_BNO055 bno2 = Adafruit_BNO055(2, 0x29, &Wire);

bool bno1_ok = false;
bool bno2_ok = false;

// Dynamic address tracking
uint8_t addr_thigh = 0x28;
uint8_t addr_shank = 0x29;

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

float computeRelativeAngleDeg(imu::Quaternion q1, imu::Quaternion q2) {
  // Relative quaternion: q_rel = q1* (conjugate) x q2
  float dot = q1.w()*q2.w() + q1.x()*q2.x() + q1.y()*q2.y() + q1.z()*q2.z();
  dot = fabs(dot);
  if (dot > 1.0f) dot = 1.0f;
  return 2.0f * acosf(dot) * (180.0f / 3.14159265f);
}

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  Serial.begin(115200);
  delay(1000);

  Serial.println("\n==============================================");
  Serial.println("  KneeGuard: Dual BNO055 Bring-Up Test");
  Serial.println("==============================================");

  i2cBusRecovery();
  delay(200);

  // 1. Initialize Sensor at 0x28
  Serial.print("[*] Probing BNO055 at 0x28... ");
  bno1 = Adafruit_BNO055(1, 0x28, &Wire);
  if (bno1.begin()) {
    bno1_ok = true;
    bno1.setExtCrystalUse(true);
    Serial.println("FOUND & INITIALIZED!");
  } else {
    Serial.println("Not responding at 0x28.");
  }

  delay(100);

  // 2. Initialize Sensor at 0x29
  Serial.print("[*] Probing BNO055 at 0x29... ");
  bno2 = Adafruit_BNO055(2, 0x29, &Wire);
  if (bno2.begin()) {
    bno2_ok = true;
    bno2.setExtCrystalUse(true);
    Serial.println("FOUND & INITIALIZED!");
  } else {
    Serial.println("Not responding at 0x29.");
  }

  Serial.println("\n--- BRING-UP SUMMARY ---");
  Serial.println("  BNO055 [0x28]: " + String(bno1_ok ? "ONLINE" : "OFFLINE"));
  Serial.println("  BNO055 [0x29]: " + String(bno2_ok ? "ONLINE" : "OFFLINE"));
  Serial.println("------------------------\n");

  if (!bno1_ok || !bno2_ok) {
    Serial.println("[!] NOTE: If one sensor is missing, check that one board has ADD -> GND");
    Serial.println("          and the other board has ADD -> 3.3V so they don't share the same address.\n");
  } else {
    Serial.println("[+] SUCCESS! Both BNO055 sensors active on shared I2C bus.\n");
  }

  delay(1000);
}

unsigned long lastPrint = 0;

void loop() {
  unsigned long now = millis();

  if (now - lastPrint >= 50) { // 20 Hz
    lastPrint = now;

    imu::Quaternion qThigh = bno1_ok ? bno1.getQuat() : imu::Quaternion(1, 0, 0, 0);
    imu::Quaternion qShank = bno2_ok ? bno2.getQuat() : imu::Quaternion(1, 0, 0, 0);

    float relAngle = (bno1_ok && bno2_ok) ? computeRelativeAngleDeg(qThigh, qShank) : 0.0f;

    uint8_t sys1 = 0, g1 = 0, a1 = 0, m1 = 0;
    uint8_t sys2 = 0, g2 = 0, a2 = 0, m2 = 0;
    if (bno1_ok) bno1.getCalibration(&sys1, &g1, &a1, &m1);
    if (bno2_ok) bno2.getCalibration(&sys2, &g2, &a2, &m2);

    Serial.print("T=");
    Serial.print(now);
    Serial.print("ms | RelAngle: ");
    Serial.print(relAngle, 1);
    Serial.print(" deg | BNO055(0x28):[w=");
    Serial.print(qThigh.w(), 2);
    Serial.print(",x=");
    Serial.print(qThigh.x(), 2);
    Serial.print(" Cal:S");
    Serial.print(sys1);
    Serial.print("G");
    Serial.print(g1);
    Serial.print("] | BNO055(0x29):[w=");
    Serial.print(qShank.w(), 2);
    Serial.print(",x=");
    Serial.print(qShank.x(), 2);
    Serial.print(" Cal:S");
    Serial.print(sys2);
    Serial.print("G");
    Serial.print(g2);
    Serial.println("]");
  }
}

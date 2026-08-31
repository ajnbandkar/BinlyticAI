// Binlytic ESP32 controller: routes items and reports sensor confirmations.
// Hardware-control documentation reviewed 2026-08-30.
#include <ESP32Servo.h>
#include <ctype.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>
#include <WiFi.h>
#include <WebServer.h>
#include <HTTPClient.h>
#include <ArduinoOTA.h>

Servo garbageServo;
Servo recyclingServo;
Servo compostServo;

// Servo pins.
const int GARBAGE_SERVO_PIN = 22;
const int RECYCLING_SERVO_PIN = 12;
const int COMPOST_SERVO_PIN = 14;

// Servo angles.
const int GARBAGE_CLOSED = 0;
const int GARBAGE_OPEN = 90;

const int RECYCLING_CLOSED = 0;
const int RECYCLING_OPEN = 90;

const int COMPOST_CLOSED = 60;   // reversed servo
const int COMPOST_OPEN = 170;

// Ultrasonic sensors.
const int GARBAGE_TRIG_PIN = 25;
const int GARBAGE_ECHO_PIN = 34;

const int RECYCLING_TRIG_PIN = 26;
const int RECYCLING_ECHO_PIN = 27;

const int COMPOST_TRIG_PIN = 5;
const int COMPOST_ECHO_PIN = 18;

// OLED display wiring.
const int OLED_SDA_PIN = 16;
const int OLED_SCL_PIN = 17;
const int OLED_ADDRESS = 0x3C;
const int OLED_WIDTH = 128;
const int OLED_HEIGHT = 64;

// Temp / humidity sensor.
const int DHT_PIN = 21;
const int DHT_TYPE = DHT11;   // DHT11 sensor
const char* WIFI_SSID = "OnePlus Nord CE3 5G e767";
const char* WIFI_PASSWORD = "Bhuvanesh@123";
// OTA.
const char* OTA_HOSTNAME = "binlytic-esp32";
const char* OTA_PASSWORD = "binlytic-ota";

// Dashboard server: dashboard_server.py running on the laptop. If the
// laptop's Wi-Fi IP changes (new router/DHCP lease), update this to match
// what `ipconfig` shows for the Wi-Fi adapter.
const char* DASHBOARD_HOST = "10.127.56.56";
const int DASHBOARD_PORT = 8000;
const char* BIN_ID = "WV-001";
unsigned long lastHeartbeatAt = 0;
const unsigned long HEARTBEAT_INTERVAL_MS = 8000UL;
unsigned long wifiMessageUntil = 0;
String wifiMessageLine1 = "";
String wifiMessageLine2 = "";

// Detection range.
const float MIN_DISTANCE_CM = 2.0;
const float MAX_DISTANCE_CM = 27.0;

// Timing.
const unsigned long SENSOR_DELAY_MS = 10UL;
const unsigned long US_TIMEOUT_MS = 12000UL;
const unsigned long SERVO_SETTLE_MS = 350UL;
const unsigned long SERVO_BOOT_SILENCE_MS = 3000UL;

const int REQUIRED_NEAR_READINGS = 2;
const bool DEBUG_DISTANCE = false;

Adafruit_SSD1306 display(OLED_WIDTH, OLED_HEIGHT, &Wire, -1);
WebServer server(80);
DHT dht(DHT_PIN, DHT_TYPE);

enum Route {
  ROUTE_NONE,
  ROUTE_GARBAGE,
  ROUTE_RECYCLING,
  ROUTE_COMPOST
};

Route activeRoute = ROUTE_NONE;
unsigned long routeStartedAt = 0;
unsigned long lastSensorReadingAt = 0;
int nearReadingCount = 0;
float lastDistanceCm = -1.0;
float lastHumidity = -1.0;
String displayStatus = "Ready";
String displayRoute = "Idle";
String displayDetail = "Place item";

void drawDisplay();

void setDisplayText(const String &route, const String &status, const String &detail) {
  displayRoute = route;
  displayStatus = status;
  displayDetail = detail;
  drawDisplay();
}

void drawDisplay() {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  if (millis() < wifiMessageUntil && wifiMessageLine1.length() > 0) {
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print(wifiMessageLine1);

    display.setTextSize(2);
    display.setCursor(0, 18);
    display.print(wifiMessageLine2);
    display.display();
    return;
  }

  display.setTextSize(2);
  display.setCursor(0, 0);
  display.print(displayRoute);

  display.setTextSize(1);
  display.setCursor(0, 24);
  display.print(displayStatus);

  display.setCursor(0, 40);
  display.print(displayDetail);

  display.setCursor(0, 54);
  display.print("Humidity: ");
  if (lastHumidity >= 0) {
    display.print(lastHumidity, 1);
    display.print("%");
  } else {
    display.print("Error");
  }

  display.display();
}

void initDisplay() {
  Wire.begin(OLED_SDA_PIN, OLED_SCL_PIN);
  if (!display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDRESS)) {
    Serial.println("OLED not detected");
    return;
  }
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.println("WasteVision ready");
  display.println("Loading sensors...");
  display.display();
}

void initDHT() {
  dht.begin();
}

void updateHumidity() {
  float humidity = dht.readHumidity();
  if (!isnan(humidity) && humidity >= 0.0 && humidity <= 100.0) {
    lastHumidity = humidity;
  }
}

void setupOTA() {
  ArduinoOTA.setHostname(OTA_HOSTNAME);
  ArduinoOTA.setPassword(OTA_PASSWORD);
  ArduinoOTA.onStart([]() {
    Serial.println("OTA start");
  });
  ArduinoOTA.onEnd([]() {
    Serial.println("OTA end");
  });
  ArduinoOTA.onProgress([](unsigned int progress, unsigned int total) {
    Serial.printf("OTA progress: %u%%\r", (progress * 100) / total);
  });
  ArduinoOTA.onError([](ota_error_t error) {
    Serial.printf("OTA error: %u\n", error);
  });
  ArduinoOTA.begin();
  Serial.println("OTA ready");
}

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.persistent(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  setDisplayText("WIFI", "Connecting", "Please wait");

  unsigned long startedAt = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startedAt < 15000UL) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("Wi-Fi connected. IP: ");
    Serial.println(WiFi.localIP());
    wifiMessageLine1 = "WIFI CONNECTED";
    wifiMessageLine2 = WiFi.localIP().toString();
    wifiMessageUntil = millis() + 10000UL;
    setDisplayText("WIFI", "Connected", WiFi.localIP().toString().c_str());
    setupOTA();
  } else {
    Serial.println("Wi-Fi connection failed");
    wifiMessageLine1 = "WIFI FAILED";
    wifiMessageLine2 = "Check credentials";
    wifiMessageUntil = millis() + 10000UL;
    setDisplayText("WIFI", "Offline", "Check creds");
  }
}
// The ESP32 talks to the dashboard directly over Wi-Fi so a confirmed drop
// is recorded even if the laptop's HTTP command call already returned.
// (Sending the "open" command and confirming the ultrasonic sensor happen
// at different times — the confirmation can't ride on the command's HTTP
// response.)
bool postJsonToDashboard(const char* path, const String& jsonBody) {
  if (WiFi.status() != WL_CONNECTED) {
    return false;
  }

  HTTPClient http;
  String url = String("http://") + DASHBOARD_HOST + ":" + DASHBOARD_PORT + path;
  http.begin(url);
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(2000);

  int statusCode = http.POST(jsonBody);
  http.end();

  if (statusCode <= 0) {
    Serial.print("Dashboard POST failed: ");
    Serial.println(path);
    return false;
  }
  return true;
}

void postDetectionToDashboard(const char* destination, float distanceCm) {
  String body = "{\"bin_id\":\"" + String(BIN_ID) + "\",";
  body += "\"destination\":\"" + String(destination) + "\",";
  body += "\"distance_cm\":" + String(distanceCm, 1) + "}";
  postJsonToDashboard("/api/detections", body);
}

void sendHeartbeatIfDue() {
  if (millis() - lastHeartbeatAt < HEARTBEAT_INTERVAL_MS) {
    return;
  }
  lastHeartbeatAt = millis();
  String body = "{\"bin_id\":\"" + String(BIN_ID) + "\"}";
  postJsonToDashboard("/api/heartbeat", body);
}

void attachGarbageServo() {
  if (!garbageServo.attached()) {
    garbageServo.attach(GARBAGE_SERVO_PIN, 500, 2400);
  }
}

void attachRecyclingServo() {
  if (!recyclingServo.attached()) {
    recyclingServo.attach(RECYCLING_SERVO_PIN, 500, 2400);
  }
}

void attachCompostServo() {
  if (!compostServo.attached()) {
    compostServo.attach(COMPOST_SERVO_PIN, 500, 2400);
  }
}

void detachAllServos() {
  garbageServo.detach();
  recyclingServo.detach();
  compostServo.detach();
}

void closeGarbage() {
  attachGarbageServo();
  garbageServo.write(GARBAGE_CLOSED);
  delay(SERVO_SETTLE_MS);
  garbageServo.detach();
  setDisplayText("GARBAGE", "Closed", "Thank You");
}

void openGarbage() {
  attachGarbageServo();
  garbageServo.write(GARBAGE_OPEN);
  delay(SERVO_SETTLE_MS);
  garbageServo.detach();
  setDisplayText("GARBAGE", "Open", "Place item");
}

void closeRecycling() {
  attachRecyclingServo();
  recyclingServo.write(RECYCLING_CLOSED);
  delay(SERVO_SETTLE_MS);
  recyclingServo.detach();
  setDisplayText("RECYCLING", "Closed", "Thank You");
}

void openRecycling() {
  attachRecyclingServo();
  recyclingServo.write(RECYCLING_OPEN);
  delay(SERVO_SETTLE_MS);
  recyclingServo.detach();
  setDisplayText("RECYCLING", "Open", "Place item");
}

void closeCompost() {
  attachCompostServo();
  compostServo.write(COMPOST_CLOSED);
  delay(SERVO_SETTLE_MS);
  compostServo.detach();
  setDisplayText("COMPOST", "Closed", "Thank You");
}

void openCompost() {
  attachCompostServo();
  compostServo.write(COMPOST_OPEN);
  delay(SERVO_SETTLE_MS);
  compostServo.detach();
  setDisplayText("COMPOST", "Open", "Place item");
}

void closeAll() {
  attachGarbageServo();
  attachRecyclingServo();
  attachCompostServo();

  garbageServo.write(GARBAGE_CLOSED);
  recyclingServo.write(RECYCLING_CLOSED);
  compostServo.write(COMPOST_CLOSED);

  delay(SERVO_SETTLE_MS);
  detachAllServos();

  activeRoute = ROUTE_NONE;
  nearReadingCount = 0;
  lastDistanceCm = -1.0;
  setDisplayText("READY", "All closed", "Thank You");
}

float readDistanceCM(int trigPin, int echoPin) {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);

  unsigned long duration = pulseIn(echoPin, HIGH, 30000);
  if (duration == 0) {
    return -1.0;
  }

  return duration * 0.0343 / 2.0;
}

bool objectDetected(float distanceCm) {
  return distanceCm >= MIN_DISTANCE_CM && distanceCm <= MAX_DISTANCE_CM;
}

void resetRouteState() {
  activeRoute = ROUTE_NONE;
  routeStartedAt = 0;
  lastSensorReadingAt = 0;
  nearReadingCount = 0;
}

void finishGarbageRoute(float distanceCm) {
  lastDistanceCm = distanceCm;
  closeGarbage();
  resetRouteState();
  Serial.print("OBJECT,GARBAGE,");
  Serial.println(distanceCm, 1);
  postDetectionToDashboard("GARBAGE", distanceCm);
}

void finishRecyclingRoute(float distanceCm) {
  lastDistanceCm = distanceCm;
  closeRecycling();
  resetRouteState();
  Serial.print("OBJECT,RECYCLING,");
  Serial.println(distanceCm, 1);
  postDetectionToDashboard("RECYCLING", distanceCm);
}

void finishCompostRoute(float distanceCm) {
  lastDistanceCm = distanceCm;
  closeCompost();
  resetRouteState();
  Serial.print("OBJECT,COMPOST,");
  Serial.println(distanceCm, 1);
  postDetectionToDashboard("COMPOST", distanceCm);
}

void startGarbageRoute() {
  if (activeRoute != ROUTE_NONE) {
    Serial.println("BUSY,ROUTE_ACTIVE");
    return;
  }

  openGarbage();
  activeRoute = ROUTE_GARBAGE;
  routeStartedAt = millis();
  lastSensorReadingAt = millis();
  nearReadingCount = 0;
  lastDistanceCm = -1.0;
  Serial.println("OPEN,GARBAGE");
}

void startRecyclingRoute() {
  if (activeRoute != ROUTE_NONE) {
    Serial.println("BUSY,ROUTE_ACTIVE");
    return;
  }

  openRecycling();
  activeRoute = ROUTE_RECYCLING;
  routeStartedAt = millis();
  lastSensorReadingAt = millis();
  nearReadingCount = 0;
  lastDistanceCm = -1.0;
  Serial.println("OPEN,RECYCLING");
}

void startCompostRoute() {
  if (activeRoute != ROUTE_NONE) {
    Serial.println("BUSY,ROUTE_ACTIVE");
    return;
  }

  openCompost();
  activeRoute = ROUTE_COMPOST;
  routeStartedAt = millis();
  lastSensorReadingAt = millis();
  nearReadingCount = 0;
  lastDistanceCm = -1.0;
  Serial.println("OPEN,COMPOST");
}

void updateSensorRoute(int trigPin, int echoPin, const char *destination, void (*finishRoute)(float)) {
  if (millis() - routeStartedAt >= US_TIMEOUT_MS) {
    if (destination[0] == 'G') closeGarbage();
    else if (destination[0] == 'R') closeRecycling();
    else closeCompost();

    resetRouteState();
    lastDistanceCm = -1.0;
    Serial.print("TIMEOUT,");
    Serial.println(destination);
    setDisplayText(destination, "Timeout", "Thank You");
    return;
  }

  if (millis() - lastSensorReadingAt < SENSOR_DELAY_MS) {
    return;
  }

  lastSensorReadingAt = millis();
  float distanceCm = readDistanceCM(trigPin, echoPin);
  if (distanceCm > 0) {
    lastDistanceCm = distanceCm;
  }

  if (DEBUG_DISTANCE && distanceCm > 0) {
    Serial.print("DISTANCE,");
    Serial.print(destination);
    Serial.print(",");
    Serial.println(distanceCm, 1);
  }

  if (objectDetected(distanceCm)) {
    nearReadingCount++;
    if (nearReadingCount >= REQUIRED_NEAR_READINGS) {
      finishRoute(distanceCm);
    }
    else {
      setDisplayText(destination, "Checking", "Please wait");
    }
  } else {
    nearReadingCount = 0;
    setDisplayText(destination, "Open", "Place item");
  }
}

void handleCommand(char command) {
  command = toupper(command);

  if (command == 'G' || command == '1') {
    startGarbageRoute();
    return;
  }

  if (command == 'R' || command == '2') {
    startRecyclingRoute();
    return;
  }

  if (command == 'C' || command == '3') {
    startCompostRoute();
    return;
  }

  if (command == 'O') {
    if (activeRoute != ROUTE_NONE) {
      Serial.println("BUSY,ROUTE_ACTIVE");
      return;
    }

    attachGarbageServo();
    attachRecyclingServo();
    attachCompostServo();

    garbageServo.write(GARBAGE_OPEN);
    recyclingServo.write(RECYCLING_OPEN);
    compostServo.write(COMPOST_OPEN);

    delay(SERVO_SETTLE_MS);

    setDisplayText("ALL BINS", "Open", "Place item");
    Serial.println("OPEN,ALL");
    return;
  }

  if (command == '0' || command == 'X') {
    closeAll();
    Serial.println("CLOSED,ALL");
    return;
  }

  if (command == 'E') {
    Serial.println("E-WASTE,NO-SERVO");
    return;
  }

  if (command == 'U') {
    Serial.println("UNKNOWN,NO-ACTION");
    return;
  }
}

void handleHttpCommand() {
  if (!server.hasArg("command")) {
    server.send(400, "application/json", "{\"ok\":false,\"message\":\"missing command\"}");
    return;
  }

  String command = server.arg("command");
  command.trim();
  if (command.length() == 0) {
    server.send(400, "application/json", "{\"ok\":false,\"message\":\"empty command\"}");
    return;
  }

  handleCommand(command.charAt(0));
  server.send(200, "application/json", "{\"ok\":true,\"message\":\"command received\"}");
}

void handleStatus() {
  String payload = "{";
  payload += "\"ok\":true,";
  payload += "\"ip\":\"" + WiFi.localIP().toString() + "\",";
  payload += "\"route\":\"" + String(activeRoute == ROUTE_GARBAGE ? "GARBAGE" : activeRoute == ROUTE_RECYCLING ? "RECYCLING" : activeRoute == ROUTE_COMPOST ? "COMPOST" : "NONE") + "\",";
  payload += "\"status\":\"" + displayStatus + "\"";
  payload += "}";
  server.send(200, "application/json", payload);
}

void setup() {
  Serial.begin(9600);
  initDisplay();
  initDHT();

  pinMode(GARBAGE_TRIG_PIN, OUTPUT);
  pinMode(GARBAGE_ECHO_PIN, INPUT);
  pinMode(RECYCLING_TRIG_PIN, OUTPUT);
  pinMode(RECYCLING_ECHO_PIN, INPUT);
  pinMode(COMPOST_TRIG_PIN, OUTPUT);
  pinMode(COMPOST_ECHO_PIN, INPUT);

  digitalWrite(GARBAGE_TRIG_PIN, LOW);
  digitalWrite(RECYCLING_TRIG_PIN, LOW);
  digitalWrite(COMPOST_TRIG_PIN, LOW);

  detachAllServos();
  delay(SERVO_BOOT_SILENCE_MS);

  garbageServo.setPeriodHertz(50);
  recyclingServo.setPeriodHertz(50);
  compostServo.setPeriodHertz(50);

  connectWiFi();

  server.on("/command", HTTP_POST, handleHttpCommand);
  server.on("/status", HTTP_GET, handleStatus);
  server.begin();

  closeAll();

  Serial.println("READY");
  Serial.println("G=garbage R=recycling C=compost O=open all X=close all");
  setDisplayText("READY", "Idle", "Waiting");
}

void loop() {
  ArduinoOTA.handle();
  server.handleClient();
  sendHeartbeatIfDue();

  static unsigned long lastDhtReadAt = 0;
  if (millis() - lastDhtReadAt >= 2000UL) {
    lastDhtReadAt = millis();
    updateHumidity();
  }

  while (Serial.available() > 0) {
    char command = Serial.read();
    if (command != '\n' && command != '\r' && command != ' ') {
      handleCommand(command);
    }
  }

  if (activeRoute == ROUTE_GARBAGE) {
    updateSensorRoute(GARBAGE_TRIG_PIN, GARBAGE_ECHO_PIN, "GARBAGE", finishGarbageRoute);
    return;
  }

  if (activeRoute == ROUTE_RECYCLING) {
    updateSensorRoute(RECYCLING_TRIG_PIN, RECYCLING_ECHO_PIN, "RECYCLING", finishRecyclingRoute);
    return;
  }

  if (activeRoute == ROUTE_COMPOST) {
    updateSensorRoute(COMPOST_TRIG_PIN, COMPOST_ECHO_PIN, "COMPOST", finishCompostRoute);
    return;
  }

  drawDisplay();
}

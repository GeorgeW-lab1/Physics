// 3x3 optical grayscale crossbar
// George Wagenknecht
const int rows[3] = {A0, A1, A2};
const int cols[3] = {A3, A4, A5};
const char grayscale[] = " .:-=+*#%@";
const int SAMPLES = 16;
const int REFRESH = 100;
float rowValue[3], colValue[3];
float readSensor(int pin) {
  long total = 0;
  for (int i = 0; i < SAMPLES; i++) total += analogRead(pin);
  return total / float(SAMPLES);
}
void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 3; i++) {
    pinMode(rows[i], INPUT);
    pinMode(cols[i], INPUT);
  }
}
void loop() {
  for (int i = 0; i < 3; i++) {
    rowValue[i] = readSensor(rows[i]);
    colValue[i] = readSensor(cols[i]);
  }
  Serial.println();
  Serial.println("       A3   A4   A5");
  Serial.println("     +---------------+");
  for (int y = 0; y < 3; y++) {
    Serial.print(" A"); Serial.print(y); Serial.print("  |");
    for (int x = 0; x < 3; x++) {
      float intensity = sqrt(rowValue[y] * colValue[x]);
      int level = constrain(int(intensity * 9.0 / 1023.0), 0, 9);
      for (int p = 0; p < 5; p++) Serial.print(grayscale[level]);
    }
    Serial.println("|");
  }
  Serial.println("     +---------------+");
  delay(REFRESH);
}

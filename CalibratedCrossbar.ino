// Ultra-sensitive individual optical pixels
// Arduino UNO - George Wagenknecht

const byte ROWS = 3;
const byte COLS = 3;

const byte rowPins[ROWS] = {A2, A3, A4};
const byte colPins[COLS] = {A0, A1, A2};

const int SAMPLES = 128;
const int CAL_ROUNDS = 8;

const float GAIN = 32.0f;
const float DEAD_BAND = 0.15f;

const char shades[] = " .:-=+*#%@";

float baseline[ROWS][COLS];
float pixels[ROWS][COLS];
float raw[ROWS][COLS];

// Select one physical row
void selectRow(byte row) {
  for (byte r = 0; r < ROWS; r++) {
    pinMode(rowPins[r], INPUT);
    digitalWrite(rowPins[r], LOW);
  }

  digitalWrite(rowPins[row], HIGH);
  pinMode(rowPins[row], OUTPUT);

  delayMicroseconds(500);
}

// Read an individual sensor
float readChannel(byte pin) {
  analogRead(pin);

  unsigned long sum = 0;

  for (int k = 0; k < SAMPLES; k++) {
    sum += analogRead(pin);
  }

  return float(sum) / SAMPLES;
}

// Acquire all nine individual pixels
void scanPixels() {
  for (byte y = 0; y < ROWS; y++) {
    selectRow(y);

    for (byte x = 0; x < COLS; x++) {
      raw[y][x] = readChannel(colPins[x]);
    }
  }

  for (byte r = 0; r < ROWS; r++) {
    pinMode(rowPins[r], INPUT);
    digitalWrite(rowPins[r], LOW);
  }
}

// Calibrate each pixel independently
void calibrate() {
  Serial.println(F("Calibrating individual pixels"));

  for (byte y = 0; y < ROWS; y++) {
    for (byte x = 0; x < COLS; x++) {
      baseline[y][x] = 0;
    }
  }

  for (int k = 0; k < CAL_ROUNDS; k++) {
    scanPixels();

    for (byte y = 0; y < ROWS; y++) {
      for (byte x = 0; x < COLS; x++) {
        baseline[y][x] += raw[y][x];
      }
    }
  }

  for (byte y = 0; y < ROWS; y++) {
    for (byte x = 0; x < COLS; x++) {
      baseline[y][x] /= CAL_ROUNDS;
    }
  }

  Serial.println(F("Calibration complete"));
}

void setup() {
  Serial.begin(115200);
  analogReference(DEFAULT);

  for (byte x = 0; x < COLS; x++) {
    pinMode(colPins[x], INPUT);
  }

  for (byte y = 0; y < ROWS; y++) {
    pinMode(rowPins[y], INPUT);
    digitalWrite(rowPins[y], LOW);
  }

  calibrate();
}

void loop() {
  while (Serial.available()) {
    if (Serial.read() == 'c') {
      calibrate();
    }
  }

  scanPixels();

  // Independent pixel activation
  for (byte y = 0; y < ROWS; y++) {
    for (byte x = 0; x < COLS; x++) {

      float delta = fabs(
        raw[y][x] - baseline[y][x]
      );

      pixels[y][x] = constrain(
        (delta - DEAD_BAND) * GAIN,
        0.0f,
        1023.0f
      );
    }
  }

  // Display individual greyscale pixels
  Serial.println(F("     A0    A1    A2"));
  Serial.println(F("   +-----+-----+-----+"));

  for (byte y = 0; y < ROWS; y++) {
    Serial.print(F("D"));
    Serial.print(rowPins[y]);
    Serial.print(F(" |"));

    for (byte x = 0; x < COLS; x++) {

      int level = constrain(
        int(pixels[y][x] * 9.0f / 1023.0f + 0.5f),
        0,
        9
      );

      for (byte k = 0; k < 5; k++) {
        Serial.print(shades[level]);
      }

      Serial.print('|');
    }

    Serial.println();
    Serial.println(F("   +-----+-----+-----+"));
  }

  delay(20);
}

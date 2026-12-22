// Real-time Min/Max Optical Crossbar
// Arduino UNO - George Wagenknecht

const byte ROWS = 3;
const byte COLS = 3;

const byte rowPins[ROWS] = {A3, A4, A5};
const byte colPins[COLS] = {A0, A1, A2};

const int SAMPLES = 16;

const char shades[] = " .:-=+*#%@";

float raw[ROWS][COLS];
float pixels[ROWS][COLS];

float minimum[ROWS][COLS];
float maximum[ROWS][COLS];


// ==========================================
// ROW SELECTION
// ==========================================

void selectRow(byte row) {

  for (byte r = 0; r < ROWS; r++) {

    pinMode(rowPins[r], INPUT);
    digitalWrite(rowPins[r], LOW);
  }

  digitalWrite(rowPins[row], HIGH);
  pinMode(rowPins[row], OUTPUT);

  delayMicroseconds(500);
}


// ==========================================
// ADC SAMPLING
// ==========================================

float readChannel(byte pin) {

  analogRead(pin);

  unsigned long sum = 0;

  for (int k = 0; k < SAMPLES; k++) {

    sum += analogRead(pin);
  }

  return float(sum) / SAMPLES;
}


// ==========================================
// SCAN ALL PIXELS
// ==========================================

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


// ==========================================
// RESET CALIBRATION
// ==========================================

void calibrate() {

  scanPixels();

  for (byte y = 0; y < ROWS; y++) {

    for (byte x = 0; x < COLS; x++) {

      minimum[y][x] = raw[y][x];
      maximum[y][x] = raw[y][x];

      pixels[y][x] = 0.0f;
    }
  }

  Serial.println(F("Min/Max calibration reset"));
}


// ==========================================
// REAL-TIME MIN/MAX CALIBRATION
// ==========================================

void updatePixels() {

  for (byte y = 0; y < ROWS; y++) {

    for (byte x = 0; x < COLS; x++) {

      float value = raw[y][x];

      // Continuous minimum calibration
      if (value < minimum[y][x]) {

        minimum[y][x] = value;
      }

      // Continuous maximum calibration
      if (value > maximum[y][x]) {

        maximum[y][x] = value;
      }

      float range =
        maximum[y][x] - minimum[y][x];

      // Standard min/max normalisation
      if (range > 0.0f) {

        pixels[y][x] = constrain(

          1023.0f *
          (value - minimum[y][x]) / range,

          0.0f,
          1023.0f
        );

      } else {

        pixels[y][x] = 0.0f;
      }
    }
  }
}


// ==========================================
// GREYSCALE DISPLAY
// ==========================================

void displayPixels() {

  Serial.println(F("      A0    A1    A2"));
  Serial.println(F("   +-----+-----+-----+"));

  for (byte y = 0; y < ROWS; y++) {

    Serial.print(F("A"));
    Serial.print(y + 3);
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
}


// ==========================================
// NUMERICAL DIAGNOSTICS
// ==========================================

void displayDiagnostics() {

  Serial.println(F("Pixel  Raw     Min     Max     Value%"));

  for (byte y = 0; y < ROWS; y++) {

    for (byte x = 0; x < COLS; x++) {

      Serial.print(y * COLS + x + 1);
      Serial.print('\t');

      Serial.print(raw[y][x], 2);
      Serial.print('\t');

      Serial.print(minimum[y][x], 2);
      Serial.print('\t');

      Serial.print(maximum[y][x], 2);
      Serial.print('\t');

      Serial.print(
        pixels[y][x] * 100.0f / 1023.0f,
        2
      );

      Serial.println('%');
    }
  }

  Serial.println();
}


// ==========================================
// SETUP
// ==========================================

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


// ==========================================
// MAIN LOOP
// ==========================================

void loop() {

  while (Serial.available()) {

    if (Serial.read() == 'c') {

      calibrate();
    }
  }

  scanPixels();

  updatePixels();

  displayPixels();

  //displayDiagnostics();

  delay(20);
}

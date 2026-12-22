// =====================================================
// CONTINUOUS COPPER OXIDE GREYSCALE RECONSTRUCTION
// Author: George Wagenknecht
// Arduino UNO - A0, A1, A2, A3, A4, A5
// =====================================================
//
// Continuous copper oxide semiconductor film
// 30 directed electrical measurements
// 9 virtual observation regions
// 16x16 greyscale reconstruction
//
// Features:
// - No noise deadband
// - Automatic contrast
// - Adjustable sensitivity
// - Temporal filtering
// - Absolute and differential imaging
// - Optional common-mode rejection
// - Automatic calibration
// - Live greyscale console display
//
// Serial Monitor: 115200 baud
// =====================================================

#include <Arduino.h>
#include <math.h>

// =====================================================
// CONFIGURATION
// =====================================================

const byte N = 6;

const byte ROWS = 3;
const byte COLS = 3;

const byte WIDTH = 16;
const byte HEIGHT = 16;

const byte PINS[N] = {
  A0, A1, A2, A3, A4, A5
};

const byte SAMPLES = 8;

const unsigned int SETTLE_US = 1500;
const unsigned int RELEASE_US = 500;

const unsigned int CALIBRATION = 32;

const unsigned long REFRESH_MS = 200;

float FILTER_ALPHA = 0.75f;

float GAIN = 8.0f;

float MIN_CONTRAST = 2.0f;

bool REMOVE_COMMON_MODE = false;
bool AUTO_CONTRAST = true;
bool DIFFERENTIAL = false;
bool INVERT_IMAGE = false;
bool SHOW_RAW = true;

const char SHADES[] = " .:-=+*#%@";

// =====================================================
// STORAGE
// =====================================================

float response[N][N];

float raw[ROWS][COLS];

float baseline[ROWS][COLS];

float noise[ROWS][COLS];

float filtered[ROWS][COLS];

float pixels[ROWS][COLS];

float previous[ROWS][COLS];

byte image[HEIGHT][WIDTH];

float minimumValue = 0;
float maximumValue = 1023;

float commonMode = 0;
float motion = 0;
float spatialVariance = 0;

unsigned long frames = 0;
unsigned long lastDisplay = 0;

unsigned long scanDuration = 0;

// =====================================================
// RELEASE ALL ELECTRODES
// =====================================================

void releaseElectrodes() {

  for (byte i = 0; i < N; i++) {

    pinMode(PINS[i], INPUT);

    digitalWrite(PINS[i], LOW);
  }
}

// =====================================================
// ANALOGUE ACQUISITION
// =====================================================

float readSensor(byte pin) {

  // Discard first conversion after switching ADC.

  analogRead(pin);

  unsigned long sum = 0;

  for (byte i = 0; i < SAMPLES; i++) {

    sum += analogRead(pin);
  }

  return sum / float(SAMPLES);
}

// =====================================================
// ELECTRICAL EXCITATION
// =====================================================

void excite(byte source, byte level) {

  releaseElectrodes();

  digitalWrite(PINS[source], level);

  pinMode(PINS[source], OUTPUT);

  delayMicroseconds(SETTLE_US);
}

// =====================================================
// SCAN CONTINUOUS COPPER OXIDE FILM
// =====================================================

void scanFilm() {

  unsigned long start = micros();

  float low[N];

  for (byte source = 0; source < N; source++) {

    // LOW excitation

    excite(source, LOW);

    for (byte target = 0; target < N; target++) {

      if (source == target) {

        low[target] = 0;

      } else {

        low[target] = readSensor(PINS[target]);
      }
    }

    releaseElectrodes();

    delayMicroseconds(RELEASE_US);

    // HIGH excitation

    excite(source, HIGH);

    for (byte target = 0; target < N; target++) {

      if (source == target) {

        response[source][target] = 0;

      } else {

        float high = readSensor(PINS[target]);

        response[source][target] =
          high - low[target];
      }
    }

    releaseElectrodes();

    delayMicroseconds(RELEASE_US);
  }

  scanDuration = micros() - start;
}

// =====================================================
// RECONSTRUCT NINE VIRTUAL PIXELS
// =====================================================

void reconstructPixels() {

  for (byte y = 0; y < ROWS; y++) {

    for (byte x = 0; x < COLS; x++) {

      byte a = y;
      byte b = x + 3;

      float forward = response[a][b];

      float reverse = response[b][a];

      // Bidirectional electrical response.

      raw[y][x] = 0.5f * (
        forward + reverse
      );
    }
  }
}

// =====================================================
// CALIBRATION
// =====================================================

void calibrate() {

  Serial.println();

  Serial.println(F("CALIBRATING FILM"));

  float sum[ROWS][COLS] = {};

  float square[ROWS][COLS] = {};

  for (unsigned int t = 0;
       t < CALIBRATION; t++) {

    scanFilm();

    reconstructPixels();

    for (byte y = 0; y < ROWS; y++) {

      for (byte x = 0; x < COLS; x++) {

        float v = raw[y][x];

        sum[y][x] += v;

        square[y][x] += v * v;
      }
    }
  }

  for (byte y = 0; y < ROWS; y++) {

    for (byte x = 0; x < COLS; x++) {

      baseline[y][x] =
        sum[y][x] / CALIBRATION;

      float variance =
        square[y][x] / CALIBRATION
        - baseline[y][x] * baseline[y][x];

      noise[y][x] = sqrt(
        max(variance, 0.0f)
      );

      filtered[y][x] = baseline[y][x];

      previous[y][x] = baseline[y][x];

      pixels[y][x] = baseline[y][x];
    }
  }

  frames = 0;

  Serial.println(F("CALIBRATION COMPLETE"));

  Serial.println(F("READY"));
}

// =====================================================
// TEMPORAL FILTERING
// NO NOISE THRESHOLD
// =====================================================

void filterPixels() {

  commonMode = 0;

  motion = 0;

  float imageMean = 0;

  for (byte y = 0; y < ROWS; y++) {

    for (byte x = 0; x < COLS; x++) {

      filtered[y][x] += FILTER_ALPHA * (
        raw[y][x] - filtered[y][x]
      );

      motion += fabs(
        filtered[y][x] - previous[y][x]
      );

      previous[y][x] = filtered[y][x];

      // Always calculate actual baseline deviation.

      float delta =
        filtered[y][x] - baseline[y][x];

      commonMode += delta;

      if (DIFFERENTIAL) {

        pixels[y][x] = delta;

      } else {

        pixels[y][x] = filtered[y][x];
      }
    }
  }

  commonMode /= 9.0f;

  motion /= 9.0f;

  // Optional common-mode rejection.

  if (REMOVE_COMMON_MODE) {

    for (byte y = 0; y < ROWS; y++) {

      for (byte x = 0; x < COLS; x++) {

        pixels[y][x] -= commonMode;
      }
    }
  }

  // Calculate spatial variance.

  for (byte y = 0; y < ROWS; y++) {

    for (byte x = 0; x < COLS; x++) {

      imageMean += pixels[y][x];
    }
  }

  imageMean /= 9.0f;

  spatialVariance = 0;

  for (byte y = 0; y < ROWS; y++) {

    for (byte x = 0; x < COLS; x++) {

      float d = pixels[y][x] - imageMean;

      spatialVariance += d * d;
    }
  }

  spatialVariance /= 9.0f;
}

// =====================================================
// CALCULATE CONTRAST RANGE
// =====================================================

void calculateRange() {

  minimumValue = pixels[0][0];

  maximumValue = pixels[0][0];

  for (byte y = 0; y < ROWS; y++) {

    for (byte x = 0; x < COLS; x++) {

      minimumValue = min(
        minimumValue,
        pixels[y][x]
      );

      maximumValue = max(
        maximumValue,
        pixels[y][x]
      );
    }
  }
}

// =====================================================
// BILINEAR SPATIAL RECONSTRUCTION
// =====================================================

float interpolate(float x, float y) {

  x = constrain(x, 0.0f, 2.0f);

  y = constrain(y, 0.0f, 2.0f);

  byte x0 = min((int)x, 1);

  byte y0 = min((int)y, 1);

  byte x1 = x0 + 1;

  byte y1 = y0 + 1;

  float dx = x - x0;

  float dy = y - y0;

  float a = pixels[y0][x0];

  float b = pixels[y0][x1];

  float c = pixels[y1][x0];

  float d = pixels[y1][x1];

  float top =
    a + dx * (b - a);

  float bottom =
    c + dx * (d - c);

  return top + dy * (bottom - top);
}

// =====================================================
// GREYSCALE CONVERSION
// =====================================================

byte toGreyscale(float value) {

  float grey = 128.0f;

  if (AUTO_CONTRAST) {

    float range =
      maximumValue - minimumValue;

    float centre =
      0.5f * (maximumValue + minimumValue);

    // Minimum contrast prevents amplification
    // of extremely small electrical fluctuations.

    float effectiveRange =
      max(range, MIN_CONTRAST);

    grey = 127.5f
      + 255.0f * (value - centre)
      / effectiveRange;

    // Gain 8 is the default contrast level.

    grey = 127.5f
      + (grey - 127.5f) * (GAIN / 8.0f);

  } else if (DIFFERENTIAL) {

    grey = 128.0f + value * GAIN;

  } else {

    grey =
      value * 255.0f / 1023.0f;
  }

  grey = constrain(
    grey,
    0.0f,
    255.0f
  );

  if (INVERT_IMAGE) {

    grey = 255.0f - grey;
  }

  return byte(grey + 0.5f);
}

// =====================================================
// RECONSTRUCT 16x16 IMAGE
// =====================================================

void reconstructImage() {

  calculateRange();

  for (byte y = 0; y < HEIGHT; y++) {

    for (byte x = 0; x < WIDTH; x++) {

      float sx =
        2.0f * x / (WIDTH - 1);

      float sy =
        2.0f * y / (HEIGHT - 1);

      float value = interpolate(sx, sy);

      image[y][x] = toGreyscale(value);
    }
  }
}

// =====================================================
// DISPLAY RAW 3x3 MATRIX
// =====================================================

void displayMatrix(float matrix[ROWS][COLS]) {

  for (byte y = 0; y < ROWS; y++) {

    for (byte x = 0; x < COLS; x++) {

      Serial.print(matrix[y][x], 3);

      Serial.print('\t');
    }

    Serial.println();
  }
}

// =====================================================
// DISPLAY GREYSCALE IMAGE
// =====================================================

void displayImage() {

  Serial.println();

  Serial.println(F(
    "========================================"
  ));

  Serial.print(F("FRAME: "));
  Serial.println(frames);

  Serial.print(F("Mode: "));

  if (DIFFERENTIAL) {

    Serial.println(F("DIFFERENTIAL"));

  } else {

    Serial.println(F("ABSOLUTE"));
  }

  Serial.print(F("Auto contrast: "));
  Serial.println(AUTO_CONTRAST ? F("ON") : F("OFF"));

  Serial.print(F("Gain: "));
  Serial.println(GAIN, 3);

  Serial.print(F("Filter: "));
  Serial.println(FILTER_ALPHA, 3);

  Serial.print(F("Scan time ms: "));
  Serial.println(scanDuration / 1000.0f, 3);

  Serial.print(F("Common mode: "));
  Serial.println(commonMode, 4);

  Serial.print(F("Temporal change: "));
  Serial.println(motion, 4);

  Serial.print(F("Spatial variance: "));
  Serial.println(spatialVariance, 4);

  Serial.print(F("Minimum: "));
  Serial.println(minimumValue, 4);

  Serial.print(F("Maximum: "));
  Serial.println(maximumValue, 4);

  Serial.print(F("Response range: "));
  Serial.println(
    maximumValue - minimumValue,
    4
  );

  Serial.println();

  Serial.println(F(
    "+--------------------------------+"
  ));

  for (byte y = 0; y < HEIGHT; y++) {

    Serial.print('|');

    for (byte x = 0; x < WIDTH; x++) {

      byte value = image[y][x];

      byte shade =
        ((unsigned int)value * 9 + 127)
        / 255;

      Serial.print(SHADES[shade]);

      Serial.print(SHADES[shade]);
    }

    Serial.println('|');
  }

  Serial.println(F(
    "+--------------------------------+"
  ));

  if (SHOW_RAW) {

    Serial.println(F("RAW FILM RESPONSE"));

    displayMatrix(raw);

    Serial.println(F("FILTERED RESPONSE"));

    displayMatrix(filtered);

    Serial.println(F("IMAGE RESPONSE"));

    displayMatrix(pixels);

    Serial.println(F("BASELINE DEVIATION"));

    for (byte y = 0; y < ROWS; y++) {

      for (byte x = 0; x < COLS; x++) {

        Serial.print(
          filtered[y][x] - baseline[y][x],
          3
        );

        Serial.print('\t');
      }

      Serial.println();
    }
  }
}

// =====================================================
// DISPLAY NUMERICAL GREYSCALE ARRAY
// =====================================================

void displayNumericImage() {

  Serial.println(F("16x16 GREYSCALE VALUES"));

  for (byte y = 0; y < HEIGHT; y++) {

    for (byte x = 0; x < WIDTH; x++) {

      Serial.print(image[y][x]);

      Serial.print('\t');
    }

    Serial.println();
  }
}

// =====================================================
// DISPLAY ALL 30 DIRECTED RESPONSES
// =====================================================

void displayResponse() {

  Serial.println(F("6x6 ELECTRODE RESPONSE"));

  for (byte i = 0; i < N; i++) {

    for (byte j = 0; j < N; j++) {

      Serial.print(response[i][j], 3);

      Serial.print('\t');
    }

    Serial.println();
  }
}

// =====================================================
// SERIAL COMMANDS
// =====================================================

void commands() {

  while (Serial.available()) {

    char c = Serial.read();

    switch (c) {

      case 'c':

        calibrate();
        break;

      case '+':

        GAIN = min(
          GAIN * 2.0f,
          128.0f
        );

        break;

      case '-':

        GAIN = max(
          GAIN / 2.0f,
          0.125f
        );

        break;

      case 'a':

        AUTO_CONTRAST = !AUTO_CONTRAST;

        break;

      case 'm':

        REMOVE_COMMON_MODE =
          !REMOVE_COMMON_MODE;

        break;

      case 'i':

        INVERT_IMAGE = !INVERT_IMAGE;

        break;

      case 'd':

        DIFFERENTIAL = !DIFFERENTIAL;

        break;

      case 'n':

        Serial.println(F("CALIBRATED NOISE"));

        displayMatrix(noise);

        break;

      case 'b':

        Serial.println(F("CALIBRATION BASELINE"));

        displayMatrix(baseline);

        break;

      case 'p':

        displayNumericImage();

        break;

      case 'e':

        displayResponse();

        break;

      case 'r':

        SHOW_RAW = !SHOW_RAW;

        break;

      case 'f':

        FILTER_ALPHA = 1.0f;

        Serial.println(F("FILTER DISABLED"));

        break;

      case 's':

        FILTER_ALPHA = 0.15f;

        Serial.println(F("SMOOTH FILTER"));

        break;

      case 't':

        FILTER_ALPHA = 0.75f;

        Serial.println(F("FAST FILTER"));

        break;

      case 'z':

        GAIN = 8.0f;

        FILTER_ALPHA = 0.75f;

        AUTO_CONTRAST = true;

        DIFFERENTIAL = false;

        REMOVE_COMMON_MODE = false;

        INVERT_IMAGE = false;

        Serial.println(F("DEFAULTS RESTORED"));

        break;
    }
  }
}

// =====================================================
// SETUP
// =====================================================

void setup() {

  Serial.begin(115200);

  releaseElectrodes();

  Serial.println();

  Serial.println(F(
    "CONTINUOUS COPPER OXIDE IMAGER"
  ));

  Serial.println(F(
    "George Wagenknecht"
  ));

  Serial.println(F(
    "3x3 ELECTRICAL TO 16x16 GREYSCALE"
  ));

  Serial.println(F("c = recalibrate"));
  Serial.println(F("+ = increase gain"));
  Serial.println(F("- = decrease gain"));
  Serial.println(F("a = auto contrast"));
  Serial.println(F("m = common-mode rejection"));
  Serial.println(F("i = invert image"));
  Serial.println(F("d = differential mode"));
  Serial.println(F("n = noise matrix"));
  Serial.println(F("b = baseline matrix"));
  Serial.println(F("p = numerical image"));
  Serial.println(F("e = electrode response"));
  Serial.println(F("r = toggle raw display"));
  Serial.println(F("f = disable filter"));
  Serial.println(F("s = smooth filter"));
  Serial.println(F("t = fast filter"));
  Serial.println(F("z = restore defaults"));

  calibrate();
}

// =====================================================
// MAIN LOOP
// =====================================================

void loop() {

  commands();

  scanFilm();

  reconstructPixels();

  filterPixels();

  reconstructImage();

  frames++;

  if (millis() - lastDisplay >= REFRESH_MS) {

    displayImage();

    lastDisplay = millis();
  }
}

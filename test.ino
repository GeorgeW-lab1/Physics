/*
  COPPER OXIDE CHARGE ACCUMULATION
  George Wagenknecht

  Single continuous semiconductor island.
  No external resistors.
  No continuous excitation voltage.
*/

const byte PINS[6] = {
  A1, A2, A3,
  A4, A5, A6
};

const byte CHANNELS = 6;

const byte INTERVALS = 8;

const unsigned long WAIT_US[INTERVALS] = {
  100,
  250,
  500,
  1000,
  2500,
  5000,
  10000,
  20000
};

const unsigned long DISCHARGE_US = 2000;

const byte REPEATS = 4;

// Nominal internal ADC reference
const float VREF = 1.1;

unsigned long scanNumber = 0;


// ==========================================
// RELEASE ELECTRODES
// ==========================================

void releaseIsland() {

  for (byte i = 0; i < 5; i++) {

    pinMode(PINS[i], INPUT);
    digitalWrite(PINS[i], LOW);
  }

  // A6 is analog-input-only.
}


// ==========================================
// DISCHARGE ISLAND
// ==========================================

void dischargeIsland() {

  for (byte i = 0; i < 5; i++) {

    digitalWrite(PINS[i], LOW);
    pinMode(PINS[i], OUTPUT);
  }

  delayMicroseconds(DISCHARGE_US);
}


// ==========================================
// ACCURATE WAIT
// ==========================================

void waitInterval(unsigned long us) {

  unsigned long start = micros();

  while ((unsigned long)(micros() - start) < us) {
    // Wait without applying excitation.
  }
}


// ==========================================
// SINGLE ACCUMULATION MEASUREMENT
// ==========================================

float measureAccumulation(
  byte channel,
  unsigned long waitUs
) {

  unsigned long total = 0;

  for (byte repeat = 0; repeat < REPEATS; repeat++) {

    dischargeIsland();

    // Preselect ADC channel while discharged.
    analogRead(PINS[channel]);

    releaseIsland();

    waitInterval(waitUs);

    // First conversion after accumulation.
    int adc = analogRead(PINS[channel]);

    total += adc;
  }

  return float(total) / REPEATS;
}


// ==========================================
// INITIALIZATION
// ==========================================

void setup() {

  Serial.begin(115200);

  releaseIsland();

  analogReference(INTERNAL);

  delay(100);

  analogRead(A1);

  Serial.println("ACCUMULATION_READY");
}


// ==========================================
// MAIN SCAN
// ==========================================

void loop() {

  scanNumber++;

  for (byte interval = 0;
       interval < INTERVALS;
       interval++) {

    float adc[CHANNELS];

    for (byte channel = 0;
         channel < CHANNELS;
         channel++) {

      adc[channel] = measureAccumulation(
        channel,
        WAIT_US[interval]
      );
    }

    releaseIsland();

    Serial.print("ACC,");

    Serial.print(scanNumber);

    Serial.print(",");

    Serial.print(WAIT_US[interval]);

    for (byte channel = 0;
         channel < CHANNELS;
         channel++) {

      Serial.print(",");
      Serial.print(adc[channel], 4);
    }

    Serial.println();
  }
}

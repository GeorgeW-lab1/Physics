#include <Arduino.h>

const uint8_t PINS[6] = {
    A0, A1, A2, A3, A4, A5
};

const uint8_t LED_PIN = 9;
const uint8_t CHANNELS = 48;
const uint8_t SAMPLES = 2;

const uint32_t LIGHT_MS = 3000;
const uint32_t DARK_MS = 5000;

uint16_t pixels[CHANNELS];

uint32_t sequence = 0;
uint32_t phaseStart = 0;

bool illuminated = false;


void releaseIsland() {

    for (uint8_t i = 0; i < 6; i++) {

        pinMode(PINS[i], INPUT);
        digitalWrite(PINS[i], LOW);
    }
}


uint16_t measure(
    uint8_t source,
    uint8_t target,
    uint16_t settling
) {

    releaseIsland();

    pinMode(PINS[source], OUTPUT);
    digitalWrite(PINS[source], HIGH);

    delayMicroseconds(settling);

    analogRead(PINS[target]);

    uint32_t sum = 0;

    for (uint8_t i = 0; i < SAMPLES; i++) {

        sum += analogRead(PINS[target]);
    }

    releaseIsland();

    return sum / SAMPLES;
}


void scanArray() {

    uint8_t index = 0;

    // 30 directional responses.

    for (uint8_t a = 0; a < 6; a++) {

        for (uint8_t b = 0; b < 6; b++) {

            if (a == b) continue;

            pixels[index++] = measure(
                a, b, 100
            );
        }
    }

    // 18 additional temporal responses.

    for (uint8_t a = 0; a < 6; a++) {

        for (uint8_t offset = 1;
             offset <= 3;
             offset++) {

            uint8_t b = (a + offset) % 6;

            pixels[index++] = measure(
                a, b, 500
            );
        }
    }
}


void updateLight() {

    uint32_t now = millis();

    uint32_t duration = illuminated
        ? LIGHT_MS
        : DARK_MS;

    if (now - phaseStart >= duration) {

        illuminated = !illuminated;

        digitalWrite(
            LED_PIN,
            illuminated ? HIGH : LOW
        );

        phaseStart = now;
    }
}


void sendPacket(
    uint32_t timestamp,
    uint32_t phaseElapsed
) {

    uint8_t state = illuminated ? 1 : 0;

    Serial.write("PH48", 4);

    Serial.write(
        (uint8_t*)&sequence, 4
    );

    Serial.write(
        (uint8_t*)&timestamp, 4
    );

    Serial.write(
        (uint8_t*)&phaseElapsed, 4
    );

    Serial.write(state);

    Serial.write(
        (uint8_t*)pixels,
        sizeof(pixels)
    );

    sequence++;
}


void setup() {

    Serial.begin(115200);

    analogReference(DEFAULT);

    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);

    releaseIsland();

    phaseStart = millis();
}


void loop() {

    updateLight();

    uint32_t timestamp = millis();

    uint32_t phaseElapsed =
        timestamp - phaseStart;

    scanArray();

    sendPacket(
        timestamp,
        phaseElapsed
    );
}

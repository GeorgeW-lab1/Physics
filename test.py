import serial
import numpy as np

# ==========================================
# COPPER OXIDE VOLTAGE ACCUMULATION RATE
# George Wagenknecht
# ==========================================

PORT = "COM6"
BAUD = 115200

VREF = 1.1
ADC_LEVELS = 1024

INTERVALS = 8
CHANNELS = 6

ser = serial.Serial(
    PORT,
    BAUD,
    timeout=1
)

active_scan = None
measurements = {}

try:

    while True:

        line = ser.readline().decode(
            "ascii",
            errors="ignore"
        ).strip()

        parts = line.split(",")

        if len(parts) != 9:
            continue

        if parts[0] != "ACC":
            continue

        try:

            scan = int(parts[1])

            interval = int(parts[2])

            adc = np.array(
                parts[3:9],
                dtype=float
            )

        except ValueError:
            continue

        if not np.all(np.isfinite(adc)):
            continue

        if np.any(adc < 0) or np.any(adc > 1023):
            continue

        if scan != active_scan:

            measurements.clear()
            active_scan = scan

        voltage = adc * VREF / ADC_LEVELS

        measurements[interval] = voltage

        if len(measurements) != INTERVALS:
            continue

        intervals = sorted(measurements)

        times = np.array(
            intervals,
            dtype=float
        ) / 1e6

        voltages = np.array([
            measurements[t]
            for t in intervals
        ])

        # Mean voltage across all six electrodes
        signal = voltages.mean(axis=1)

        # Calculate voltage accumulation rate
        x = times - times.mean()
        y = signal - signal.mean()

        rate = np.dot(x, y) / np.dot(x, x)

        print(
            f"Rate={rate:+.6f} V/s",
            flush=True
        )

        measurements.clear()

except KeyboardInterrupt:
    pass

finally:
    ser.close()
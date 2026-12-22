import serial
import numpy as np

# ==========================================
# COPPER OXIDE 3x3 PIXEL ACCUMULATION RATES
# George Wagenknecht
# ==========================================

PORT = "COM6"
BAUD = 115200

VREF = 1.1
ADC_LEVELS = 1024

INTERVALS = {
    100, 250, 500, 1000,
    2500, 5000, 10000, 20000
}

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
                dtype=np.float64
            )

        except ValueError:
            continue

        if interval not in INTERVALS:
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

        if len(measurements) != len(INTERVALS):
            continue

        # ==================================
        # ACCUMULATION TIME
        # ==================================

        intervals = sorted(measurements)

        times = np.array(
            intervals,
            dtype=np.float64
        ) / 1e6

        voltages = np.array([
            measurements[t]
            for t in intervals
        ])

        # ==================================
        # SIX ELECTRODE RATES
        # ==================================

        x = times - times.mean()

        y = voltages - voltages.mean(
            axis=0
        )

        rates = (x @ y) / (x @ x)

        # ==================================
        # 3x3 DIFFERENTIAL PIXEL RATES
        # ==================================

        row_rates = rates[:3]
        col_rates = rates[3:]

        pixels = (
            row_rates[:, None]
            - col_rates[None, :]
        )

        # ==================================
        # DISPLAY ALL NINE PIXELS
        # ==================================

        print(
            f"\nScan={scan} | Rate (V/s)",
            flush=True
        )

        print(
            "             A4"
            "             A5"
            "             A6"
        )

        for row in range(3):

            print(
                f"A{row+1}   "
                + "   ".join(
                    f"{value:+12.6f}"
                    for value in pixels[row]
                ),
                flush=True
            )

        measurements.clear()

except KeyboardInterrupt:

    pass

finally:

    ser.close()

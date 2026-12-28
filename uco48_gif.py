import argparse
import csv
import struct
import time

from collections import deque

import cv2
import numpy as np
import serial

from PIL import Image
from scipy.optimize import curve_fit


# ============================================================
# CONFIGURATION
# ============================================================

CHANNELS = 48

ROWS = 8
COLS = 6

HEADER = b"PH48"

PACKET_SIZE = 113

WINDOW = "UCO48 Photocarrier GIF Recorder"


# ============================================================
# ARDUINO RECEIVER
# ============================================================

class ArduinoUCO:

    def __init__(self, port, baud):

        self.ser = serial.Serial(
            port,
            baud,
            timeout=0.1
        )

        self.buffer = bytearray()

        time.sleep(2)

        self.ser.reset_input_buffer()

    def read(self):

        while True:

            index = self.buffer.find(HEADER)

            if index >= 0:

                if index > 0:
                    del self.buffer[:index]

                if len(self.buffer) >= PACKET_SIZE:

                    packet = bytes(
                        self.buffer[:PACKET_SIZE]
                    )

                    seq, stamp, phase, light = (
                        struct.unpack_from(
                            "<IIIB",
                            packet,
                            4
                        )
                    )

                    raw = np.frombuffer(
                        packet,
                        dtype="<u2",
                        count=48,
                        offset=17
                    ).astype(np.float64)

                    if (
                        light not in (0, 1)
                        or np.any(raw > 1023)
                    ):

                        del self.buffer[0]
                        continue

                    del self.buffer[:PACKET_SIZE]

                    return (
                        seq,
                        stamp / 1000.0,
                        phase / 1000.0,
                        bool(light),
                        raw
                    )

            elif len(self.buffer) > 3:

                del self.buffer[:-3]

            data = self.ser.read(
                max(1, self.ser.in_waiting)
            )

            self.buffer.extend(data)

            if not data:
                return None

    def close(self):

        self.ser.close()


# ============================================================
# EXPONENTIAL DECAY MODEL
# ============================================================

def decay_model(t, amplitude, tau, offset):

    return (
        amplitude * np.exp(-t / tau)
        + offset
    )


def fit_decay(t, y, noise):

    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if len(t) < 10:

        return np.nan, np.nan

    if np.ptp(t) < 0.2:

        return np.nan, np.nan

    if np.ptp(y) < max(1.0, 3.0 * noise):

        return np.nan, np.nan

    amplitude = y[0] - y[-1]

    offset = y[-1]

    try:

        params, _ = curve_fit(
            decay_model,
            t,
            y,
            p0=[
                amplitude,
                0.5,
                offset
            ],
            bounds=(
                [-2048, 0.02, -2048],
                [2048, 20.0, 2048]
            ),
            maxfev=1000
        )

        predicted = decay_model(
            t,
            *params
        )

        residual = np.sum(
            (y - predicted) ** 2
        )

        total = np.sum(
            (y - y.mean()) ** 2
        )

        if total < 1e-12:

            return np.nan, np.nan

        r2 = 1.0 - residual / total

        if r2 < 0.7:

            return np.nan, r2

        return params[1], r2

    except (RuntimeError, ValueError):

        return np.nan, np.nan


# ============================================================
# UCO48 PHOTOCARRIER PROCESSOR
# ============================================================

class PhotocarrierProcessor:

    def __init__(self):

        self.raw = np.zeros(48)

        self.dark = np.zeros(48)

        self.noise = np.ones(48)

        self.response = np.zeros(48)

        self.delta = np.zeros(48)

        self.peak = np.zeros(48)

        self.tau = np.full(48, np.nan)

        self.r2 = np.full(48, np.nan)

        self.correlation = np.zeros(
            (48, 48)
        )

        self.previous = None

        self.last_light = None

        self.dark_ready = False

        self.cycles = 0

        self.dark_samples = deque(
            maxlen=120
        )

        self.decay_times = []

        self.decay_values = []

    def finish_decay(self):

        if len(self.decay_times) >= 10:

            t = np.asarray(
                self.decay_times
            )

            values = np.asarray(
                self.decay_values
            )

            for i in range(48):

                self.tau[i], self.r2[i] = (
                    fit_decay(
                        t,
                        values[:, i],
                        self.noise[i]
                    )
                )

        self.decay_times.clear()

        self.decay_values.clear()

    def update(
        self,
        raw,
        light,
        phase
    ):

        self.raw = raw.copy()

        if self.previous is None:

            self.previous = raw.copy()

        self.delta = (
            raw - self.previous
        )

        self.previous = raw.copy()

        # Detect illumination transitions.

        if self.last_light is not None:

            if self.last_light and not light:

                self.decay_times.clear()

                self.decay_values.clear()

            elif not self.last_light and light:

                self.finish_decay()

                if len(self.dark_samples) >= 5:

                    data = np.asarray(
                        self.dark_samples
                    )

                    self.dark = np.median(
                        data,
                        axis=0
                    )

                    self.noise = np.maximum(
                        data.std(axis=0),
                        0.1
                    )

                    self.dark_ready = True

                self.dark_samples.clear()

                self.peak[:] = 0

                self.cycles += 1

        # Automatic dark reference.

        if not light and phase >= 4.0:

            self.dark_samples.append(
                raw.copy()
            )

        if self.dark_ready:

            self.response = raw - self.dark

        else:

            self.response[:] = 0

        # Maximum illumination response.

        if light and self.dark_ready:

            mask = (
                np.abs(self.response)
                > np.abs(self.peak)
            )

            self.peak[mask] = (
                self.response[mask]
            )

        # Record decay after illumination.

        if (
            not light
            and self.dark_ready
            and self.cycles > 0
        ):

            self.decay_times.append(
                phase
            )

            self.decay_values.append(
                self.response.copy()
            )

        # Spatial-temporal interactions.

        interaction = np.outer(
            self.response,
            self.delta
        )

        self.correlation = (
            0.95 * self.correlation
            + 0.05 * interaction
        )

        self.last_light = light

    def metrics(self):

        snr = (
            np.abs(self.peak)
            / np.maximum(
                self.noise,
                0.1
            )
        )

        valid = np.isfinite(
            self.tau
        )

        tau = (
            np.median(self.tau[valid])
            if np.any(valid)
            else np.nan
        )

        return {

            "active": int(
                np.sum(snr >= 3)
            ),

            "snr": float(
                np.mean(snr)
            ),

            "tau": tau,

            "valid": int(
                np.sum(valid)
            ),

            "energy": float(
                np.linalg.norm(
                    self.response
                )
            )
        }


# ============================================================
# GRAYSCALE IMAGE GENERATOR
# ============================================================

def grayscale(
    values,
    gain=1.0,
    signed=False,
    auto=True
):

    x = np.asarray(
        values,
        dtype=np.float64
    ).copy()

    x = np.nan_to_num(
        x,
        nan=0.0
    )

    if signed:

        scale = (
            max(np.max(np.abs(x)), 1.0)
            if auto
            else 1023.0
        )

        image = (
            127.5
            + 127.5 * gain * x / scale
        )

    elif auto:

        low = x.min()

        high = x.max()

        span = max(
            high - low,
            1.0
        )

        image = (
            255.0
            * gain
            * (x - low)
            / span
        )

    else:

        image = (
            255.0
            * gain
            * x / 1023.0
        )

    return np.clip(
        image,
        0,
        255
    ).astype(np.uint8).reshape(
        ROWS,
        COLS
    )


def lifetime_image(tau, maximum=5.0):

    x = np.nan_to_num(
        tau,
        nan=0.0
    )

    return np.clip(
        x / maximum * 255.0,
        0,
        255
    ).astype(np.uint8).reshape(
        ROWS,
        COLS
    )


def panel(
    image,
    title,
    size=256,
    interpolate=True
):

    method = (
        cv2.INTER_CUBIC
        if interpolate
        else cv2.INTER_NEAREST
    )

    display = cv2.resize(
        image,
        (size, size),
        interpolation=method
    )

    canvas = np.zeros(
        (size + 28, size),
        dtype=np.uint8
    )

    canvas[28:, :] = display

    cv2.putText(
        canvas,
        title,
        (7, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        255,
        1,
        cv2.LINE_AA
    )

    return canvas


def make_display(
    processor,
    light,
    phase,
    wavelength,
    gain=1.0,
    auto=True,
    interpolate=True,
    size=256
):

    raw = grayscale(
        processor.raw,
        500,
        auto=auto
    )

    response = grayscale(
        processor.response,
        gain,
        signed=True,
        auto=auto
    )

    delta = grayscale(
        processor.delta,
        gain,
        signed=True,
        auto=auto
    )

    tau = lifetime_image(
        processor.tau
    )

    top = np.hstack([

        panel(
            raw,
            "RAW ELECTRODES",
            size,
            interpolate
        ),

        panel(
            response,
            "PHOTOCARRIER RESPONSE",
            size,
            interpolate
        )
    ])

    bottom = np.hstack([

        panel(
            delta,
            "TEMPORAL DIFFERENCE",
            size,
            interpolate
        ),

        panel(
            tau,
            "EFFECTIVE DECAY: 0-5s",
            size,
            interpolate
        )
    ])

    image = np.vstack([
        top,
        bottom
    ])

    metrics = processor.metrics()

    footer = np.zeros(
        (90, image.shape[1]),
        dtype=np.uint8
    )

    state = (
        "LIGHT ON"
        if light
        else "LIGHT OFF"
    )

    tau_value = metrics["tau"]

    tau_text = (
        f"{tau_value:.4f}s"
        if np.isfinite(tau_value)
        else "Unresolved"
    )

    lines = [

        f"UCO48 | {state} | {phase:.2f}s",

        f"Wavelength: {wavelength:.0f} nm"
        f" | Cycle: {processor.cycles}",

        f"Decay: {tau_text}"
        f" | Active: {metrics['active']}/48"
    ]

    for i, text in enumerate(lines):

        cv2.putText(
            footer,
            text,
            (8, 22 + i * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            255,
            1,
            cv2.LINE_AA
        )

    return np.vstack([
        image,
        footer
    ])


# ============================================================
# ANIMATED GIF RECORDER
# ============================================================

class GIFRecorder:

    def __init__(
        self,
        filename,
        fps,
        seconds
    ):

        self.filename = filename

        self.fps = fps

        self.seconds = seconds

        self.interval = 1.0 / fps

        self.frames = deque()

        self.timestamps = deque()

        self.last_capture = None

    def add(self, image, timestamp):

        if self.last_capture is not None:

            if (
                timestamp - self.last_capture
                < self.interval - 1e-6
            ):

                return

        self.frames.append(
            Image.fromarray(
                image.astype(np.uint8)
            ).convert("L")
        )

        self.timestamps.append(
            timestamp
        )

        self.last_capture = timestamp

        while (
            len(self.timestamps) > 1
            and timestamp - self.timestamps[0]
            > self.seconds
        ):

            self.frames.popleft()

            self.timestamps.popleft()

    def save(self):

        if not self.frames:

            print("\nNo GIF frames recorded.")

            return

        frames = list(
            self.frames
        )

        timestamps = np.asarray(
            self.timestamps
        )

        if len(timestamps) > 1:

            intervals = np.diff(
                timestamps
            )

            durations = [
                max(
                    10,
                    int(round(dt * 1000 / 10)) * 10
                )
                for dt in intervals
            ]

            durations.append(
                durations[-1]
            )

        else:

            durations = [
                int(1000 / self.fps)
            ]

        frames[0].save(
            self.filename,

            save_all=True,

            append_images=frames[1:],

            duration=durations,

            loop=0,

            optimize=True
        )

        print(
            f"\nGIF saved: {self.filename}"
        )

        print(
            f"GIF frames: {len(frames)}"
        )

        print(
            f"GIF duration: "
            f"{sum(durations)/1000:.2f}s"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--port",
        default="COM6"
    )

    ap.add_argument(
        "--baud",
        type=int,
        default=115200
    )

    ap.add_argument(
        "--wavelength",
        type=float,
        default=450
    )

    ap.add_argument(
        "--gif",
        default="uco48_photocarrier.gif"
    )

    ap.add_argument(
        "--gif-fps",
        type=int,
        default=10
    )

    ap.add_argument(
        "--gif-seconds",
        type=float,
        default=24
    )

    ap.add_argument(
        "--duration",
        type=float,
        default=0
    )

    ap.add_argument(
        "--size",
        type=int,
        default=256
    )

    ap.add_argument(
        "--output",
        default="photocarrier.csv"
    )

    ap.add_argument(
        "--headless",
        action="store_true"
    )

    args = ap.parse_args()

    if args.gif_fps <= 0:

        ap.error("--gif-fps must be positive")

    if args.gif_seconds <= 0:

        ap.error("--gif-seconds must be positive")

    if args.wavelength <= 0:

        ap.error("--wavelength must be positive")

    if args.duration < 0:

        ap.error("--duration cannot be negative")

    if args.size < 128:

        ap.error("--size must be at least 128")

    photon_energy = (
        1239.841984 / args.wavelength
    )

    arduino = ArduinoUCO(
        args.port,
        args.baud
    )

    processor = PhotocarrierProcessor()

    recorder = GIFRecorder(
        args.gif,
        args.gif_fps,
        args.gif_seconds
    )

    logfile = open(
        args.output,
        "w",
        newline=""
    )

    writer = csv.writer(
        logfile
    )

    writer.writerow(

        [
            "sequence",
            "time_s",
            "phase_s",
            "light",
            "wavelength_nm"
        ]

        + [

            f"ADC_{i+1}"

            for i in range(48)
        ]
    )

    if not args.headless:

        cv2.namedWindow(
            WINDOW,
            cv2.WINDOW_NORMAL
        )

        cv2.createTrackbar(
            "Gain x0.1",
            WINDOW,
            10,
            500,
            lambda x: None
        )

        cv2.createTrackbar(
            "Auto contrast",
            WINDOW,
            1,
            1,
            lambda x: None
        )

        cv2.createTrackbar(
            "Interpolation",
            WINDOW,
            1,
            1,
            lambda x: None
        )

    print("=" * 70)

    print("UCO48 PHOTOCARRIER GIF RECORDER")

    print("=" * 70)

    print("Arduino      :", args.port)

    print("Electrodes   : A0-A5")

    print("Channels     : 48")

    print("Illumination : D9")

    print("Wavelength   :", args.wavelength, "nm")

    print(
        "Photon energy:",
        round(photon_energy, 4),
        "eV"
    )

    print("GIF output   :", args.gif)

    print("GIF FPS      :", args.gif_fps)

    print("GIF seconds  :", args.gif_seconds)

    print("Webcam       : None")

    print("ECC          : None")

    print("Q: Quit | S: Save PNG | G: Save GIF")

    print("=" * 70)

    frames = 0

    start = time.perf_counter()

    try:

        while True:

            now = time.perf_counter()

            elapsed = now - start

            if (
                args.duration > 0
                and elapsed >= args.duration
            ):

                break

            packet = arduino.read()

            if packet is None:

                if not args.headless:

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):

                        break

                continue

            seq, stamp, phase, light, raw = packet

            processor.update(
                raw,
                light,
                phase
            )

            frames += 1

            writer.writerow(

                [
                    seq,
                    stamp,
                    phase,
                    int(light),
                    args.wavelength
                ]

                + raw.tolist()
            )

            if frames % 50 == 0:

                logfile.flush()

            metrics = processor.metrics()

            elapsed = max(
                time.perf_counter() - start,
                1e-9
            )

            fps = frames / elapsed

            tau = metrics["tau"]

            tau_text = (
                f"{tau:.4f}s"
                if np.isfinite(tau)
                else "Unresolved"
            )

            state = (
                "LIGHT"
                if light
                else "DARK "
            )

            gain = 500.0

            auto = True

            interpolate = True

            if not args.headless:

                gain = cv2.getTrackbarPos(
                    "Gain x0.1",
                    WINDOW
                ) / 10.0

                auto = bool(
                    cv2.getTrackbarPos(
                        "Auto contrast",
                        WINDOW
                    )
                )

                interpolate = bool(
                    cv2.getTrackbarPos(
                        "Interpolation",
                        WINDOW
                    )
                )

            image = make_display(

                processor,

                light,

                phase,

                args.wavelength,

                gain=gain,

                auto=auto,

                interpolate=interpolate,

                size=args.size
            )

            # Record using Arduino acquisition timestamps.

            recorder.add(
                image,
                stamp
            )

            print(

                f"\r{state} "
                f"{phase:4.2f}s | "

                f"FPS={fps:5.1f} | "

                f"Cycles={processor.cycles} | "

                f"Active={metrics['active']}/48 | "

                f"SNR={metrics['snr']:.2f} | "

                f"Tau={tau_text} | "

                f"Fits={metrics['valid']}/48 | "

                f"GIF={len(recorder.frames)} frames",

                end="",

                flush=True
            )

            if not args.headless:

                cv2.imshow(
                    WINDOW,
                    image
                )

                key = (
                    cv2.waitKey(1)
                    & 0xFF
                )

                if key == ord("q"):

                    break

                elif key == ord("s"):

                    cv2.imwrite(
                        "uco48_photocarrier.png",
                        image
                    )

                    print("\nPNG saved.")

                elif key == ord("g"):

                    recorder.save()

    except KeyboardInterrupt:

        pass

    finally:

        arduino.close()

        logfile.close()

        cv2.destroyAllWindows()

        recorder.save()

        np.savez_compressed(

            "photocarrier.npz",

            raw=processor.raw,

            dark=processor.dark,

            noise=processor.noise,

            response=processor.response,

            peak=processor.peak,

            delta=processor.delta,

            tau=processor.tau,

            fit_r2=processor.r2,

            correlation=processor.correlation,

            wavelength_nm=args.wavelength,

            photon_energy_ev=photon_energy
        )

        print("\nExperiment complete.")

        print("CSV:", args.output)

        print("NPZ: photocarrier.npz")

        print("GIF:", args.gif)


if __name__ == "__main__":

    main()
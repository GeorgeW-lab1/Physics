import numpy as np
import math

# ==========================================
# UNIVERSAL CAUSAL ORTHOGONALITY
# Missing Number Sequence Reconstruction
# George Wagenknecht
# ==========================================

P = 0.5
EPS = 1e-12
TOLERANCE = 1e-7
MAX_PRIME = 100000

# ==========================================
# MATHEMATICAL FUNCTIONS
# ==========================================

def primes(limit):

    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False

    for n in range(2, math.isqrt(limit) + 1):

        if sieve[n]:
            sieve[n*n::n] = False

    return np.flatnonzero(sieve)


PRIMES = primes(MAX_PRIME)


def fibonacci(n):

    a, b = 0, 1

    for _ in range(n):
        a, b = b, a + b

    return a


# ==========================================
# UNIVERSAL CAUSAL ORTHOGONALITY
# ==========================================

class UCO:

    def __init__(self):

        self.candidates = []

    def evaluate(self, name, A, y, full_A):

        A = np.asarray(A, dtype=float)
        y = np.asarray(y, dtype=float)
        full_A = np.asarray(full_A, dtype=float)

        if A.shape[0] < A.shape[1]:
            return

        if np.linalg.matrix_rank(A) < A.shape[1]:
            return

        # Association reconstruction
        coefficients = np.linalg.pinv(A) @ y

        # Orthogonal evidence projector
        projector = A @ np.linalg.pinv(A)

        supported = projector @ y

        residual = y - supported

        energy = float(y @ y)

        supported_energy = float(
            supported @ supported
        )

        residual_energy = float(
            residual @ residual
        )

        eta = (
            supported_energy / energy
            if energy > EPS else 1.0
        )

        orthogonality = float(
            supported @ residual
        )

        energy_error = abs(
            energy
            - supported_energy
            - residual_energy
        )

        reconstruction = full_A @ coefficients

        error = float(
            np.linalg.norm(residual)
            / max(np.linalg.norm(y), EPS)
        )

        complexity = A.shape[1]

        score = error + 0.001 * complexity

        self.candidates.append({
            "name": name,
            "sequence": reconstruction,
            "error": error,
            "score": score,
            "eta": eta,
            "orth": orthogonality,
            "energy_error": energy_error,
            "complexity": complexity
        })

    def polynomial(self, x, y, full_x):

        for degree in range(4):

            A = np.vander(
                x,
                degree + 1,
                increasing=True
            )

            full_A = np.vander(
                full_x,
                degree + 1,
                increasing=True
            )

            self.evaluate(
                f"Polynomial degree {degree}",
                A,
                y,
                full_A
            )

    def geometric(self, x, y, full_x):

        if np.any(y <= 0):
            return

        A = np.column_stack([
            np.ones(len(x)),
            x
        ])

        full_A = np.column_stack([
            np.ones(len(full_x)),
            full_x
        ])

        coefficients = (
            np.linalg.pinv(A) @ np.log(y)
        )

        with np.errstate(over="ignore"):

            basis = np.exp(
                full_A @ coefficients
            )

        if not np.all(np.isfinite(basis)):
            return

        self.evaluate(
            "Geometric",
            basis[x.astype(int), None],
            y,
            basis[:, None]
        )

    def template(self, name, values, x, y):

        values = np.asarray(
            values,
            dtype=float
        )

        if not np.all(np.isfinite(values)):
            return

        self.evaluate(
            name,
            values[x.astype(int), None],
            y,
            values[:, None]
        )

    def mathematical_templates(
        self, x, y, full_x
    ):

        length = len(full_x)

        for offset in range(5):

            indices = (
                full_x.astype(int) + offset
            )

            self.template(
                f"Fibonacci offset={offset}",
                [fibonacci(int(n)) for n in indices],
                x,
                y
            )

            self.template(
                f"Prime offset={offset}",
                PRIMES[indices],
                x,
                y
            )

            self.template(
                f"Factorial offset={offset}",
                [
                    float(math.factorial(int(n)))
                    for n in indices
                ],
                x,
                y
            )

            self.template(
                f"Triangular offset={offset}",
                indices * (indices + 1) / 2,
                x,
                y
            )

    def alternating(self, x, y, full_x):

        parity = x % 2

        A = np.column_stack([
            1 - parity,
            x * (1 - parity),
            parity,
            x * parity
        ])

        parity = full_x % 2

        full_A = np.column_stack([
            1 - parity,
            full_x * (1 - parity),
            parity,
            full_x * parity
        ])

        self.evaluate(
            "Alternating arithmetic",
            A,
            y,
            full_A
        )

    def solve(self, sequence):

        assert P == 0.5

        self.candidates = []

        full_x = np.arange(
            len(sequence),
            dtype=float
        )

        known = np.array([
            n is not None
            for n in sequence
        ])

        x = full_x[known]

        y = np.array([
            n for n in sequence
            if n is not None
        ], dtype=float)

        if len(y) < 3:
            return []

        self.polynomial(x, y, full_x)

        self.geometric(x, y, full_x)

        self.mathematical_templates(
            x, y, full_x
        )

        self.alternating(x, y, full_x)

        self.candidates.sort(
            key=lambda r: r["score"]
        )

        return self.candidates


# ==========================================
# DISPLAY
# ==========================================

def format_number(n):

    if abs(n - round(n)) < 1e-6:
        return str(int(round(n)))

    return f"{n:.6f}"


def display(sequence, results):

    if not results:

        print("Insufficient evidence.")
        return

    missing = [
        i for i, n in enumerate(sequence)
        if n is None
    ]

    print("\n" + "=" * 70)
    print("UCO RECONSTRUCTION RESULTS")
    print("=" * 70)

    for rank, result in enumerate(
        results[:5], 1
    ):

        predicted = result["sequence"]

        print(f"\nCandidate #{rank}")

        print(
            "Association:",
            result["name"]
        )

        print(
            "Sequence:",
            ", ".join(
                format_number(
                    predicted[i]
                    if n is None else n
                )
                for i, n in enumerate(sequence)
            )
        )

        for i in missing:

            print(
                f"Missing position {i+1}:",
                format_number(predicted[i])
            )

        print(
            f"Evidence alignment: "
            f"{result['eta']:.10f}"
        )

        print(
            f"Residual error: "
            f"{result['error']:.4e}"
        )

        print(
            f"Orthogonality: "
            f"{result['orth']:.4e}"
        )

        print(
            f"Energy error: "
            f"{result['energy_error']:.4e}"
        )

        print(
            f"Selection score: "
            f"{result['score']:.8f}"
        )

        print(
            "Known evidence:",
            "MATCH"
            if result["error"] < TOLERANCE
            else "APPROXIMATE"
        )

    best = results[0]

    print("\n" + "=" * 70)

    print("SELECTED ASSOCIATION:", best["name"])

    print(
        "MISSING NUMBERS:",
        ", ".join(
            format_number(best["sequence"][i])
            for i in missing
        )
    )

    print(f"Fixed p: {P:.6f}")

    if best["error"] >= TOLERANCE:

        print(
            "WARNING: No exact supported "
            "pattern was identified."
        )

    alternatives = [
        r for r in results
        if r["error"] < TOLERANCE
        and any(
            abs(
                r["sequence"][i]
                - best["sequence"][i]
            ) > TOLERANCE
            for i in missing
        )
    ]

    if alternatives:

        print(
            "WARNING: Multiple mathematical "
            "solutions fit the observations."
        )


# ==========================================
# INTERACTIVE SOLVER
# ==========================================

def main():

    model = UCO()

    print("=" * 70)
    print("UNIVERSAL CAUSAL ORTHOGONALITY")
    print("MISSING NUMBER SEQUENCE SOLVER")
    print("George Wagenknecht")
    print("=" * 70)

    print("Enter ? for missing numbers.")
    print("Example: 1, 4, 9, ?, 25")
    print("Enter Q to quit.")

    while True:

        entry = input(
            "\nSequence: "
        ).strip()

        if entry.lower() == "q":
            break

        try:

            sequence = [
                None if n.strip() == "?"
                else float(n.strip())
                for n in entry.split(",")
            ]

            if not 4 <= len(sequence) <= 100:

                print(
                    "Enter 4-100 sequence positions."
                )
                continue

            if None not in sequence:

                print(
                    "Include at least one ?"
                )
                continue

            if any(
                not math.isfinite(n)
                for n in sequence
                if n is not None
            ):

                print("Use finite numbers.")
                continue

            results = model.solve(sequence)

            display(sequence, results)

        except (ValueError, OverflowError):

            print("Invalid sequence.")


if __name__ == "__main__":
    main()
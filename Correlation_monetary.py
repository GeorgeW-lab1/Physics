import math
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================

CORRELATION = 0.93
MONETARY_VALUE = 100.0
COST = 60.0

PEOPLE = 1000
USES_PER_PERSON = 100

SUCCESS_PROBABILITY = 1.0

EVIDENCE_PROBABILITY = 0.93
SALES_PROBABILITY = 0.95

SAMPLES = 100000

# ==========================================
# MATHEMATICAL MODEL
# ==========================================

class CorrelationSubstanceSales:

    def __init__(self, r, value, cost):

        self.r = r
        self.value = value
        self.cost = cost

    def mutual_information(self):

        r = np.clip(self.r, -0.999999, 0.999999)

        return -0.5 * math.log(1 - r ** 2)

    def substance(self, causal=True):

        return self.r if causal else 0.0

    def financial_value(self, causal=True):

        tau = self.substance(causal)

        return self.value * tau - self.cost

    def robust_value(self):

        return min(
            self.financial_value(True),
            self.financial_value(False)
        )

    def persuasive_distortion(self, pe, pm):

        pe = np.clip(pe, 1e-12, 1 - 1e-12)
        pm = np.clip(pm, 1e-12, 1 - 1e-12)

        return (
            pe * math.log(pe / pm)
            + (1 - pe) * math.log(
                (1 - pe) / (1 - pm)
            )
        )

    def purchase_bound(self, prior):

        if self.cost <= 0:
            return 1.0

        return min(
            1.0,
            prior * self.value / self.cost
        )

    def aggregate_profit(
        self,
        people,
        uses,
        probability=1.0,
        causal=True
    ):

        applications = people * uses

        tau = self.substance(causal)

        gross = (
            applications
            * probability
            * self.value
            * tau
        )

        expenditure = applications * self.cost

        return gross - expenditure

    def simulate(self, samples):

        rng = np.random.default_rng(42)

        u = rng.normal(size=samples)
        v = rng.normal(size=samples)

        x = u

        noise = math.sqrt(1 - self.r ** 2) * v

        # M1: causal association
        y1 = self.r * x + noise

        # M2: common-cause association
        y2 = self.r * u + noise

        return (
            np.corrcoef(x, y1)[0, 1],
            np.corrcoef(x, y2)[0, 1]
        )


# ==========================================
# EXECUTION
# ==========================================

def main():

    model = CorrelationSubstanceSales(
        CORRELATION,
        MONETARY_VALUE,
        COST
    )

    r1, r2 = model.simulate(SAMPLES)

    applications = PEOPLE * USES_PER_PERSON

    profit = model.aggregate_profit(
        PEOPLE,
        USES_PER_PERSON,
        SUCCESS_PROBABILITY,
        causal=True
    )

    alternative = model.aggregate_profit(
        PEOPLE,
        USES_PER_PERSON,
        SUCCESS_PROBABILITY,
        causal=False
    )

    print("=" * 60)
    print("CORRELATION, SUBSTANCE AND SALES")
    print("George Wagenknecht")
    print("=" * 60)

    print(f"People:                 {PEOPLE:,}")
    print(f"Uses per person:        {USES_PER_PERSON:,}")
    print(f"Total applications:     {applications:,}")

    print("\nSTATISTICAL ANALYSIS")

    print(f"Correlation M1:         {r1:.6f}")
    print(f"Correlation M2:         {r2:.6f}")

    print(
        f"Mutual information:     "
        f"{model.mutual_information():.6f} nats"
    )

    print(
        f"Persuasive distortion:  "
        f"{model.persuasive_distortion(EVIDENCE_PROBABILITY, SALES_PROBABILITY):.6f}"
    )

    print("\nFINANCIAL ANALYSIS")

    print(
        f"Causal substance:       "
        f"{model.substance(True):.4f}"
    )

    print(
        f"Value per application: "
        f"${model.financial_value(True):,.2f}"
    )

    print(
        f"Robust minimum value:  "
        f"${model.robust_value():,.2f}"
    )

    print(
        f"Total expenditure:     "
        f"${applications * COST:,.2f}"
    )

    print(
        f"Potential net benefit: "
        f"${profit:,.2f}"
    )

    print(
        f"Noncausal alternative: "
        f"${alternative:,.2f}"
    )

    print(
        f"Return on cost:        "
        f"{profit / (applications * COST) * 100:.2f}%"
    )

    print("\nFINANCIAL SCALING")

    for n in [1, 10, 100, 1000, 10000, 100000, 1000000]:

        result = model.aggregate_profit(
            n,
            USES_PER_PERSON,
            SUCCESS_PROBABILITY
        )

        print(f"{n:>12,} people | ${result:>18,.2f}")

    print("=" * 60)


if __name__ == "__main__":
    main()

import math
from typing import Dict, Sequence


class BenfordAnomalyScorer:
    """Computes chi-squared deviation from Benford's Law first-digit distribution."""

    EXPECTED = {d: math.log10(1.0 + 1.0 / d) for d in range(1, 10)}

    def score(self, amounts: Sequence[float]) -> Dict[str, float]:
        digits = []
        for a in amounts:
            val = abs(float(a))
            if val > 0:
                first_char = f"{val:.12e}"[0]
                if "1" <= first_char <= "9":
                    digits.append(int(first_char))
        n = len(digits)
        if n == 0:
            return {"chi_squared": 0.0, "sample_size": 0.0, "anomalous": 0.0}
        chi_sq = 0.0
        for d in range(1, 10):
            obs = digits.count(d)
            exp = n * self.EXPECTED[d]
            chi_sq += ((obs - exp) ** 2) / exp
        return {
            "chi_squared": round(chi_sq, 4),
            "sample_size": float(n),
            "anomalous": 1.0 if chi_sq > 15.507 else 0.0,  # df=8, p=0.05
        }

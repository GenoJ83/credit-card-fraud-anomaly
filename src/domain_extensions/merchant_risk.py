from collections import defaultdict
from typing import Dict, Sequence, Tuple


class MerchantRiskAggregator:
    """Computes Bayesian-smoothed historical fraud rates per merchant category."""

    def __init__(self, prior_rate: float = 0.01, prior_weight: float = 20.0) -> None:
        self.prior_rate = prior_rate
        self.prior_weight = prior_weight
        self._stats: Dict[str, Tuple[int, int]] = defaultdict(lambda: (0, 0))

    def fit(self, records: Sequence[Tuple[str, int]]) -> "MerchantRiskAggregator":
        for merchant, is_fraud in records:
            cnt, frauds = self._stats[merchant]
            self._stats[merchant] = (cnt + 1, frauds + int(bool(is_fraud)))
        return self

    def risk_score(self, merchant: str) -> float:
        cnt, frauds = self._stats.get(merchant, (0, 0))
        return round((frauds + self.prior_rate * self.prior_weight) / (cnt + self.prior_weight), 6)

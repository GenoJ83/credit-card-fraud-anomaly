from typing import Dict, Sequence


class AlertBudgetThresholdTuner:
    """Selects anomaly score threshold matching investigator capacity and expected cost."""

    @staticmethod
    def tune_for_alert_rate(scores: Sequence[float], max_alert_rate: float = 0.02) -> float:
        if not scores:
            raise ValueError("scores cannot be empty")
        ranked = sorted(scores, reverse=True)
        k = max(1, int(len(ranked) * max_alert_rate))
        return float(ranked[min(k - 1, len(ranked) - 1)])

    @staticmethod
    def precision_at_k(y_true: Sequence[int], scores: Sequence[float], k: int) -> float:
        if k <= 0 or not y_true:
            return 0.0
        paired = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)[:k]
        return sum(label for _, label in paired) / len(paired)

    @staticmethod
    def cost_summary(
        y_true: Sequence[int],
        scores: Sequence[float],
        threshold: float,
        fp_cost: float = 5.0,
        fn_cost: float = 100.0,
    ) -> Dict[str, float]:
        fp = sum(1 for y, s in zip(y_true, scores) if s >= threshold and y == 0)
        fn = sum(1 for y, s in zip(y_true, scores) if s < threshold and y == 1)
        return {"fp": float(fp), "fn": float(fn), "total_cost": fp * fp_cost + fn * fn_cost}

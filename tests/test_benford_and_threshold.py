from src.domain_extensions.benford_scorer import BenfordAnomalyScorer
from src.domain_extensions.threshold_tuner import AlertBudgetThresholdTuner


def test_benford_flags_uniform_nine_digits():
    scorer = BenfordAnomalyScorer()
    fraudulent = [95.0, 91.2, 98.4, 92.1, 99.0, 94.5, 93.2, 97.1, 96.0, 90.5]
    res = scorer.score(fraudulent)
    assert res["anomalous"] == 1.0
    assert res["chi_squared"] > 50.0


def test_alert_budget_tuner():
    y_true = [1, 1, 0, 0, 0]
    scores = [0.95, 0.88, 0.40, 0.20, 0.10]
    assert AlertBudgetThresholdTuner.precision_at_k(y_true, scores, k=2) == 1.0
    th = AlertBudgetThresholdTuner.tune_for_alert_rate(scores, max_alert_rate=0.4)
    assert th == 0.88
    cost = AlertBudgetThresholdTuner.cost_summary(y_true, scores, threshold=0.85)
    assert cost["total_cost"] == 0.0

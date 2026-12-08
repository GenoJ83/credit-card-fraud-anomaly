from src.domain_extensions.merchant_risk import MerchantRiskAggregator


def test_merchant_risk_smoothing():
    agg = MerchantRiskAggregator(prior_rate=0.02, prior_weight=10.0)
    agg.fit([("m_high", 1)] * 10 + [("m_safe", 0)] * 20)
    assert agg.risk_score("m_high") > agg.risk_score("unseen") > agg.risk_score("m_safe")

from src.domain_extensions.velocity_rules import TransactionVelocityMonitor


def test_velocity_sliding_window():
    mon = TransactionVelocityMonitor(window_seconds=60.0)
    s1 = mon.record("card-1", 100.0, 50.0)
    assert s1["tx_count"] == 1.0
    s2 = mon.record("card-1", 120.0, 150.0)
    assert s2["tx_count"] == 2.0 and s2["window_spend"] == 200.0
    s3 = mon.record("card-1", 170.0, 25.0)  # drops t=100
    assert s3["tx_count"] == 2.0 and s3["window_spend"] == 175.0

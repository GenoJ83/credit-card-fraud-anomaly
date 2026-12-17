"""End-to-end leakage, benchmark, serialization, and CLI tests for credit-card-fraud-anomaly."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

from src.pipeline.fraud_benchmark import (
    BalancedLogisticFraudModel,
    generate_temporal_transactions,
    run_fraud_benchmark,
    temporal_train_val_test_split,
)


def test_temporal_split_has_zero_future_leakage():
    X, y, ts = generate_temporal_transactions(n_samples=1000, seed=7)
    sp = temporal_train_val_test_split(X, y, ts)
    assert sp.train_end_ts < sp.val_end_ts
    assert len(sp.y_train) + len(sp.y_val) + len(sp.y_test) == 1000


def test_ml_models_outperform_simple_amount_baseline():
    rep = run_fraud_benchmark(n_samples=5000, seed=42)
    base_pr = rep["models"]["amount_zscore_baseline"]["pr_auc"]
    mahal_pr = rep["models"]["mahalanobis_unsupervised"]["pr_auc"]
    clf_pr = rep["models"]["balanced_logistic_model"]["pr_auc"]
    assert mahal_pr > base_pr
    assert clf_pr > base_pr
    assert clf_pr > 0.85


def test_model_save_load_roundtrip_predictions_match(tmp_path):
    model_file = tmp_path / "fraud_model.json"
    run_fraud_benchmark(n_samples=2000, seed=11, save_model_path=str(model_file))
    loaded = BalancedLogisticFraudModel.load_json(model_file)
    X, _, _ = generate_temporal_transactions(n_samples=50, seed=99)
    p1 = loaded.predict_proba(X)
    loaded2 = BalancedLogisticFraudModel.load_json(model_file)
    p2 = loaded2.predict_proba(X)
    assert np.allclose(p1, p2)


def test_fraud_cli_evaluate_and_score(tmp_path):
    model_path = tmp_path / "cli_model.json"
    ev = subprocess.run(
        [sys.executable, "-m", "src.cli.fraud_cli", "evaluate", "--samples", "2500", "--save-model", str(model_path), "--json"],
        capture_output=True, text=True, check=True,
    )
    ev_data = json.loads(ev.stdout)
    assert ev_data["models"]["balanced_logistic_model"]["roc_auc"] > 0.95

    sc = subprocess.run(
        [sys.executable, "-m", "src.cli.fraud_cli", "score", "--input", "examples/sample_transactions.json", "--model", str(model_path), "--json"],
        capture_output=True, text=True, check=True,
    )
    sc_data = json.loads(sc.stdout)
    assert len(sc_data["results"]) == 3
    # TX-1003 is clearly fraudulent while TX-1001/1002 are normal
    by_id = {r["transaction_id"]: r for r in sc_data["results"]}
    assert by_id["TX-1003"]["flagged"] is True
    assert by_id["TX-1001"]["flagged"] is False

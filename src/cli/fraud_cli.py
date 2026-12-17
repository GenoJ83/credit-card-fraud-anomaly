"""Production CLI for fraud model evaluation, training, and transaction batch scoring."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from src.pipeline.fraud_benchmark import (
    FEATURE_COLS,
    BalancedLogisticFraudModel,
    run_fraud_benchmark,
)


def _cmd_evaluate(args: argparse.Namespace) -> int:
    report = run_fraud_benchmark(n_samples=args.samples, seed=args.seed, save_model_path=args.save_model)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Fraud Detection Temporal Benchmark (n={report['dataset']['n_samples']}, test_frauds={report['dataset']['test_fraud_count']})")
        for name, m in report["models"].items():
            print(f"  {name:26s} PR-AUC={m['pr_auc']:.4f}  ROC-AUC={m['roc_auc']:.4f}  Recall@1%FPR={m['recall_at_1pct_fpr']:.4f}")
        opt = report["validation_threshold_tuning"]
        print(f"  Optimal Cost Threshold: {opt['threshold']:.4f} (val F1={opt['f1_at_threshold']:.4f})")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    model_path = pathlib.Path(args.model)
    if not model_path.exists():
        run_fraud_benchmark(n_samples=4000, seed=42, save_model_path=str(model_path))
    model = BalancedLogisticFraudModel.load_json(model_path)
    records = json.loads(pathlib.Path(args.input).read_text(encoding="utf-8"))
    X = np.array([[float(r[c]) for c in FEATURE_COLS] for r in records], dtype=np.float64)
    probs = model.predict_proba(X)
    results = [
        {
            "transaction_id": r.get("transaction_id", f"TX-{idx}"),
            "fraud_probability": round(float(p), 5),
            "flagged": bool(p >= model.threshold),
            "threshold": model.threshold,
        }
        for idx, (r, p) in enumerate(zip(records, probs))
    ]
    if args.json:
        print(json.dumps({"results": results, "flagged_count": sum(1 for x in results if x["flagged"])}, indent=2))
    else:
        for row in results:
            flag = "ALERT" if row["flagged"] else "OK"
            print(f"  {row['transaction_id']:10s} prob={row['fraud_probability']:.4f} [{flag}]")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraud-detect", description="Credit-Card Fraud Anomaly CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Run leakage-free temporal benchmark")
    p_eval.add_argument("--samples", type=int, default=8000)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--save-model", type=str, default=None)
    p_eval.add_argument("--json", action="store_true")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_score = sub.add_parser("score", help="Score transactions from JSON file")
    p_score.add_argument("--input", "-i", required=True)
    p_score.add_argument("--model", "-m", default="models/fraud_logreg_v1.json")
    p_score.add_argument("--json", action="store_true")
    p_score.set_defaults(func=_cmd_score)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

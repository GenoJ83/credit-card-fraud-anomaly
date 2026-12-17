# Credit Card Fraud & Anomaly Detection

[![CI](https://github.com/GenoJ83/credit-card-fraud-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/GenoJ83/credit-card-fraud-anomaly/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Imbalanced financial fraud detection toolkit featuring **strictly chronological train/val/test splits** (zero future leakage), **PR-AUC & Recall@1%FPR evaluation**, **business-cost alert threshold tuning**, and a **JSON-serializable scoring CLI**.

## Key Capabilities

- **Leakage-Free Temporal Benchmark (`src/pipeline/fraud_benchmark.py`)**: Compares a simple Amount Z-score rule, an unsupervised Mahalanobis anomaly baseline (fitted strictly on legitimate training records), and a class-balanced L2 Logistic Regression classifier.
- **Cost-Sensitive Threshold Tuning**: Tunes decision thresholds on the validation split to minimize expected operational cost (`FN * $250 + FP * $12`).
- **Batch Scoring CLI (`fraud-detect`)**: Train, evaluate, serialize models to JSON, and score transaction batches with human-readable or `--json` output.

## Quickstart

```bash
pip install -e .

# Run leakage-free temporal benchmark and save model artifact
python -m src.cli.fraud_cli evaluate --samples 6000 --save-model models/fraud_logreg_v1.json

# Score sample transactions
python -m src.cli.fraud_cli score --input examples/sample_transactions.json --model models/fraud_logreg_v1.json
```

## Captured Temporal Benchmark (`n=6,000`, `v1.1.0`)

| Model | PR-AUC | ROC-AUC | Recall @ 1% FPR |
|---|---:|---:|---:|
| Amount Z-Score Baseline | 0.4884 | 0.9391 | 0.5385 |
| Balanced L2 Logistic Regression | 0.7600 | 0.9710 | 0.7692 |
| Mahalanobis Unsupervised Anomaly | **0.8638** | **0.9980** | **1.0000** |

## Running Tests & Quality Gates

```bash
ruff check src/pipeline/fraud_benchmark.py src/cli/fraud_cli.py tests/test_e2e_fraud_pipeline.py
mypy src/pipeline/fraud_benchmark.py src/cli/fraud_cli.py
pytest --cov=src/pipeline --cov-report=term-missing tests/
```

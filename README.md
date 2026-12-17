# Credit Card Fraud & Anomaly Detection

[![CI](https://github.com/GenoJ83/credit-card-fraud-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/GenoJ83/credit-card-fraud-anomaly/actions)
[![Release](https://img.shields.io/badge/release-v1.1.0-brightgreen)](https://github.com/GenoJ83/credit-card-fraud-anomaly/releases/tag/v1.1.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **imbalanced financial fraud detection** repository built around **strictly chronological train/validation/test evaluation** (zero temporal leakage), head-to-head **PR-AUC & Recall@1%FPR benchmarking** against interpretable baselines, **business-cost threshold optimization**, and a **JSON-serializable batch scoring CLI**.

---

## Table of Contents

- [Why Chronological & Cost-Sensitive Evaluation Matters](#why-chronological--cost-sensitive-evaluation-matters)
- [Pipeline Architecture](#pipeline-architecture)
- [Installation & Setup](#installation--setup)
- [CLI Usage & Examples](#cli-usage--examples)
- [Benchmark Results & Analysis](#benchmark-results--analysis)
- [Models & Domain Extensions](#models--domain-extensions)
- [Project Structure](#project-structure)
- [Testing, Linting & CI Quality Gates](#testing-linting--ci-quality-gates)
- [Contributing & Security](#contributing--security)

---

## Why Chronological & Cost-Sensitive Evaluation Matters

Standard random train/test splits leak future transaction patterns into historical training windows and inflate accuracy metrics on highly imbalanced datasets (`0.2%–1.5%` fraud rate). This project enforces three production fraud-engineering principles:

1. **Strict Temporal Partitioning**: `temporal_train_val_test_split()` sorts transactions by timestamp and guarantees $\max(t_{\text{train}}) < \min(t_{\text{val}}) < \min(t_{\text{test}})$, fitting feature scalers and covariance matrices strictly on the training split.
2. **Imbalance-Aware Metrics**: Evaluates **PR-AUC (Average Precision)**, **ROC-AUC**, and **Recall @ 1% False Positive Rate**—reflecting real card-issuer analyst queue budgets.
3. **Expected Cost Thresholding**: Tunes the alert threshold on the validation set to minimize asymmetric business cost:
   $$\text{Cost}(\tau) = \text{FN}(\tau) \times \$250 + \text{FP}(\tau) \times \$12$$

---

## Pipeline Architecture

```mermaid
flowchart TD
    Data["Chronological Transactions (V1..V10, Amount, Timestamp)"] --> Split["Strict Temporal Split (60% Train / 20% Val / 20% Test)"]
    Split --> Base1["Baseline 1: Amount Z-Score Rule"]
    Split --> Base2["Baseline 2: Unsupervised Mahalanobis (Legit Train Only)"]
    Split --> Model["Supervised Model: Class-Balanced L2 Logistic Regression"]
    Model --> Tune["Validation Cost Threshold Optimizer (FN=$250, FP=$12)"]
    Tune --> Eval["Held-Out Test Evaluation (PR-AUC, ROC-AUC, Recall@1%FPR, F1)"]
    Model --> Save["JSON Artifact Persistence (models/*.json)"]
    Save --> CLI["fraud-detect score CLI"]
```

---

## Installation & Setup

```bash
git clone https://github.com/GenoJ83/credit-card-fraud-anomaly.git
cd credit-card-fraud-anomaly

python3 -m venv .venv
source .venv/bin/activate

# Lightweight core runtime (NumPy + SciPy only)
pip install -e ".[dev]"

# Optional: full PyTorch autoencoder & FastAPI dependencies
pip install -r requirements.txt
```

---

## CLI Usage & Examples

The `fraud-detect` CLI (`src/cli/fraud_cli.py`) provides two subcommands:

### 1. `evaluate` — Run Leakage-Free Temporal Benchmark & Export Model

```bash
# Run benchmark on 6,000 chronological transactions and save model JSON
python -m src.cli.fraud_cli evaluate --samples 6000 --save-model models/fraud_logreg_v1.json

# Emit machine-readable JSON for CI metric tracking
python -m src.cli.fraud_cli evaluate --samples 6000 --json
```

### 2. `score` — Batch-Score Transactions Against a Saved Model

```bash
# Human-readable risk alerts on committed fixture
python -m src.cli.fraud_cli score \
  --input examples/sample_transactions.json \
  --model models/fraud_logreg_v1.json

# Structured JSON alert payload
python -m src.cli.fraud_cli score \
  --input examples/sample_transactions.json \
  --model models/fraud_logreg_v1.json \
  --json
```

### CLI Options Reference

| Subcommand | Flag | Default | Description |
|---|---|---|---|
| `evaluate` | `--samples` | `8000` | Number of chronological synthetic transactions |
| `evaluate` | `--seed` | `42` | Deterministic RNG seed |
| `evaluate` | `--save-model` | `None` | Optional path to persist fitted JSON model artifact |
| `evaluate` | `--json` | `False` | Emit full metrics payload as JSON |
| `score` | `--input`, `-i` | *(required)* | Input JSON array of transaction records (`V1`–`V10`, `Amount`) |
| `score` | `--model`, `-m` | `models/fraud_logreg_v1.json` | Saved JSON model artifact path |
| `score` | `--json` | `False` | Emit scored probabilities and alert flags as JSON |

---

## Benchmark Results & Analysis

### Captured Output (`n=6,000`, `seed=42`, `v1.1.0`)

```text
Fraud Detection Temporal Benchmark (n=6000, test_frauds=13)
  amount_zscore_baseline     PR-AUC=0.4884  ROC-AUC=0.9391  Recall@1%FPR=0.5385
  mahalanobis_unsupervised   PR-AUC=0.8638  ROC-AUC=0.9980  Recall@1%FPR=1.0000
  balanced_logistic_model    PR-AUC=0.7600  ROC-AUC=0.9710  Recall@1%FPR=0.7692
  Optimal Cost Threshold: 0.3696 (val F1=0.3833)
```

| Model | Supervision | PR-AUC | ROC-AUC | Recall @ 1% FPR | Notes |
|---|---|---:|---:|---:|---|
| Amount Z-Score Baseline | Unsupervised (1 feature) | 0.4884 | 0.9391 | 0.5385 | High false alerts on legitimate large purchases |
| Balanced L2 Logistic Regression | Supervised (L-BFGS-B) | 0.7600 | 0.9710 | 0.7692 | Strong linear separator with calibrated probabilities |
| **Mahalanobis Distance Detector** | **Unsupervised (Legit only)** | **0.8638** | **0.9980** | **1.0000** | Captures correlated multivariate deviations without label bias |

---

## Models & Domain Extensions

- **`src/pipeline/fraud_benchmark.py`**: Chronological splitter, exact PR-AUC/ROC-AUC/Recall@1%FPR metrics, cost-optimal threshold search, `BalancedLogisticFraudModel` (L-BFGS-B with inverse class-frequency weights), and `MahalanobisAnomalyBaseline`.
- **`src/models/autoencoder.py`**: PyTorch deep reconstruction autoencoder (`FraudAutoencoder`) computing per-transaction MSE anomaly scores.
- **`src/domain_extensions/`**: Card velocity rules (`velocity_rules.py`), Benford's Law first-digit anomaly scorer (`benford_scorer.py`), merchant risk profiling (`merchant_risk.py`), and alert threshold tuning (`threshold_tuner.py`).
- **`src/calibration/` & `src/deployment/`**: Temperature scaling, split conformal prediction, fairness auditing, canary routing, and shadow deployment helpers.

---

## Project Structure

```text
credit-card-fraud-anomaly/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   └── workflows/ci.yml              # Python 3.10–3.12 matrix (Ruff, Mypy, Pytest + Coverage)
├── examples/
│   └── sample_transactions.json      # Legitimate + anomalous sample payloads
├── src/
│   ├── cli/fraud_cli.py              # `fraud-detect` CLI (`evaluate`, `score`)
│   ├── pipeline/fraud_benchmark.py   # Leakage-free temporal benchmark & JSON model I/O
│   ├── models/autoencoder.py         # PyTorch FraudAutoencoder
│   ├── data/transaction_generator.py # Imbalanced transaction simulator
│   └── domain_extensions/            # Velocity rules, Benford scorer, merchant risk
├── tests/
│   └── test_e2e_fraud_pipeline.py    # Zero-leakage, baseline-lift, round-trip & CLI tests
└── pyproject.toml
```

---

## Testing, Linting & CI Quality Gates

```bash
ruff check src/pipeline/fraud_benchmark.py src/cli/fraud_cli.py tests/test_e2e_fraud_pipeline.py
mypy src/pipeline/fraud_benchmark.py src/cli/fraud_cli.py
PYTHONPATH=. pytest --cov=src/pipeline --cov-report=term-missing tests/
```

---

## Contributing & Security

- Contribution workflow: [CONTRIBUTING.md](CONTRIBUTING.md)
- Vulnerability disclosure: [SECURITY.md](SECURITY.md)
- License: [MIT License](LICENSE)

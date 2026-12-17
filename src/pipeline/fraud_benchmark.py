"""Leakage-free temporal fraud benchmark comparing Z-score rule, Mahalanobis anomaly, and regularized Logistic Regression."""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize

FEATURE_COLS = tuple(f"V{i}" for i in range(1, 11)) + ("Amount",)


@dataclass(frozen=True)
class TemporalSplit:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_end_ts: float
    val_end_ts: float


def generate_temporal_transactions(n_samples: int = 8000, fraud_rate: float = 0.015, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates chronological transaction features (V1..V10, Amount), binary fraud labels, and unix timestamps."""
    rng = np.random.default_rng(seed)
    timestamps = np.cumsum(rng.exponential(scale=12.0, size=n_samples))
    y = (rng.random(n_samples) < fraud_rate).astype(np.int64)
    n_fraud = int(y.sum())
    n_legit = n_samples - n_fraud

    X = np.zeros((n_samples, 11), dtype=np.float64)
    # Legitimate distribution
    X[y == 0, :10] = rng.normal(0.0, 1.0, size=(n_legit, 10))
    X[y == 0, 10] = np.round(rng.exponential(scale=55.0, size=n_legit), 2)
    # Fraudulent distribution with subtle shifted latent signals + elevated amounts
    shift = np.array([1.9, -1.6, 1.4, -1.2, 0.9, -0.8, 0.6, 0.5, -0.4, 0.3])
    X[y == 1, :10] = rng.normal(shift, 1.5, size=(n_fraud, 10))
    X[y == 1, 10] = np.round(rng.exponential(scale=260.0, size=n_fraud) + 40.0, 2)
    return X, y, timestamps


def temporal_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> TemporalSplit:
    """Strictly chronological split guaranteeing max(train_ts) < min(val_ts) < min(test_ts)."""
    order = np.argsort(timestamps, kind="mergesort")
    Xs, ys, ts = X[order], y[order], timestamps[order]
    n = len(Xs)
    i1 = int(n * train_frac)
    i2 = int(n * (train_frac + val_frac))
    return TemporalSplit(
        X_train=Xs[:i1], y_train=ys[:i1],
        X_val=Xs[i1:i2], y_val=ys[i1:i2],
        X_test=Xs[i2:], y_test=ys[i2:],
        train_end_ts=float(ts[i1 - 1]),
        val_end_ts=float(ts[i2 - 1]),
    )


def compute_pr_roc_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Computes exact ROC-AUC, PR-AUC (Average Precision), and Recall at 1% FPR."""
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = int(y_sorted.sum())
    n_neg = len(y_sorted) - n_pos
    if n_pos == 0 or n_neg == 0:
        return {"pr_auc": 0.0, "roc_auc": 0.5, "recall_at_1pct_fpr": 0.0}

    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    tpr = tp / n_pos
    fpr = fp / n_neg
    prec = tp / np.maximum(tp + fp, 1)

    _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    roc_auc = float(_trap(tpr, fpr))
    # Step-wise average precision
    recall_diff = np.diff(np.concatenate([[0.0], tpr]))
    pr_auc = float(np.sum(recall_diff * prec))

    mask_1pct = fpr <= 0.01
    recall_1pct = float(tpr[mask_1pct].max()) if np.any(mask_1pct) else 0.0
    return {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "recall_at_1pct_fpr": round(recall_1pct, 4),
    }


def optimize_cost_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    fn_cost: float = 250.0,
    fp_cost: float = 12.0,
) -> dict[str, float]:
    """Selects alert threshold minimizing expected business cost (FN * fn_cost + FP * fp_cost)."""
    candidates = np.unique(np.quantile(scores, np.linspace(0.5, 0.999, 120)))
    best_thresh = float(candidates[0])
    best_cost = float("inf")
    best_f1 = 0.0
    for thr in candidates:
        preds = (scores >= thr).astype(np.int64)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        cost = fn * fn_cost + fp * fp_cost
        if cost < best_cost:
            best_cost = float(cost)
            best_thresh = float(thr)
            denom = 2 * tp + fp + fn
            best_f1 = (2.0 * tp / denom) if denom > 0 else 0.0
    return {
        "threshold": round(best_thresh, 6),
        "expected_cost_usd": round(best_cost, 2),
        "f1_at_threshold": round(best_f1, 4),
    }


class BalancedLogisticFraudModel:
    """Class-weighted L2 logistic regression trained cleanly on standardized training stats only."""

    def __init__(self, l2_reg: float = 1.0) -> None:
        self.l2_reg = l2_reg
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.threshold: float = 0.5

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> BalancedLogisticFraudModel:
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale = np.where(std > 1e-12, std, 1.0)
        Xs = (X - self.mean) / self.scale

        pos_count = max(1, int(y.sum()))
        neg_count = max(1, len(y) - pos_count)
        sample_w = np.where(y == 1, len(y) / (2.0 * pos_count), len(y) / (2.0 * neg_count))

        n_feat = Xs.shape[1]

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = params[:-1], params[-1]
            logits = Xs @ w + b
            probs = self._sigmoid(logits)
            eps = 1e-12
            bce = -np.mean(sample_w * (y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps)))
            reg = 0.5 * self.l2_reg * float(np.sum(w * w)) / len(y)
            diff = (sample_w * (probs - y)) / len(y)
            grad_w = Xs.T @ diff + (self.l2_reg / len(y)) * w
            grad_b = float(np.sum(diff))
            return float(bce + reg), np.concatenate([grad_w, [grad_b]])

        res = optimize.minimize(loss_and_grad, np.zeros(n_feat + 1), jac=True, method="L-BFGS-B")
        self.weights = res.x[:-1]
        self.bias = float(res.x[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None or self.weights is None:
            raise RuntimeError("Model is not fitted")
        Xs = (X - self.mean) / self.scale
        return self._sigmoid(Xs @ self.weights + self.bias)

    def save_json(self, path: str | pathlib.Path) -> pathlib.Path:
        if self.mean is None or self.scale is None or self.weights is None:
            raise RuntimeError("Cannot save unfitted model")
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "model_type": "BalancedLogisticFraudModel",
                    "version": "1.1.0",
                    "feature_cols": list(FEATURE_COLS),
                    "l2_reg": self.l2_reg,
                    "mean": self.mean.tolist(),
                    "scale": self.scale.tolist(),
                    "weights": self.weights.tolist(),
                    "bias": self.bias,
                    "threshold": self.threshold,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load_json(cls, path: str | pathlib.Path) -> BalancedLogisticFraudModel:
        d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        m = cls(l2_reg=float(d["l2_reg"]))
        m.mean = np.array(d["mean"], dtype=np.float64)
        m.scale = np.array(d["scale"], dtype=np.float64)
        m.weights = np.array(d["weights"], dtype=np.float64)
        m.bias = float(d["bias"])
        m.threshold = float(d["threshold"])
        return m


class MahalanobisAnomalyBaseline:
    """Unsupervised anomaly scorer fitted strictly on legitimate training transactions."""

    def __init__(self) -> None:
        self.mu: np.ndarray | None = None
        self.inv_cov: np.ndarray | None = None

    def fit(self, X_legit: np.ndarray) -> MahalanobisAnomalyBaseline:
        self.mu = X_legit.mean(axis=0)
        cov = np.cov(X_legit, rowvar=False) + 1e-4 * np.eye(X_legit.shape[1])
        self.inv_cov = np.linalg.inv(cov)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.mu is None or self.inv_cov is None:
            raise RuntimeError("Baseline is not fitted")
        diff = X - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", diff, self.inv_cov, diff))


def run_fraud_benchmark(n_samples: int = 8000, seed: int = 42, save_model_path: str | None = None) -> dict[str, Any]:
    X, y, ts = generate_temporal_transactions(n_samples=n_samples, seed=seed)
    split = temporal_train_val_test_split(X, y, ts)

    # Baseline 1: Simple amount Z-score rule
    amt_mu = float(split.X_train[:, 10].mean())
    amt_sd = max(1e-6, float(split.X_train[:, 10].std()))
    rule_test_scores = (split.X_test[:, 10] - amt_mu) / amt_sd
    rule_metrics = compute_pr_roc_metrics(split.y_test, rule_test_scores)

    # Baseline 2: Unsupervised Mahalanobis anomaly detector (fitted on legit train only)
    mahal = MahalanobisAnomalyBaseline().fit(split.X_train[split.y_train == 0])
    mahal_metrics = compute_pr_roc_metrics(split.y_test, mahal.score(split.X_test))

    # Main Model: Balanced L2 Logistic Regression + validation cost-optimal threshold
    clf = BalancedLogisticFraudModel(l2_reg=2.0).fit(split.X_train, split.y_train)
    val_probs = clf.predict_proba(split.X_val)
    opt = optimize_cost_threshold(split.y_val, val_probs)
    clf.threshold = opt["threshold"]

    test_probs = clf.predict_proba(split.X_test)
    clf_metrics = compute_pr_roc_metrics(split.y_test, test_probs)
    test_preds = (test_probs >= clf.threshold).astype(np.int64)
    tp = int(np.sum((test_preds == 1) & (split.y_test == 1)))
    fp = int(np.sum((test_preds == 1) & (split.y_test == 0)))
    fn = int(np.sum((test_preds == 0) & (split.y_test == 1)))
    clf_metrics["test_f1"] = round((2.0 * tp) / max(1, 2 * tp + fp + fn), 4)
    clf_metrics["test_expected_cost_usd"] = round(fn * 250.0 + fp * 12.0, 2)

    if save_model_path:
        clf.save_json(save_model_path)

    return {
        "dataset": {
            "n_samples": n_samples,
            "train_size": len(split.y_train),
            "val_size": len(split.y_val),
            "test_size": len(split.y_test),
            "test_fraud_count": int(split.y_test.sum()),
        },
        "models": {
            "amount_zscore_baseline": rule_metrics,
            "mahalanobis_unsupervised": mahal_metrics,
            "balanced_logistic_model": clf_metrics,
        },
        "validation_threshold_tuning": opt,
    }

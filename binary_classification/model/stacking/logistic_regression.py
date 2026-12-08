"""5-Fold OOF Stacking Logistic Regression implemented from formulas in NumPy."""

from typing import Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold


def build_meta_features(p_svm: np.ndarray, p_rnn: np.ndarray) -> np.ndarray:
    """Build 4D meta-feature matrix Z = [P_svm, P_rnn, |P_svm - P_rnn|, P_svm * P_rnn]."""
    p_s = np.asarray(p_svm, dtype=np.float64)
    p_r = np.asarray(p_rnn, dtype=np.float64)
    return np.column_stack([p_s, p_r, np.abs(p_s - p_r), p_s * p_r])


class FormulaLogisticRegression:
    """Weighted L2-regularized Logistic Regression via Gradient Descent."""

    def __init__(self, l2_reg: float = 1e-2, lr: float = 0.3, steps: int = 2000):
        self.l2_reg = l2_reg
        self.lr = lr
        self.steps = steps
        self.w: np.ndarray = np.zeros(0, dtype=np.float64)
        self.b: float = 0.0

    def fit(self, Z: np.ndarray, y_bot: np.ndarray) -> "FormulaLogisticRegression":
        n, d = Z.shape
        n_pos = max(int(np.sum(y_bot == 1)), 1)
        n_neg = max(int(np.sum(y_bot == 0)), 1)
        sample_w = np.where(y_bot == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))

        w = np.zeros(d, dtype=np.float64)
        b = 0.0

        for step in range(1, self.steps + 1):
            z_lin = np.clip(Z @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z_lin))

            error = sample_w * (p - y_bot)
            dw = (1.0 / n) * (Z.T @ error) + (self.l2_reg * w)
            db = (1.0 / n) * float(np.sum(error))

            step_lr = self.lr / (1.0 + 0.001 * step)
            w -= step_lr * dw
            b -= step_lr * db

        self.w = w
        self.b = float(b)
        return self

    def predict_proba_bot(self, Z: np.ndarray) -> np.ndarray:
        z_lin = np.clip(Z @ self.w + self.b, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z_lin))


def fit_predict_stacking(
    Z_train: np.ndarray,
    y_train_bot: np.ndarray,
    Z_test: np.ndarray,
    seed: int = 42,
    l2_reg: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train 5 fold LogisticRegression models on Z_train and average probabilities on Z_test."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    test_probs_folds = []
    coefs = []

    for tr_idx, _ in skf.split(Z_train, y_train_bot):
        meta = FormulaLogisticRegression(l2_reg=l2_reg)
        meta.fit(Z_train[tr_idx], y_train_bot[tr_idx])
        test_probs_folds.append(meta.predict_proba_bot(Z_test))
        coefs.append(meta.w)

    p_final = np.mean(test_probs_folds, axis=0)
    mean_coef = np.mean(coefs, axis=0)
    return p_final, mean_coef

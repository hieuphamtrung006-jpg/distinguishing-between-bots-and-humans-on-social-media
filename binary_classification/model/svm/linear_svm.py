"""Linear SVM (Hinge Loss + L2 Regularization) and Platt Scaling from formulas."""

from typing import Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold


class FormulaLinearSVM:
    """Linear SVM solved via weighted Subgradient Descent + Platt Scaling.

    Convention for external API: y_bot in {0: Human, 1: Bot}.
    Internally maps y_svm = 2 * y_bot - 1 in {-1, +1}.
    """

    def __init__(
        self,
        lambda_reg: float = 1e-3,
        alpha: float = 0.2,
        svm_steps: int = 1500,
        sig_steps: int = 1500,
        alpha_sig: float = 0.1,
        seed: int = 42,
    ):
        self.lambda_reg = lambda_reg
        self.alpha = alpha
        self.svm_steps = svm_steps
        self.sig_steps = sig_steps
        self.alpha_sig = alpha_sig
        self.seed = seed

        self.W: np.ndarray = np.zeros(0, dtype=np.float64)
        self.b: float = 0.0
        self.a: float = 1.0
        self.c: float = 0.0

    @staticmethod
    def _class_sample_weights(y_bot: np.ndarray) -> np.ndarray:
        n = len(y_bot)
        n_pos = max(int(np.sum(y_bot == 1)), 1)
        n_neg = max(int(np.sum(y_bot == 0)), 1)
        w_pos = n / (2.0 * n_pos)
        w_neg = n / (2.0 * n_neg)
        return np.where(y_bot == 1, w_pos, w_neg)

    def _fit_hyperplane(
        self, X: np.ndarray, y_bot: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Phase 1: Hinge Loss + L2 Regularization via Polyak-averaged Subgradient Descent."""
        n, d = X.shape
        y_svm = (2.0 * y_bot) - 1.0  # {0, 1} -> {-1, +1}
        sample_w = self._class_sample_weights(y_bot)

        W = np.zeros(d, dtype=np.float64)
        b = 0.0

        # Polyak-Ruppert averaging over the final 30% of steps stabilizes non-smooth hinge loss
        avg_start = int(0.7 * self.svm_steps)
        W_acc = np.zeros(d, dtype=np.float64)
        b_acc = 0.0
        acc_count = 0

        for step in range(1, self.svm_steps + 1):
            Y = X @ W + b
            margins = 1.0 - (y_svm * Y)
            mask = (margins > 0.0).astype(np.float64)

            coeff = sample_w * mask * y_svm
            dW = -(1.0 / n) * (X.T @ coeff) + (self.lambda_reg * W)
            db = -(1.0 / n) * float(np.sum(coeff))

            lr = self.alpha / (1.0 + 0.003 * step)
            W -= lr * dW
            b -= lr * db

            if step >= avg_start:
                W_acc += W
                b_acc += b
                acc_count += 1

        if acc_count > 0:
            W = W_acc / acc_count
            b = b_acc / acc_count
        return W, float(b)

    def _fit_platt_scaling(
        self, Y_cal: np.ndarray, y_cal_bot: np.ndarray
    ) -> Tuple[float, float]:
        """Phase 2: Fit Sigmoid p = 1 / (1 + exp(-(a * Y + c))) via BCE Gradient Descent."""
        n = len(Y_cal)
        sample_w = self._class_sample_weights(y_cal_bot)
        a = 1.0
        c = 0.0

        for step in range(1, self.sig_steps + 1):
            z = np.clip((a * Y_cal) + c, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))

            error = sample_w * (p - y_cal_bot)
            da = (1.0 / n) * float(np.sum(error * Y_cal)) + 1e-4 * a
            dc = (1.0 / n) * float(np.sum(error))

            lr = self.alpha_sig / (1.0 + 0.001 * step)
            a -= lr * da
            c -= lr * dc

        return float(a), float(c)

    def fit(self, X_train: np.ndarray, y_train_bot: np.ndarray) -> "FormulaLinearSVM":
        """Fit hyperplane on X_train and calibrate (a, c) via internal 5-fold OOF."""
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)
        oof_scores = np.zeros(len(X_train), dtype=np.float64)

        for tr_idx, cal_idx in skf.split(X_train, y_train_bot):
            W_f, b_f = self._fit_hyperplane(X_train[tr_idx], y_train_bot[tr_idx])
            oof_scores[cal_idx] = X_train[cal_idx] @ W_f + b_f

        self.W, self.b = self._fit_hyperplane(X_train, y_train_bot)
        self.a, self.c = self._fit_platt_scaling(oof_scores, y_train_bot)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W + self.b

    def predict_proba_bot(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated probability P(Bot) in (0, 1)."""
        Y_test = self.decision_function(X)
        z = np.clip((self.a * Y_test) + self.c, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_bot(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba_bot(X) >= threshold).astype(int)

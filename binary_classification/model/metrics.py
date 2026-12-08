"""Evaluation metrics implemented from mathematical formulas using NumPy."""

from typing import Dict, List, Tuple

import numpy as np


def compute_confusion_counts(
    y_true_bot: np.ndarray, y_pred_bot: np.ndarray
) -> Tuple[int, int, int, int]:
    """Return (TP, FP, FN, TN) with positive class = Bot (1)."""
    y_t = y_true_bot.astype(int)
    y_p = y_pred_bot.astype(int)
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    return tp, fp, fn, tn


def compute_roc_auc(y_true_bot: np.ndarray, y_prob_bot: np.ndarray) -> float:
    """Compute ROC-AUC via trapezoidal integration over sorted probability scores."""
    y_t = y_true_bot.astype(int)
    scores = y_prob_bot.astype(float)

    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Sort descending by predicted score; group ties cleanly via cumulative sums
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_t[order]
    s_sorted = scores[order]

    distinct_mask = np.r_[np.diff(s_sorted) != 0, True]
    tps = np.cumsum(y_sorted)[distinct_mask]
    fps = np.cumsum(1 - y_sorted)[distinct_mask]

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))


def eval_binary_metrics(
    y_true_bot: np.ndarray, y_prob_bot: np.ndarray, threshold: float = 0.5
) -> Dict[str, object]:
    """Compute Accuracy, Precision/Recall/F1 (Bot), Macro-F1, ROC-AUC, and confusion matrix.

    Convention: 1 = Bot (positive), 0 = Human (negative).
    """
    y_t = np.asarray(y_true_bot, dtype=int)
    probs = np.asarray(y_prob_bot, dtype=float)
    y_p = (probs >= threshold).astype(int)

    tp, fp, fn, tn = compute_confusion_counts(y_t, y_p)
    total = tp + fp + fn + tn

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision_bot = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_bot = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_bot = (
        2.0 * precision_bot * recall_bot / (precision_bot + recall_bot)
        if (precision_bot + recall_bot) > 0
        else 0.0
    )

    # Human class (0) F1 for Macro-F1
    precision_human = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    recall_human = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_human = (
        2.0 * precision_human * recall_human / (precision_human + recall_human)
        if (precision_human + recall_human) > 0
        else 0.0
    )
    macro_f1 = 0.5 * (f1_bot + f1_human)
    roc_auc = compute_roc_auc(y_t, probs)

    return {
        "accuracy": float(accuracy),
        "precision_bot": float(precision_bot),
        "recall_bot": float(recall_bot),
        "f1_bot": float(f1_bot),
        "macro_f1": float(macro_f1),
        "roc_auc": float(roc_auc),
        "confusion_matrix": {"tp_bot": tp, "fp_bot": fp, "fn_bot": fn, "tn_human": tn},
    }


def aggregate_seed_metrics(runs: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    """Aggregate mean and sample std (ddof=1) over multiple seed runs."""
    keys = ["accuracy", "precision_bot", "recall_bot", "f1_bot", "macro_f1", "roc_auc"]
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in runs], dtype=float)
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[k] = {"mean": mean_v, "std": std_v}
    return summary

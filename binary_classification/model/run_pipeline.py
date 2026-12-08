"""End-to-end training and evaluation pipeline for botsim24 and owner (CPU-only).

Runs:
1. Tabular feature extraction & leakage-free preprocessing (18 features + 11 missing flags)
2. Frozen RoBERTa-base sequence extraction & pre-padding (L x 771)
3. 5-Fold OOF training on Train for:
   - Formula-based Linear SVM + Platt Scaling (NumPy)
   - Formula-based Many-to-One RNN (PyTorch tensor equations, CPU)
   - Formula-based Stacking Logistic Regression on Z = [P_svm, P_rnn, |P_svm - P_rnn|, P_svm * P_rnn]
4. Multi-seed evaluation (seeds 42..46) exported to binary_classification/exports/
"""

import hashlib
from pathlib import Path
from uuid import uuid4
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
from sklearn.model_selection import StratifiedKFold

MODEL_ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(MODEL_ROOT)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model.data_loader import (
    fit_tabular_preprocessor,
    load_raw_dataset,
    select_feature_columns,
    split_dataset,
    transform_tabular_split,
)
from model.metrics import aggregate_seed_metrics, eval_binary_metrics
from model.rnn.rnn_model import predict_rnn_probs, train_rnn_model
from model.rnn.sequence_extractor import extract_or_load_sequences
from model.stacking.logistic_regression import build_meta_features, fit_predict_stacking
from model.svm.linear_svm import FormulaLinearSVM


def _select_and_fit_svm(
    X_tr: np.ndarray,
    y_tr_bot: np.ndarray,
    X_val: np.ndarray,
    y_val_bot: np.ndarray,
    lambda_grid: List[float],
    seed: int,
) -> FormulaLinearSVM:
    best_model = None
    best_score = -1.0
    for lam in lambda_grid:
        svm = FormulaLinearSVM(lambda_reg=lam, seed=seed)
        svm.fit(X_tr, y_tr_bot)
        val_probs = svm.predict_proba_bot(X_val)
        metrics = eval_binary_metrics(y_val_bot, val_probs)
        score = float(metrics["f1_bot"]) + 0.05 * float(metrics["roc_auc"])
        if score > best_score:
            best_score = score
            best_model = svm
    assert best_model is not None
    return best_model


def run_single_dataset(
    dataset_name: str,
    dataset_dir: str,
    exports_dir: str,
    seeds: List[int],
    feature_groups: List[str],
    lambda_grid: List[float],
    max_len: int = 64,
    rnn_epochs: int = 25,
    roberta_batch_size: int = 64,
) -> Dict[str, Any]:
    """Run full SVM + RNN + Stacking pipeline on a single dataset across multiple seeds."""
    ds_export_dir = os.path.join(exports_dir, dataset_name)
    os.makedirs(ds_export_dir, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"[Dataset: {dataset_name}] Loading from {dataset_dir}")
    source_hashes = {}
    for name in ("Users.csv", "user_post_comment.json", "report.json"):
        path = Path(dataset_dir) / name
        if path.exists():
            with path.open("rb") as source:
                source_hashes[name] = hashlib.file_digest(source, "sha256").hexdigest()
    raw_df, activity_data = load_raw_dataset(dataset_dir)
    raw_csv_path = os.path.join(ds_export_dir, "dataset_18_features_raw.csv")
    raw_df.to_csv(raw_csv_path, index=False, encoding="utf-8-sig")

    label_counts = raw_df["label"].value_counts().to_dict()
    print(
        f"[{dataset_name}] Valid users: {len(raw_df)} | Labels (0=Bot, 1=Human): {label_counts}"
    )

    user_ids = raw_df["user_id"].astype(str).tolist()
    if len(user_ids) != len(set(user_ids)):
        raise ValueError(f"Duplicate user_id in {dataset_name}")
    seq_cache_path = os.path.join(ds_export_dir, f"roberta_sequences_L{max_len}.pt")
    seq_bundle = extract_or_load_sequences(
        source_hash=source_hashes["user_post_comment.json"],
        user_ids=user_ids,
        activity_data=activity_data,
        cache_path=seq_cache_path,
        max_len=max_len,
        batch_size=roberta_batch_size,
    )
    uid_to_idx: Dict[str, int] = seq_bundle["uid_to_idx"]
    X_seq_all = seq_bundle["X_seq"]
    mask_all = seq_bundle["mask"]

    group_runs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        g: {"svm": [], "rnn": [], "stacking": [], "meta_coefs": []}
        for g in feature_groups
    }

    for seed in seeds:
        t0 = time.time()
        train_raw, val_raw, test_raw = split_dataset(raw_df, seed=seed)

        y_train_bot = (train_raw["label"].to_numpy() == 0).astype(int)
        y_val_bot = (val_raw["label"].to_numpy() == 0).astype(int)
        y_test_bot = (test_raw["label"].to_numpy() == 0).astype(int)

        tr_seq_idx = [uid_to_idx[u] for u in train_raw["user_id"].astype(str)]
        va_seq_idx = [uid_to_idx[u] for u in val_raw["user_id"].astype(str)]
        te_seq_idx = [uid_to_idx[u] for u in test_raw["user_id"].astype(str)]

        X_seq_tr, mask_tr = X_seq_all[tr_seq_idx], mask_all[tr_seq_idx]
        X_seq_va, mask_va = X_seq_all[va_seq_idx], mask_all[va_seq_idx]
        X_seq_te, mask_te = X_seq_all[te_seq_idx], mask_all[te_seq_idx]

        # 5-Fold Stratified OOF split shared across RNN and SVM
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(skf.split(train_raw, y_train_bot))

        # 1) Train RNN once per fold (sequence features do not depend on tabular group)
        p_rnn_oof = np.zeros(len(train_raw), dtype=np.float64)
        p_rnn_test_folds = []
        for fold_id, (tr_f_idx, oof_f_idx) in enumerate(folds):
            rnn_model = train_rnn_model(
                X_seq_tr[tr_f_idx],
                mask_tr[tr_f_idx],
                y_train_bot[tr_f_idx],
                X_seq_va,
                mask_va,
                y_val_bot,
                seed=seed * 10 + fold_id,
                epochs=rnn_epochs,
            )
            p_rnn_oof[oof_f_idx] = predict_rnn_probs(
                rnn_model, X_seq_tr[oof_f_idx], mask_tr[oof_f_idx]
            )
            p_rnn_test_folds.append(predict_rnn_probs(rnn_model, X_seq_te, mask_te))

        p_rnn_test = np.mean(p_rnn_test_folds, axis=0)
        rnn_metrics = eval_binary_metrics(y_test_bot, p_rnn_test)

        # 2) Train SVM + Stacking Logistic Regression per feature group
        for group_name in feature_groups:
            p_svm_oof = np.zeros(len(train_raw), dtype=np.float64)
            p_svm_test_folds = []

            for fold_id, (tr_f_idx, oof_f_idx) in enumerate(folds):
                tr_fold_df = train_raw.iloc[tr_f_idx].reset_index(drop=True)
                oof_fold_df = train_raw.iloc[oof_f_idx].reset_index(drop=True)

                prep = fit_tabular_preprocessor(tr_fold_df)
                tr_f_scaled = transform_tabular_split(tr_fold_df, prep)
                oof_f_scaled = transform_tabular_split(oof_fold_df, prep)
                val_scaled = transform_tabular_split(val_raw, prep)
                test_scaled = transform_tabular_split(test_raw, prep)

                feat_cols = select_feature_columns(list(tr_f_scaled.columns), group_name)
                X_tr_f = tr_f_scaled[feat_cols].to_numpy(dtype=np.float64)
                X_oof_f = oof_f_scaled[feat_cols].to_numpy(dtype=np.float64)
                X_val_f = val_scaled[feat_cols].to_numpy(dtype=np.float64)
                X_test_f = test_scaled[feat_cols].to_numpy(dtype=np.float64)

                svm_model = _select_and_fit_svm(
                    X_tr_f,
                    y_train_bot[tr_f_idx],
                    X_val_f,
                    y_val_bot,
                    lambda_grid=lambda_grid,
                    seed=seed * 10 + fold_id,
                )
                p_svm_oof[oof_f_idx] = svm_model.predict_proba_bot(X_oof_f)
                p_svm_test_folds.append(svm_model.predict_proba_bot(X_test_f))

            p_svm_test = np.mean(p_svm_test_folds, axis=0)
            svm_metrics = eval_binary_metrics(y_test_bot, p_svm_test)

            # Meta-features Z = [P_svm, P_rnn, |P_svm - P_rnn|, P_svm * P_rnn]
            Z_train = build_meta_features(p_svm_oof, p_rnn_oof)
            Z_test = build_meta_features(p_svm_test, p_rnn_test)
            p_final_test, mean_coef = fit_predict_stacking(
                Z_train, y_train_bot, Z_test, seed=seed
            )
            stack_metrics = eval_binary_metrics(y_test_bot, p_final_test)

            group_runs[group_name]["svm"].append(svm_metrics)
            group_runs[group_name]["rnn"].append(rnn_metrics)
            group_runs[group_name]["stacking"].append(stack_metrics)
            group_runs[group_name]["meta_coefs"].append(mean_coef.tolist())

        elapsed = time.time() - t0
        g0 = feature_groups[0]
        s_m = group_runs[g0]["svm"][-1]
        r_m = group_runs[g0]["rnn"][-1]
        st_m = group_runs[g0]["stacking"][-1]
        print(
            f"[{dataset_name} | Seed {seed} | {elapsed:.1f}s | {g0}] "
            f"SVM F1={s_m['f1_bot']:.4f} | RNN F1={r_m['f1_bot']:.4f} | "
            f"Stacking F1={st_m['f1_bot']:.4f} (Acc={st_m['accuracy']:.4f}, AUC={st_m['roc_auc']:.4f})"
        )

    summary: Dict[str, Any] = {}
    for g in feature_groups:
        summary[g] = {
            "svm": aggregate_seed_metrics(group_runs[g]["svm"]),
            "rnn": aggregate_seed_metrics(group_runs[g]["rnn"]),
            "stacking": aggregate_seed_metrics(group_runs[g]["stacking"]),
            "mean_meta_coef": np.mean(group_runs[g]["meta_coefs"], axis=0).tolist(),
        }

    result_payload = {
        "dataset": dataset_name,
        "source_sha256": source_hashes,
        "config": {"max_len": max_len, "rnn_epochs": rnn_epochs, "lambda_grid": lambda_grid,
                   "encoder": "roberta-base", "threshold": 0.5, "folds": 5},
        "macro_f1_difference_by_seed": {
            group: {base: {
                seed: run["macro_f1"] - baseline["macro_f1"]
                for seed, run, baseline in zip(seeds, runs["stacking"], runs[base])
            } for base in ("svm", "rnn")}
            for group, runs in group_runs.items()
        },
        "num_users": int(len(raw_df)),
        "label_counts_0bot_1human": {str(k): int(v) for k, v in label_counts.items()},
        "seeds": seeds,
        "feature_groups": feature_groups,
        "summary": summary,
        "runs": group_runs,
    }

    out_json = os.path.join(exports_dir, f"{dataset_name}_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)
    print(f"[{dataset_name}] Saved detailed JSON results to: {out_json}")
    return result_payload


def _fmt_metric(m: Dict[str, float]) -> str:
    return f"{m['mean']:.4f} ± {m['std']:.4f}"


def write_markdown_report(
    all_results: Dict[str, Dict[str, Any]], out_md_path: str
) -> None:
    """Write formatted Markdown comparison table to exports/final_results.md."""
    lines = [
        "# Kết Quả Thực Nghiệm: Formula SVM, Formula RNN & Stacking Logistic Regression",
        "",
        "Các mô hình được cài đặt theo công thức toán học (chạy thuần CPU, không CUDA):",
        "- **SVM:** Linear SVM (Hinge Loss + L2 + Subgradient Descent) + Platt Scaling (5-fold OOF nội bộ).",
        "- **RNN:** RoBERTa-base (đóng băng) + One-hot (3) + Projection/LayerNorm/GELU/Masking + Many-to-One Tanh RNN + Dropout + Sigmoid.",
        "- **Stacking:** 5-Fold OOF Logistic Regression với `Z = [P_svm, P_rnn, |P_svm - P_rnn|, P_svm * P_rnn]`.",
        "- **Nhãn mục tiêu đánh giá:** Lớp dương tính = **Bot** (`Precision (Bot)`, `Recall (Bot)`, `F1 (Bot)`), cùng `Accuracy`, `Macro-F1`, `ROC-AUC`.",
        "",
    ]

    for ds_name, res in all_results.items():
        lines.append(
            f"## Bộ dữ liệu: `{ds_name}` (N = {res['num_users']}, seeds = {res['seeds']})"
        )
        lines.append("")
        for group_name in res["feature_groups"]:
            g_sum = res["summary"][group_name]
            lines.append(f"### Nhóm đặc trưng SVM: `{group_name}`")
            lines.append("")
            lines.append(
                "| Mô hình | Accuracy | Precision (Bot) | Recall (Bot) | F1 (Bot) | Macro-F1 | ROC-AUC |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for model_key, label in (
                ("svm", "Formula Linear SVM"),
                ("rnn", "Formula RNN (RoBERTa)"),
                ("stacking", "**Stacking (SVM + RNN -> LogReg)**"),
            ):
                m = g_sum[model_key]
                lines.append(
                    f"| {label} | {_fmt_metric(m['accuracy'])} | {_fmt_metric(m['precision_bot'])} | "
                    f"{_fmt_metric(m['recall_bot'])} | {_fmt_metric(m['f1_bot'])} | "
                    f"{_fmt_metric(m['macro_f1'])} | {_fmt_metric(m['roc_auc'])} |"
                )
            coefs = [round(c, 4) for c in g_sum["mean_meta_coef"]]
            lines.append("")
            lines.append(
                f"*Trọng số trung bình meta `LogisticRegression` `[P_svm, P_rnn, |P_svm - P_rnn|, P_svm * P_rnn]`*: `{coefs}`"
            )
            lines.append("")

    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[Export] Saved Markdown report to: {out_md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run formula-based SVM + RNN + Stacking pipeline on botsim24 and owner."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["botsim24", "owner"],
        choices=["botsim24", "owner"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument(
        "--feature-groups",
        nargs="+",
        default=["full_18", "behavioral_only"],
        choices=["full_18", "no_engagement", "behavioral_only"],
    )
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--rnn-epochs", type=int, default=25)
    parser.add_argument("--roberta-batch-size", type=int, default=64)
    args = parser.parse_args()

    dataset_root = os.path.join(BASE_DIR, "dataset")
    exports_dir = os.path.join(BASE_DIR, "exports", uuid4().hex)
    print(f"Run directory: {exports_dir}", flush=True)
    all_results = {}
    os.makedirs(exports_dir, exist_ok=True)

    lambda_grid = [1e-4, 1e-3, 1e-2, 1e-1]

    for ds_name in args.datasets:
        ds_dir = os.path.join(dataset_root, ds_name)
        all_results[ds_name] = run_single_dataset(
            dataset_name=ds_name,
            dataset_dir=ds_dir,
            exports_dir=exports_dir,
            seeds=args.seeds,
            feature_groups=args.feature_groups,
            lambda_grid=lambda_grid,
            max_len=args.max_len,
            rnn_epochs=args.rnn_epochs,
            roberta_batch_size=args.roberta_batch_size,
        )

    combined_json = os.path.join(exports_dir, "final_results.json")
    with open(combined_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"[Export] Saved combined JSON results to: {combined_json}")

    report_md = os.path.join(exports_dir, "final_results.md")
    write_markdown_report(all_results, report_md)


if __name__ == "__main__":
    main()

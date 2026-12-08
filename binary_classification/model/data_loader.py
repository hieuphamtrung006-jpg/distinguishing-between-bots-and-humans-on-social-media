"""Dataset loading and leakage-free feature preprocessing for botsim24 and owner."""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer

BOUNDED_EXCLUDE_COLS = {
    "comment_1_ratio",
    "comment_2_ratio",
    "upvote_ratio_mean",
    "upvote_ratio_std",
    "burstiness",
}

ZERO_IMPUTE_COLS = ["dt_std", "score_std", "upvote_ratio_std", "circadian_entropy"]
MEDIAN_IMPUTE_COLS = [
    "dt_mean",
    "dt_median",
    "dt_min",
    "dt_max",
    "score_mean",
    "upvote_ratio_mean",
    "burstiness",
]

FEATURE_GROUPS = {
    "full_18": [],
    "no_engagement": ["score_", "upvote_ratio_"],
    "behavioral_only": ["score_", "upvote_ratio_", "description_len"],
}

EPOCH_UTC = pd.Timestamp("1970-01-01", tz="UTC")


def assign_labels(
    users: pd.DataFrame,
    report_path: Optional[str] = None,
    botsim_bot_count: int = 1000,
) -> pd.DataFrame:
    """Assign standardized labels: 0 = Bot, 1 = Human/User.

    Must be called BEFORE any filtering or sorting of Users.csv because the owner
    dataset encodes labels by row order using counts_by_label.User in report.json.
    """
    df = users.copy()
    if "label" in df.columns:
        df["label"] = df["label"].astype(int)
        return df

    if report_path and os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        user_count = int(report["counts_by_label"]["User"])
        df["label"] = 0
        df.loc[df.index[:user_count], "label"] = 1
        return df

    df["label"] = 1
    if "character_setting" in df.columns and df["character_setting"].notna().any():
        df.loc[df["character_setting"].notna(), "label"] = 0
    elif len(df) >= botsim_bot_count > 0:
        df.loc[df.index[-botsim_bot_count:], "label"] = 0
    return df


def _extract_temporal_and_circadian(
    posts: List[Dict[str, Any]],
    all_activities: List[Dict[str, Any]],
) -> Tuple[float, ...]:
    """Compute inter-arrival times (dt), burstiness, and 24h circadian entropy.

    Uses post timestamps when at least 2 posts exist; otherwise falls back to
    all activity timestamps (posts + comments) so comment-heavy users (owner)
    still retain temporal dynamics.
    """
    post_times = [p.get("created_utc") for p in posts if p.get("created_utc")]
    if len(post_times) >= 2:
        raw_times = post_times
    else:
        raw_times = [a.get("created_utc") for a in all_activities if a.get("created_utc")]

    if not raw_times:
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

    dates = (
        pd.Series(pd.to_datetime(raw_times, errors="coerce", utc=True))
        .dropna()
        .sort_values()
    )
    if dates.empty:
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

    timestamps_sec = (dates - EPOCH_UTC).dt.total_seconds().to_numpy()
    dt = np.diff(timestamps_sec)

    if len(dt) > 0:
        dt_mean = float(np.mean(dt))
        dt_median = float(np.median(dt))
        dt_min = float(np.min(dt))
        dt_max = float(np.max(dt))
    else:
        dt_mean = dt_median = dt_min = dt_max = np.nan

    dt_std = float(np.std(dt, ddof=1)) if len(dt) > 1 else np.nan

    if len(dt) > 1:
        denom = dt_std + dt_mean
        burstiness = float((dt_std - dt_mean) / denom) if denom > 0 else -1.0
    else:
        burstiness = np.nan

    hours = dates.dt.hour.to_numpy()
    counts = np.bincount(hours, minlength=24)
    probs = counts[counts > 0] / len(hours)
    circadian_entropy = float(-np.sum(probs * np.log(probs)))

    return (
        dt_mean,
        dt_std,
        dt_median,
        dt_min,
        dt_max,
        burstiness,
        circadian_entropy,
    )


def extract_user_features(
    valid_users: pd.DataFrame, activity_data: Dict[str, Any]
) -> pd.DataFrame:
    """Extract 18 behavioral/temporal/engagement features + 11 missing indicators."""
    records: List[Dict[str, Any]] = []

    for _, user in valid_users.iterrows():
        uid = str(user["user_id"])
        info = activity_data.get(uid, {})

        posts = info.get("posts") or []
        comments1 = info.get("comment_1") or []
        comments2 = info.get("comment_2") or []
        all_activities = posts + comments1 + comments2

        submission_num = float(user.get("submission_num") or 0)
        comment_num = float(user.get("comment_num") or 0)
        c1 = float(user.get("comment_num_1") or 0)
        c2 = float(user.get("comment_num_2") or 0)

        comment_1_ratio = c1 / (comment_num + 1.0)
        comment_2_ratio = c2 / (comment_num + 1.0)
        sub_to_com_ratio = submission_num / (comment_num + 1.0)

        desc = user.get("description")
        description_len = len(str(desc)) if pd.notna(desc) else 0

        (
            dt_mean,
            dt_std,
            dt_median,
            dt_min,
            dt_max,
            burstiness,
            circadian_entropy,
        ) = _extract_temporal_and_circadian(posts, all_activities)

        scores = [p.get("score") for p in posts if p.get("score") is not None]
        upvotes = [p.get("upvote_ratio") for p in posts if p.get("upvote_ratio") is not None]

        score_mean = float(np.mean(scores)) if scores else np.nan
        score_std = float(np.std(scores, ddof=1)) if len(scores) > 1 else np.nan
        upvote_ratio_mean = float(np.mean(upvotes)) if upvotes else np.nan
        upvote_ratio_std = float(np.std(upvotes, ddof=1)) if len(upvotes) > 1 else np.nan

        subs = {item["subreddit"] for item in all_activities if item.get("subreddit")}

        records.append(
            {
                "user_id": uid,
                "label": int(user["label"]),
                "submission_num": submission_num,
                "comment_num": comment_num,
                "comment_1_ratio": comment_1_ratio,
                "comment_2_ratio": comment_2_ratio,
                "sub_to_com_ratio": sub_to_com_ratio,
                "description_len": description_len,
                "dt_mean": dt_mean,
                "dt_std": dt_std,
                "dt_median": dt_median,
                "dt_min": dt_min,
                "dt_max": dt_max,
                "burstiness": burstiness,
                "circadian_entropy": circadian_entropy,
                "score_mean": score_mean,
                "score_std": score_std,
                "upvote_ratio_mean": upvote_ratio_mean,
                "upvote_ratio_std": upvote_ratio_std,
                "unique_subreddit_num": len(subs),
            }
        )

    df = pd.DataFrame(records)
    indicator_cols = ZERO_IMPUTE_COLS + MEDIAN_IMPUTE_COLS
    missing_ind = df[indicator_cols].isna().astype(int)
    missing_ind.columns = [f"{col}_missing" for col in indicator_cols]
    return pd.concat([df, missing_ind], axis=1)


def load_raw_dataset(dataset_dir: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load Users.csv, user_post_comment.json, and optional report.json for a dataset."""
    users_path = os.path.join(dataset_dir, "Users.csv")
    posts_path = os.path.join(dataset_dir, "user_post_comment.json")
    report_path = os.path.join(dataset_dir, "report.json")

    users = pd.read_csv(users_path)
    users = assign_labels(users, report_path=report_path)

    with open(posts_path, "r", encoding="utf-8") as f:
        activity_data = json.load(f)

    valid_users = users[users["user_id"].astype(str).isin(set(activity_data.keys()))].copy()
    raw_df = extract_user_features(valid_users, activity_data)
    return raw_df, activity_data


def split_dataset(
    df: pd.DataFrame, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70% Train / 20% Validation / 10% Test split."""
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=1.0 / 3.0, stratify=temp_df["label"], random_state=seed
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def fit_tabular_preprocessor(train_df: pd.DataFrame) -> Dict[str, Any]:
    """Fit imputation, Yeo-Johnson, and standardization statistics strictly on Train."""
    tr = train_df.copy()
    tr[ZERO_IMPUTE_COLS] = tr[ZERO_IMPUTE_COLS].fillna(0.0)

    train_medians: Dict[str, float] = {}
    for col in MEDIAN_IMPUTE_COLS:
        med = float(tr[col].median())
        fill_val = 0.0 if pd.isna(med) else med
        train_medians[col] = fill_val
        tr[col] = tr[col].fillna(fill_val)

    num_cols = [
        c
        for c in tr.columns
        if c not in ("user_id", "label") and not c.endswith("_missing")
    ]
    yeo_cols = [
        col
        for col in num_cols
        if col not in BOUNDED_EXCLUDE_COLS
        and float(tr[col].std(ddof=0)) > 1e-8
        and abs(float(stats.skew(tr[col].dropna()))) > 1.0
    ]

    power_transformer = None
    if yeo_cols:
        power_transformer = PowerTransformer(method="yeo-johnson", standardize=True)
        tr[yeo_cols] = power_transformer.fit_transform(tr[yeo_cols])

    # Manual standardization formula: z = (x - mean) / std
    means = tr[num_cols].mean(axis=0).to_numpy(dtype=np.float64)
    stds = tr[num_cols].std(axis=0, ddof=0).to_numpy(dtype=np.float64)
    stds = np.where(stds < 1e-8, 1.0, stds)

    return {
        "train_medians": train_medians,
        "yeo_cols": yeo_cols,
        "num_cols": num_cols,
        "power_transformer": power_transformer,
        "means": means,
        "stds": stds,
    }


def transform_tabular_split(df: pd.DataFrame, artifacts: Dict[str, Any]) -> pd.DataFrame:
    """Apply pre-fitted imputation, Yeo-Johnson, and z-score standardization."""
    out = df.copy()
    out[ZERO_IMPUTE_COLS] = out[ZERO_IMPUTE_COLS].fillna(0.0)
    for col, fill_val in artifacts["train_medians"].items():
        out[col] = out[col].fillna(fill_val)

    yeo_cols = artifacts["yeo_cols"]
    if yeo_cols and artifacts["power_transformer"] is not None:
        out[yeo_cols] = artifacts["power_transformer"].transform(out[yeo_cols])

    num_cols = artifacts["num_cols"]
    vals = out[num_cols].to_numpy(dtype=np.float64)
    out[num_cols] = (vals - artifacts["means"]) / artifacts["stds"]
    return out


def select_feature_columns(columns: List[str], feature_group: str = "full_18") -> List[str]:
    """Filter columns by feature ablation group."""
    drop_prefixes = FEATURE_GROUPS[feature_group]
    return [
        c
        for c in columns
        if c not in ("user_id", "label") and not any(c.startswith(p) for p in drop_prefixes)
    ]

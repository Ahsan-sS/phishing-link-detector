import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline

from src.models import get_models
from src.preprocessor import build_preprocessor
from src.url_features import extract_url_features


def make_demo_dataset(n_samples: int = 2500, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic imbalanced URL phishing dataset with timestamps."""
    rng = np.random.default_rng(random_state)
    urls, labels = [], []
    legit_domains = ["google.com", "github.com", "iitp.ac.in", "wikipedia.org", "python.org", "kaggle.com"]
    phish_tlds = ["xyz", "top", "ru", "tk", "info"]
    phish_kws = ["login", "verify", "secure", "update-account", "bank-signin"]

    for _ in range(n_samples):
        is_phish = int(rng.random() < 0.05)
        if is_phish:
            kw = rng.choice(phish_kws)
            tld = rng.choice(phish_tlds)
            if rng.random() < 0.25:
                url = f"http://192.168.{rng.integers(1, 254)}.{rng.integers(1, 254)}/{kw}/auth"
            else:
                url = f"http://{kw}-paypal.{rng.integers(10, 999)}.{tld}/auth?id={rng.integers(1000, 9999)}"
        else:
            dom = rng.choice(legit_domains)
            url = f"https://www.{dom}/docs/page-{rng.integers(1, 50)}"
        urls.append(url)
        labels.append(is_phish)

    df = extract_url_features(urls)
    df["timestamp"] = pd.date_range("2026-01-01", periods=n_samples, freq="5min")
    df["is_fraud"] = labels
    return df


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray, beta: float = 2.0) -> float:
    """Pick the OOF probability threshold maximizing F-beta (beta=2 favors recall)."""
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    b2 = beta ** 2
    denom = np.maximum((b2 * precision[:-1]) + recall[:-1], 1e-12)
    f_beta = (1 + b2) * (precision[:-1] * recall[:-1]) / denom
    return float(thresholds[np.argmax(f_beta)])


def run_benchmark(
    df: pd.DataFrame,
    target_col: str,
    url_col: str | None = None,
    time_col: str | None = None,
    drop_cols: list[str] | None = None,
    beta: float = 2.0,
    n_splits: int = 5,
    output_dir: str | Path | None = "outputs",
) -> pd.DataFrame:
    df = df.copy()
    if url_col and url_col in df.columns:
        url_feats = extract_url_features(df[url_col])
        df = pd.concat([df.drop(columns=[url_col]).reset_index(drop=True), url_feats], axis=1)

    drop_set = set(drop_cols or [])
    if time_col:
        df = df.sort_values(time_col).reset_index(drop=True)
        drop_set.add(time_col)

    feature_cols = [c for c in df.columns if c != target_col and c not in drop_set]
    X = df[feature_cols]
    y = df[target_col].astype(int)

    if time_col:
        split_idx = int(len(df) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        cv = TimeSeriesSplit(n_splits=n_splits)
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    num_cols = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = X_train.select_dtypes(include=["object", "category", "string"]).columns.tolist()

    neg_pos_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    models = get_models(neg_pos_ratio=neg_pos_ratio)

    rows = []
    best_score = -1.0
    best_artifact = None

    for name, clf in models.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols)),
            ("clf", clf),
        ])

        t0 = time.perf_counter()
        oof_probs_list, oof_y_list = [], []
        for train_idx, val_idx in cv.split(X_train, y_train):
            pipe.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            oof_probs_list.append(pipe.predict_proba(X_train.iloc[val_idx])[:, 1])
            oof_y_list.append(y_train.iloc[val_idx].to_numpy())

        oof_probs = np.concatenate(oof_probs_list)
        oof_y = np.concatenate(oof_y_list)
        best_thresh = find_best_threshold(oof_y, oof_probs, beta=beta)

        pipe.fit(X_train, y_train)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= best_thresh).astype(int)
        elapsed = time.perf_counter() - t0

        oof_pr_auc = float(average_precision_score(oof_y, oof_probs))
        rows.append({
            "model": name,
            "oof_pr_auc": round(oof_pr_auc, 4),
            "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
            "threshold": round(best_thresh, 4),
            "test_f_beta": round(float(fbeta_score(y_test, test_preds, beta=beta, zero_division=0)), 4),
            "test_precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
            "time_sec": round(elapsed, 2),
        })

        if oof_pr_auc > best_score:
            best_score = oof_pr_auc
            best_artifact = {"model": pipe, "threshold": best_thresh, "name": name, "features": feature_cols}

    results_df = pd.DataFrame(rows).sort_values("oof_pr_auc", ascending=False).reset_index(drop=True)

    if output_dir is not None and best_artifact is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_artifact, out_path / "best_model.joblib")
        payload = {
            "split_mode": "chronological" if time_col else "stratified",
            "beta": beta,
            "positive_rate": round(float(y.mean()), 4),
            "n_rows": int(len(df)),
            "best_model": best_artifact["name"],
            "results": results_df.to_dict(orient="records"),
        }
        (out_path / "metrics.json").write_text(json.dumps(payload, indent=2))

    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark classifiers on imbalanced phishing/fraud data.")
    parser.add_argument("--data", type=str, help="Path to CSV dataset.")
    parser.add_argument("--target", type=str, default="is_fraud", help="Binary target column.")
    parser.add_argument("--url-col", type=str, default=None, help="Raw URL column to extract features from.")
    parser.add_argument("--time-col", type=str, default=None, help="Timestamp column for chronological split.")
    parser.add_argument("--drop-cols", nargs="*", default=[], help="ID or PII columns to exclude.")
    parser.add_argument("--beta", type=float, default=2.0, help="F-beta weight for threshold tuning.")
    parser.add_argument("--demo", action="store_true", help="Run on synthetic imbalanced URL data.")
    args = parser.parse_args()

    if args.demo or not args.data:
        print("Running in --demo mode with synthetic imbalanced URL data (5% phishing)...")
        df = make_demo_dataset()
        target = "is_fraud"
        drop_cols = args.drop_cols if args.time_col else [*args.drop_cols, "timestamp"]
    else:
        df = pd.read_csv(args.data)
        target = args.target
        drop_cols = args.drop_cols

    results = run_benchmark(
        df,
        target_col=target,
        url_col=args.url_col,
        time_col=args.time_col,
        drop_cols=drop_cols,
        beta=args.beta,
    )
    print("\n" + results.to_string(index=False))
    print("\nSaved best model and metrics to outputs/")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_processing import load_abide_task, load_wids_task


@dataclass
class PcaConfig:
    n_components: float | int = 0.95
    class_weight: str | None = "balanced"
    n_splits: int = 5
    random_state: int = 42


def choose_threshold(y_true: np.ndarray, y_prob: np.ndarray, grid: np.ndarray) -> float:
    best_threshold = 0.5
    best_score = -np.inf
    for threshold in grid:
        score = balanced_accuracy_score(y_true, (y_prob >= threshold).astype(int))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def run_pca_logreg_cv(X_edges: np.ndarray, y: np.ndarray, config: PcaConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    skf = StratifiedKFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_state)
    threshold_grid = np.round(np.linspace(0.1, 0.9, 81), 3)
    fold_records = []
    oof_records = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_edges, y), start=1):
        pipe = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=config.n_components, random_state=config.random_state)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight=config.class_weight,
                        max_iter=1000,
                        random_state=config.random_state,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
        pipe.fit(X_edges[train_idx], y[train_idx])

        train_prob = pipe.predict_proba(X_edges[train_idx])[:, 1]
        test_prob = pipe.predict_proba(X_edges[test_idx])[:, 1]
        threshold = choose_threshold(y[train_idx], train_prob, threshold_grid)
        test_pred = (test_prob >= threshold).astype(int)

        fold_records.append(
            {
                "fold": fold,
                "accuracy": accuracy_score(y[test_idx], test_pred),
                "balanced_accuracy": balanced_accuracy_score(y[test_idx], test_pred),
                "f1": f1_score(y[test_idx], test_pred, zero_division=0),
                "roc_auc": roc_auc_score(y[test_idx], test_prob),
                "selected_threshold": threshold,
            }
        )
        for idx, prob, pred in zip(test_idx, test_prob, test_pred):
            oof_records.append(
                {
                    "index": int(idx),
                    "fold": fold,
                    "y_true": int(y[idx]),
                    "y_prob": float(prob),
                    "y_pred": int(pred),
                }
            )

    fold_df = pd.DataFrame(fold_records)
    summary = pd.DataFrame(
        [
            {
                "accuracy": fold_df["accuracy"].mean(),
                "balanced_accuracy": fold_df["balanced_accuracy"].mean(),
                "f1": fold_df["f1"].mean(),
                "roc_auc": fold_df["roc_auc"].mean(),
                "selected_threshold": fold_df["selected_threshold"].mean(),
            }
        ]
    )
    return fold_df, pd.DataFrame(oof_records), summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["adhd", "sex", "asd"], default="asd")
    parser.add_argument("--n-components", default="0.95")
    args = parser.parse_args()

    n_components: float | int
    if "." in args.n_components:
        n_components = float(args.n_components)
    else:
        n_components = int(args.n_components)
    config = PcaConfig(n_components=n_components)

    if args.task == "asd":
        data = load_abide_task()
    else:
        data = load_wids_task(args.task)

    fold_df, oof_df, summary_df = run_pca_logreg_cv(data["X_edges"], data["y"], config)
    print(summary_df.to_string(index=False))
    print("folds:", len(fold_df), "oof rows:", len(oof_df))


if __name__ == "__main__":
    main()

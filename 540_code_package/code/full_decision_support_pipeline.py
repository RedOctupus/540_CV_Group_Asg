from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from brainnetcnn_model import BrainNetCNN
from data_processing import load_abide_task, load_wids_task
from pca_logreg_pipeline import PcaConfig, run_pca_logreg_cv


@dataclass
class CnnConfig:
    optimizer_name: str = "adamw"
    lr: float = 3e-4
    weight_decay: float = 5e-4
    dropout: float = 0.4
    batch_size: int = 16
    max_epochs: int = 35
    patience: int = 8
    channels: tuple[int, int, int, int] = (24, 48, 96, 192)
    use_batchnorm: bool = True
    grad_clip: float = 1.0
    val_size: float = 0.15
    n_splits: int = 5
    random_state: int = 42


def task_cnn_config(task: str) -> CnnConfig:
    if task == "adhd":
        return CnnConfig(
            optimizer_name="adam",
            lr=1e-3,
            weight_decay=1e-4,
            dropout=0.3,
            batch_size=16,
            max_epochs=20,
            patience=5,
            channels=(32, 64, 128, 256),
            use_batchnorm=False,
        )
    return CnnConfig()


def choose_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_threshold = 0.5
    best_score = -np.inf
    for threshold in np.round(np.linspace(0.1, 0.9, 81), 3):
        score = balanced_accuracy_score(y_true, (y_prob >= threshold).astype(int))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "selected_threshold": float(threshold),
    }


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).float())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def run_brainnetcnn_cv(X_matrices: np.ndarray, y: np.ndarray, config: CnnConfig, device: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X_input = X_matrices[:, None, :, :].astype(np.float32)
    skf = StratifiedKFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_state)
    fold_records = []
    oof_records = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_input, y), start=1):
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=config.val_size, random_state=config.random_state + fold)
        inner_train_rel, val_rel = next(splitter.split(X_input[train_idx], y[train_idx]))
        inner_train_idx = train_idx[inner_train_rel]
        val_idx = train_idx[val_rel]

        model = BrainNetCNN(
            n_roi=X_input.shape[-1],
            channels=config.channels,
            dropout=config.dropout,
            use_batchnorm=config.use_batchnorm,
        ).to(device)

        if config.optimizer_name.lower() == "adamw":
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

        y_train = y[inner_train_idx]
        pos = float(y_train.sum())
        neg = float(len(y_train) - pos)
        pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

        train_loader = make_loader(X_input[inner_train_idx], y[inner_train_idx], config.batch_size, shuffle=True)
        val_loader = make_loader(X_input[val_idx], y[val_idx], config.batch_size, shuffle=False)
        test_loader = make_loader(X_input[test_idx], y[test_idx], config.batch_size, shuffle=False)

        best_state = None
        best_val_auc = -np.inf
        epochs_without_improvement = 0

        for _epoch in range(config.max_epochs):
            model.train()
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                if config.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()

            model.eval()
            val_probs = []
            val_targets = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    logits = model(xb.to(device))
                    probs = torch.sigmoid(logits).cpu().numpy()
                    val_probs.extend(probs.tolist())
                    val_targets.extend(yb.numpy().tolist())
            val_auc = roc_auc_score(np.asarray(val_targets, dtype=np.int64), np.asarray(val_probs, dtype=np.float64))
            scheduler.step(val_auc)

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        val_probs = []
        with torch.no_grad():
            for xb, _ in val_loader:
                logits = model(xb.to(device))
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        threshold = choose_threshold(y[val_idx], np.asarray(val_probs, dtype=np.float64))

        test_probs = []
        with torch.no_grad():
            for xb, _ in test_loader:
                logits = model(xb.to(device))
                test_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        test_probs_arr = np.asarray(test_probs, dtype=np.float64)
        metrics = evaluate_probs(y[test_idx], test_probs_arr, threshold)
        metrics["fold"] = fold
        fold_records.append(metrics)

        for index, prob in zip(test_idx, test_probs_arr):
            oof_records.append(
                {
                    "index": int(index),
                    "fold": fold,
                    "y_true": int(y[index]),
                    "y_prob": float(prob),
                    "y_pred": int(prob >= threshold),
                }
            )

    fold_df = pd.DataFrame(fold_records)
    oof_df = pd.DataFrame(oof_records)
    summary_df = pd.DataFrame(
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
    return fold_df, oof_df, summary_df


def soft_vote_equal(pca_oof: pd.DataFrame, cnn_oof: pd.DataFrame) -> pd.DataFrame:
    merged = pca_oof.merge(
        cnn_oof[["index", "fold", "y_true", "y_prob"]].rename(columns={"y_prob": "cnn_prob"}),
        on=["index", "fold", "y_true"],
        how="inner",
        validate="one_to_one",
    ).rename(columns={"y_prob": "pca_prob"})
    merged["fusion_prob"] = (merged["pca_prob"] + merged["cnn_prob"]) / 2.0
    records = []
    for fold, group in merged.groupby("fold"):
        threshold = choose_threshold(group["y_true"].to_numpy(dtype=np.int64), group["fusion_prob"].to_numpy(dtype=np.float64))
        metrics = evaluate_probs(group["y_true"].to_numpy(dtype=np.int64), group["fusion_prob"].to_numpy(dtype=np.float64), threshold)
        metrics["fold"] = int(fold)
        records.append(metrics)
    return merged, pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["adhd", "sex", "asd"], default="asd")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parents[1] / "artifacts" / "demo_run"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "asd":
        data = load_abide_task()
    else:
        data = load_wids_task(args.task)

    pca_fold_df, pca_oof_df, pca_summary_df = run_pca_logreg_cv(data["X_edges"], data["y"], PcaConfig())
    pca_fold_df.to_csv(output_dir / f"{args.task}_pca_fold_metrics.csv", index=False)
    pca_oof_df.to_csv(output_dir / f"{args.task}_pca_oof.csv", index=False)
    pca_summary_df.to_csv(output_dir / f"{args.task}_pca_summary.csv", index=False)

    cnn_cfg = task_cnn_config(args.task)
    cnn_fold_df, cnn_oof_df, cnn_summary_df = run_brainnetcnn_cv(data["X_matrices"], data["y"], cnn_cfg, args.device)
    cnn_fold_df.to_csv(output_dir / f"{args.task}_cnn_fold_metrics.csv", index=False)
    cnn_oof_df.to_csv(output_dir / f"{args.task}_cnn_oof.csv", index=False)
    cnn_summary_df.to_csv(output_dir / f"{args.task}_cnn_summary.csv", index=False)

    merged_fusion_df, fusion_fold_df = soft_vote_equal(pca_oof_df, cnn_oof_df)
    fusion_summary_df = pd.DataFrame(
        [
            {
                "accuracy": fusion_fold_df["accuracy"].mean(),
                "balanced_accuracy": fusion_fold_df["balanced_accuracy"].mean(),
                "f1": fusion_fold_df["f1"].mean(),
                "roc_auc": fusion_fold_df["roc_auc"].mean(),
                "selected_threshold": fusion_fold_df["selected_threshold"].mean(),
            }
        ]
    )
    merged_fusion_df.to_csv(output_dir / f"{args.task}_fusion_oof.csv", index=False)
    fusion_fold_df.to_csv(output_dir / f"{args.task}_fusion_fold_metrics.csv", index=False)
    fusion_summary_df.to_csv(output_dir / f"{args.task}_fusion_summary.csv", index=False)

    config_dump = {
        "task": args.task,
        "device": args.device,
        "cnn_config": asdict(cnn_cfg),
    }
    (output_dir / f"{args.task}_run_config.json").write_text(json.dumps(config_dump, indent=2), encoding="utf-8")

    print("PCA summary")
    print(pca_summary_df.to_string(index=False))
    print("\nCNN summary")
    print(cnn_summary_df.to_string(index=False))
    print("\nFusion summary")
    print(fusion_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

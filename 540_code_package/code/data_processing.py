from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PACKAGE_ROOT / "data"

WIDS_FC_PATH = DATA_ROOT / "wids" / "TRAIN_FUNCTIONAL_CONNECTOME_MATRICES.csv"
WIDS_LABELS_PATH = DATA_ROOT / "wids" / "TRAINING_SOLUTIONS.xlsx"
WIDS_META_PATH = DATA_ROOT / "wids" / "TRAIN_QUANTITATIVE_METADATA.xlsx"

ASD_PHENO_PATH = DATA_ROOT / "asd" / "Phenotypic_V1_0b_preprocessed1.csv"
ASD_ROI_DIR = DATA_ROOT / "asd" / "rois_cc200"
ASD_CACHE_PATH = DATA_ROOT / "asd" / "abide_cc200_fc_cache.npz"


def fisher_z_transform(x: np.ndarray, clip_value: float = 0.9999) -> np.ndarray:
    x = np.clip(x, -clip_value, clip_value)
    return np.arctanh(x)


def edge_vectors_to_matrices(edge_array: np.ndarray, n_roi: int) -> np.ndarray:
    matrices = np.zeros((edge_array.shape[0], n_roi, n_roi), dtype=np.float32)
    triu_i, triu_j = np.triu_indices(n_roi, k=1)
    matrices[:, triu_i, triu_j] = edge_array
    matrices[:, triu_j, triu_i] = edge_array
    return matrices


def matrices_to_edge_vectors(matrices: np.ndarray) -> np.ndarray:
    n_roi = matrices.shape[1]
    triu_i, triu_j = np.triu_indices(n_roi, k=1)
    return matrices[:, triu_i, triu_j].astype(np.float32)


def load_wids_fc_dataframe() -> pd.DataFrame:
    df_fc = pd.read_csv(WIDS_FC_PATH)
    df_labels = pd.read_excel(WIDS_LABELS_PATH)
    df_meta = pd.read_excel(WIDS_META_PATH)
    for df in (df_fc, df_labels, df_meta):
        if "participant_id" in df.columns:
            df["participant_id"] = df["participant_id"].astype(str)
    df_all = df_fc.merge(df_labels, on="participant_id", how="inner").merge(df_meta, on="participant_id", how="inner")
    return df_all


def load_wids_task(task: Literal["adhd", "sex"]) -> dict[str, np.ndarray | pd.DataFrame]:
    df_all = load_wids_fc_dataframe()
    fc_columns = [col for col in df_all.columns if col.endswith("thcolumn")]
    if not fc_columns:
        raise RuntimeError("Could not identify WiDS FC edge columns.")
    fc_raw = df_all[fc_columns].to_numpy(dtype=np.float32)
    fc_z = fisher_z_transform(fc_raw)
    n_edges = fc_z.shape[1]
    n_roi = int((1 + np.sqrt(1 + 8 * n_edges)) / 2)
    fc_matrices = edge_vectors_to_matrices(fc_z, n_roi)

    if task == "adhd":
        y = df_all["ADHD_Outcome"].to_numpy(dtype=np.int64)
    elif task == "sex":
        y = df_all["Sex_F"].to_numpy(dtype=np.int64)
    else:
        raise ValueError(task)

    return {
        "df": df_all,
        "participant_id": df_all["participant_id"].to_numpy(dtype=str),
        "X_edges": fc_z.astype(np.float32),
        "X_matrices": fc_matrices.astype(np.float32),
        "y": y,
        "n_roi": np.array([n_roi], dtype=np.int64),
    }


def _roi_timeseries_to_fc(ts_path: Path) -> np.ndarray:
    ts = np.loadtxt(ts_path, dtype=np.float32)
    corr = np.corrcoef(ts, rowvar=False).astype(np.float32)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    return fisher_z_transform(corr)


def build_abide_cache(force_recompute: bool = False) -> Path:
    if ASD_CACHE_PATH.exists() and not force_recompute:
        return ASD_CACHE_PATH

    pheno = pd.read_csv(ASD_PHENO_PATH)
    pheno = pheno[pheno["FILE_ID"].notna()].copy()
    file_ids = []
    matrices = []
    labels = []
    sites = []
    for ts_path in sorted(ASD_ROI_DIR.glob("*_rois_cc200.1D")):
        subject_file_id = ts_path.stem.replace("_rois_cc200", "")
        match = pheno[pheno["FILE_ID"] == subject_file_id]
        if match.empty:
            continue
        row = match.iloc[0]
        dx_group = int(row["DX_GROUP"])
        if dx_group not in (1, 2):
            continue
        label = 1 if dx_group == 1 else 0
        matrices.append(_roi_timeseries_to_fc(ts_path))
        file_ids.append(subject_file_id)
        labels.append(label)
        sites.append(str(row["SITE_ID"]))

    matrix_stack = np.stack(matrices, axis=0).astype(np.float32)
    np.savez_compressed(
        ASD_CACHE_PATH,
        file_ids=np.asarray(file_ids),
        y=np.asarray(labels, dtype=np.int64),
        site=np.asarray(sites),
        X_matrices=matrix_stack,
        X_edges=matrices_to_edge_vectors(matrix_stack),
    )
    return ASD_CACHE_PATH


def load_abide_task(use_cache: bool = True) -> dict[str, np.ndarray]:
    cache_path = build_abide_cache(force_recompute=not use_cache)
    cache = np.load(cache_path, allow_pickle=True)
    # Support both the original cache format produced by this package and the
    # packed cache copied from the main ASD experiment folder.
    if "file_ids" in cache.files:
        participant_id = cache["file_ids"].astype(str)
        site = cache["site"].astype(str)
        X_edges = cache["X_edges"].astype(np.float32)
        X_matrices = cache["X_matrices"].astype(np.float32)
        y = cache["y"].astype(np.int64)
    else:
        X_matrices = cache["fc_matrices"].astype(np.float32)
        X_edges = matrices_to_edge_vectors(X_matrices)
        y = cache["labels"].astype(np.int64)
        meta = pd.DataFrame.from_records(cache["meta"])
        participant_id = meta["FILE_ID"].astype(str).to_numpy()
        site = meta["SITE_ID"].astype(str).to_numpy()
    return {
        "participant_id": participant_id,
        "site": site,
        "X_edges": X_edges,
        "X_matrices": X_matrices,
        "y": y,
        "n_roi": np.array([X_matrices.shape[1]], dtype=np.int64),
    }


if __name__ == "__main__":
    wids = load_wids_task("sex")
    abide = load_abide_task()
    print("WiDS Sex:", wids["X_edges"].shape, wids["X_matrices"].shape, wids["y"].shape)
    print("ABIDE ASD:", abide["X_edges"].shape, abide["X_matrices"].shape, abide["y"].shape)

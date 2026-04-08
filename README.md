[Uploading README.md…]()
# Reproducibility Package

This package is a cleaned hand-off bundle for browsing and reproduction.

## Contents

- `code/data_processing.py`
  - WiDS and ABIDE loading
  - Fisher z transform
  - FC matrix reconstruction
- `code/brainnetcnn_model.py`
  - BrainNetCNN architecture used across the project
- `code/pca_logreg_pipeline.py`
  - PCA + Logistic Regression baseline
- `code/full_decision_support_pipeline.py`
  - End-to-end prototype pipeline:
    - PCA primary screening
    - BrainNetCNN topology-aware review
    - equal-soft-vote late fusion
- `data/wids/`
  - FC matrix CSV
  - labels
  - metadata
- `data/asd/`
  - ABIDE phenotypic file
  - downloaded `rois_cc200` time-series files
  - FC cache for faster reruns
- `artifacts/`
  - key exported summaries and figures

## Recommended environment

The original experiments were run in the `MechineLearning` conda environment with GPU support for CNN training.

## Quick start

### 1. PCA baseline only

```powershell
cd code
python pca_logreg_pipeline.py --task asd
```

### 2. Full prototype run

```powershell
cd code
python full_decision_support_pipeline.py --task asd --device cuda
```

Supported tasks:

- `adhd`
- `sex`
- `asd`

## Notes

- `PCA + LR` is the strongest standalone predictor in the current project.
- `BrainNetCNN` is used as the topology-aware review branch.
- On ASD, equal-weight late fusion produced the best joint-decision result among tested strategies.

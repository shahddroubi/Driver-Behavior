# Driver-Behavior
# Driver-Behavior

Reproducibility materials for the manuscript:

**Driver-Independent Multimodal Behavior Analysis Using Physiological, Kinematic, and Synthetic Driving Data**

## Updated reviewer-requested analyses

### 1. Driver-independent validation
File: `lodo_validation.py`

This script reproduces the leave-one-driver-out (LODO) validation on AffectiveROAD using the independent subjective-stress target. It evaluates physiological, kinematic, and combined feature sets using RF, XGBoost, and MLP, together with a majority-class baseline.

Run:

```bash
python lodo_validation.py /path/to/df_features_total_with_ACC.csv
```

Output:

```text
lodo_ablation.csv
```

For the reviewer-requested driver-independent analysis, XGBoost uses:
- `n_estimators=60`
- `max_depth=3`
- `learning_rate=0.08`
- `subsample=0.9`
- `colsample_bytree=0.8`
- `random_state=42`

### 2. Provenance-controlled synthetic augmentation
File: `provenance_controlled_augmentation.py`

This script reproduces the provenance-controlled augmentation experiment. In each LODO fold, synthetic samples are generated only from the eight training drivers; no synthetic descendant of the held-out driver is allowed into training.

Both real-only and real-plus-synthetic conditions use the same **66-feature representation**: six signals (HR, EDA, temperature, AccX, AccY, AccZ), each represented by its current value plus ten lagged values.

Run:

```bash
python provenance_controlled_augmentation.py /path/to/df_features_total_with_ACC.csv
```

Output:

```text
provenance_augmentation.csv
```

The script also reports paired t-tests comparing real-only and real-plus-synthetic performance across held-out drivers.

## Original notebooks

- `Code.ipynb`
- `code.ipynb`

These notebooks contain the original data-processing and exploratory analyses used in the study.

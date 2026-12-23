#!/usr/bin/env python3
"""Provenance-controlled synthetic augmentation for AffectiveROAD.

Usage:
    python provenance_controlled_augmentation.py /path/to/df_features_total_with_ACC.csv

Output:
    provenance_augmentation.csv

For every leave-one-driver-out fold, synthetic observations are generated only
from the eight training drivers. No synthetic descendant of the held-out driver
is allowed into training. Both real-only and real+synthetic conditions use the
same 66-feature representation: six signals (HR, EDA, temperature, AccX, AccY,
AccZ), each represented by its current value plus ten lagged values.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from xgboost import XGBClassifier

SEED = 42
SIGNALS = [
    "HR_Mean", "EDA_Mean", "TEMP_Mean",
    "AccX_Mean", "AccY_Mean", "AccZ_Mean",
]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "driver_id" not in df.columns and "Driver_ID" in df.columns:
        df = df.rename(columns={"Driver_ID": "driver_id"})
    required = {"STRESS", "driver_id", *SIGNALS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def stress_classes(stress: pd.Series) -> np.ndarray:
    return pd.cut(
        stress,
        bins=[-np.inf, 4.0, 7.5, np.inf],
        labels=[0, 1, 2],
    ).astype(int).to_numpy()


def common_features():
    cols = []
    for signal in SIGNALS:
        for lag in range(10, 0, -1):
            cols.append(f"{signal}_lag{lag}")
        cols.append(signal)
    return cols


def score(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "MacroF1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "BalancedAcc": balanced_accuracy_score(y_true, y_pred),
    }


def generate_synthetic(train_df: pd.DataFrame, n_samples: int, seed: int):
    """Generate training-only descendants using the 1% perturbation strategy."""
    rng = np.random.default_rng(seed)
    stds = {s: float(train_df[s].std()) for s in SIGNALS}
    drivers = train_df["driver_id"].unique()

    cache = {}
    for driver in drivers:
        d = train_df[train_df["driver_id"] == driver]
        accel = d[["AccX_Mean", "AccY_Mean", "AccZ_Mean"]].to_numpy()
        cache[driver] = (
            d,
            accel.mean(axis=0),
            np.cov(accel, rowvar=False) + np.eye(3) * 1e-6,
        )

    rows = []
    for _ in range(n_samples):
        driver = rng.choice(drivers)
        d, accel_mean, accel_cov = cache[driver]
        source = d.iloc[rng.integers(0, len(d))]
        current_accel = rng.multivariate_normal(accel_mean, accel_cov)
        row = {}

        for signal in SIGNALS:
            sigma = max(stds[signal], 1e-9) * 0.01
            for lag in range(10, 0, -1):
                key = f"{signal}_lag{lag}"
                row[key] = float(source[key]) + rng.normal(0, sigma)

            if signal == "AccX_Mean":
                current = current_accel[0]
            elif signal == "AccY_Mean":
                current = current_accel[1]
            elif signal == "AccZ_Mean":
                current = current_accel[2]
            else:
                current = float(source[signal]) + rng.normal(0, sigma)
            row[signal] = current

        stress_sigma = max(float(train_df["STRESS"].std()), 1e-9) * 0.01
        synthetic_stress = float(source["STRESS"]) + rng.normal(0, stress_sigma)
        row["y"] = 0 if synthetic_stress <= 4.0 else (
            1 if synthetic_stress <= 7.5 else 2
        )
        rows.append(row)

    return pd.DataFrame(rows)


def make_model():
    # Configuration reported for the reviewer-requested driver-independent analyses.
    return XGBClassifier(
        n_estimators=60,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=1,
        tree_method="hist",
    )


def run_augmentation(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    features = common_features()
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(
            "The processed table is missing common real/synthetic features: "
            + ", ".join(missing[:10])
            + (" ..." if len(missing) > 10 else "")
        )

    y = stress_classes(df["STRESS"])
    groups = df["driver_id"].to_numpy()
    rows = []

    for fold, (train_idx, test_idx) in enumerate(
        LeaveOneGroupOut().split(df, y, groups), start=1
    ):
        held_out = groups[test_idx][0]
        train_df = df.iloc[train_idx].copy()
        X_train = train_df[features].fillna(0).to_numpy(float)
        X_test = df.iloc[test_idx][features].fillna(0).to_numpy(float)
        y_train, y_test = y[train_idx], y[test_idx]

        real_model = make_model()
        real_model.fit(X_train, y_train)
        pred_real = real_model.predict(X_test)
        m = score(y_test, pred_real)
        rows.append([
            held_out, "Real-only", m["Accuracy"], m["MacroF1"], m["BalancedAcc"]
        ])

        # One synthetic observation per real training observation.
        synthetic = generate_synthetic(train_df, len(train_df), seed=100 + fold)
        X_aug = np.vstack([X_train, synthetic[features].to_numpy(float)])
        y_aug = np.hstack([y_train, synthetic["y"].to_numpy(int)])

        aug_model = make_model()
        aug_model.fit(X_aug, y_aug)
        pred_aug = aug_model.predict(X_test)
        m_aug = score(y_test, pred_aug)
        rows.append([
            held_out, "Real+synthetic",
            m_aug["Accuracy"], m_aug["MacroF1"], m_aug["BalancedAcc"],
        ])

    return pd.DataFrame(rows, columns=[
        "HeldOut", "Training", "Accuracy", "MacroF1", "BalancedAcc"
    ])


def main():
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python provenance_controlled_augmentation.py "
            "df_features_total_with_ACC.csv"
        )

    csv_path = Path(sys.argv[1])
    df = pd.read_csv(csv_path)
    result = run_augmentation(df)
    out = csv_path.parent / "provenance_augmentation.csv"
    result.to_csv(out, index=False)

    print("\nMean ± SD by training condition:")
    print(result.groupby("Training")[[
        "Accuracy", "MacroF1", "BalancedAcc"
    ]].agg(["mean", "std"]))

    wide = result.pivot(
        index="HeldOut", columns="Training",
        values=["Accuracy", "MacroF1", "BalancedAcc"],
    )
    print("\nPaired tests (Real+synthetic vs Real-only):")
    for metric in ["Accuracy", "MacroF1", "BalancedAcc"]:
        real = wide[(metric, "Real-only")]
        aug = wide[(metric, "Real+synthetic")]
        _, p = ttest_rel(aug, real)
        print(
            f"{metric}: mean delta={(aug-real).mean():.6f}, "
            f"paired t-test p={p:.6f}"
        )

    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Driver-independent AffectiveROAD validation used in the revised manuscript.

Usage:
    python lodo_validation.py /path/to/df_features_total_with_ACC.csv

Output:
    lodo_ablation.csv

The script performs leave-one-driver-out (LODO) validation across nine drivers,
using the independent subjective-stress target. Stress thresholds are 4.0 and 7.5
because the processed AffectiveROAD notebook multiplies the original 0--1 stress
metric by 10.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Accept either Driver_ID or driver_id in the processed table."""
    if "driver_id" not in df.columns and "Driver_ID" in df.columns:
        df = df.rename(columns={"Driver_ID": "driver_id"})
    required = {"STRESS", "driver_id"}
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


def score(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "MacroF1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "BalancedAcc": balanced_accuracy_score(y_true, y_pred),
    }


def run_lodo(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    y = stress_classes(df["STRESS"])
    groups = df["driver_id"].to_numpy()

    excluded = {"STRESS", "driver_id", "Drive_ID"}
    acc_cols = [c for c in df.columns if c.startswith("Acc")]
    phys_cols = [
        c for c in df.columns
        if c not in excluded and not c.startswith("Acc")
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    feature_sets = {
        "Physiological": phys_cols,
        "Kinematic": acc_cols,
        "Combined": phys_cols + acc_cols,
    }

    rows = []
    logo = LeaveOneGroupOut()

    for feature_name, cols in feature_sets.items():
        X = (
            df[cols]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .to_numpy(float)
        )

        for train_idx, test_idx in logo.split(X, y, groups):
            held_out = groups[test_idx][0]
            models = {
                "RF": RandomForestClassifier(
                    n_estimators=60,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=1,
                ),
                "XGBoost": XGBClassifier(
                    n_estimators=60,
                    max_depth=3,
                    learning_rate=0.08,
                    subsample=0.9,
                    colsample_bytree=0.8,
                    eval_metric="mlogloss",
                    random_state=SEED,
                    n_jobs=1,
                    tree_method="hist",
                ),
                "MLP": Pipeline([
                    ("scale", StandardScaler()),
                    ("model", MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        max_iter=100,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=8,
                        random_state=SEED,
                    )),
                ]),
            }

            for model_name, model in models.items():
                model.fit(X[train_idx], y[train_idx])
                pred = model.predict(X[test_idx])
                m = score(y[test_idx], pred)
                rows.append([
                    feature_name, model_name, held_out, len(test_idx),
                    m["Accuracy"], m["MacroF1"], m["BalancedAcc"],
                ])

    # Majority-class baseline, fitted independently in each outer training fold.
    X_dummy = np.zeros((len(df), 1))
    for train_idx, test_idx in logo.split(X_dummy, y, groups):
        held_out = groups[test_idx][0]
        model = DummyClassifier(strategy="most_frequent")
        model.fit(X_dummy[train_idx], y[train_idx])
        pred = model.predict(X_dummy[test_idx])
        m = score(y[test_idx], pred)
        rows.append([
            "All", "Majority", held_out, len(test_idx),
            m["Accuracy"], m["MacroF1"], m["BalancedAcc"],
        ])

    return pd.DataFrame(rows, columns=[
        "Features", "Model", "HeldOut", "N",
        "Accuracy", "MacroF1", "BalancedAcc",
    ])


def main():
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python lodo_validation.py df_features_total_with_ACC.csv"
        )

    csv_path = Path(sys.argv[1])
    df = pd.read_csv(csv_path)
    result = run_lodo(df)
    out = csv_path.parent / "lodo_ablation.csv"
    result.to_csv(out, index=False)

    print(f"Rows: {len(df)}")
    print(f"Drivers: {normalize_columns(df)['driver_id'].nunique()}")
    print("\nLODO mean ± SD:")
    print(result.groupby(["Features", "Model"])[
        ["Accuracy", "MacroF1", "BalancedAcc"]
    ].agg(["mean", "std"]))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()

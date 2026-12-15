"""ML workflow pipeline for predicting college fest attendance."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
FEATURE_COLUMNS = ["hostel_distance_km", "reg_days_before"]
TARGET_COLUMN = "attended"


class ThresholdModel:
    """Learns the best single-feature threshold and direction from data."""

    def __init__(self, n_thresholds=100):
        self.n_thresholds = n_thresholds
        self.threshold_ = None
        self.direction_ = None
        self.train_accuracy_ = None

    def fit(self, X, y):
        """Find the threshold and direction maximizing accuracy on (X, y)."""
        X_arr = np.asarray(X, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=int).ravel()

        candidates = np.linspace(X_arr.min(), X_arr.max(), self.n_thresholds)
        best_acc = -1.0
        best_thresh = None
        best_dir = None

        for thresh in candidates:
            for direction in ("le", "ge"):
                if direction == "le":
                    preds = (X_arr <= thresh).astype(int)
                else:
                    preds = (X_arr >= thresh).astype(int)
                acc = float(np.mean(preds == y_arr))
                if acc > best_acc:
                    best_acc = acc
                    best_thresh = float(thresh)
                    best_dir = direction

        self.threshold_ = best_thresh
        self.direction_ = best_dir
        self.train_accuracy_ = best_acc
        return self

    def predict(self, X):
        """Predict binary labels for 1D feature array X."""
        if self.threshold_ is None or self.direction_ is None:
            raise ValueError("Model must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=float).ravel()
        if self.direction_ == "le":
            return (X_arr <= self.threshold_).astype(int)
        return (X_arr >= self.threshold_).astype(int)


def load_data(filepath=BASE_DIR / "fest_registrations.csv"):
    """Load the fest registrations dataset from CSV."""
    return pd.read_csv(filepath)


def preprocess(df, train_size=210):
    """Split dataframe into train (first 210) and test (last 90) sets."""
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]

    X_train = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[FEATURE_COLUMNS].copy()
    y_test = test_df[TARGET_COLUMN].to_numpy()

    return X_train, y_train, X_test, y_test


def train(X_train, y_train):
    """Train a ThresholdModel per feature and return all fitted models."""
    models = {}
    for col in FEATURE_COLUMNS:
        model = ThresholdModel(n_thresholds=100)
        model.fit(X_train[col], y_train)
        models[col] = model
    return models


def evaluate(models, X_test, y_test):
    """Evaluate each fitted model on the test set and identify the best one."""
    metrics = {}
    best_feature = None
    best_test_acc = -1.0

    for col, model in models.items():
        preds = model.predict(X_test[col])
        test_acc = float(np.mean(preds == y_test))
        metrics[col] = {
            "threshold": model.threshold_,
            "direction": model.direction_,
            "train_accuracy": model.train_accuracy_,
            "test_accuracy": test_acc,
        }
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_feature = col

    return {
        "best_feature": best_feature,
        "best_model": models[best_feature],
        "metrics": metrics,
    }


def save_model(eval_result, filepath=BASE_DIR / "fest_model.json"):
    """Save the best model's parameters and metrics to a JSON file."""
    best_feature = eval_result["best_feature"]
    best_model = eval_result["best_model"]
    best_metrics = eval_result["metrics"][best_feature]

    payload = {
        "feature": best_feature,
        "threshold": best_model.threshold_,
        "direction": best_model.direction_,
        "train_accuracy": best_metrics["train_accuracy"],
        "test_accuracy": best_metrics["test_accuracy"],
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return filepath


def main():
    df = load_data()
    X_train, y_train, X_test, y_test = preprocess(df)
    models = train(X_train, y_train)
    eval_result = evaluate(models, X_test, y_test)
    model_path = save_model(eval_result)

    print("Model Evaluation (Test Set - last 90 rows):")
    for col, info in eval_result["metrics"].items():
        op = "<=" if info["direction"] == "le" else ">="
        print(
            f"  {col:20s} | rule: {col} {op} {info['threshold']:.2f} "
            f"| train_acc: {info['train_accuracy']:.2%} | test_acc: {info['test_accuracy']:.2%}"
        )
    print(f"\nBest model ({eval_result['best_feature']}) saved to {model_path}")


if __name__ == "__main__":
    main()

"""Train, compare, and evaluate agricultural machine failure classifiers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "agricultural_machine_telemetry.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
TARGET = "failure_next_30_days"
ID_COLUMN = "machine_id"
SEED = 42


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numerical = [column for column in X.columns if is_numeric_dtype(X[column])]
    categorical = [column for column in X.columns if column not in numerical]
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numerical),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        verbose_feature_names_out=False,
    )


def candidate_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    """Create comparable leakage-safe modeling pipelines."""
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.06,
            max_leaf_nodes=20,
            l2_regularization=1.0,
            random_state=SEED,
        ),
    }
    return {
        name: Pipeline([("preprocessor", build_preprocessor(X)), ("model", estimator)])
        for name, estimator in models.items()
    }


def compare_models(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, str]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, pipeline in candidate_models(X).items():
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"},
            n_jobs=-1,
        )
        rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": scores["test_roc_auc"].mean(),
                "cv_roc_auc_std": scores["test_roc_auc"].std(),
                "cv_pr_auc_mean": scores["test_pr_auc"].mean(),
                "cv_pr_auc_std": scores["test_pr_auc"].std(),
                "cv_f1_mean": scores["test_f1"].mean(),
                "cv_f1_std": scores["test_f1"].std(),
            }
        )
    comparison = pd.DataFrame(rows).sort_values("cv_pr_auc_mean", ascending=False)
    return comparison, comparison.iloc[0]["model"]


def select_threshold(y_true: pd.Series, probabilities: np.ndarray, min_recall: float = 0.70) -> float:
    candidates = np.linspace(0.10, 0.90, 161)
    feasible = []
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        recall = recall_score(y_true, predictions, zero_division=0)
        f1 = f1_score(y_true, predictions, zero_division=0)
        if recall >= min_recall:
            feasible.append((f1, threshold))
    return float(max(feasible)[1]) if feasible else 0.5


def evaluate(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> tuple[dict, np.ndarray]:
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "test_samples": int(len(y_true)),
        "positive_cases": int(y_true.sum()),
    }
    return metrics, predictions


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Run `python -m src.generate_data` first.")

    data = pd.read_csv(DATA_PATH)
    machine_ids = data[ID_COLUMN]
    X = data.drop(columns=[TARGET, ID_COLUMN])
    y = data[TARGET]

    X_train_val, X_test, y_train_val, y_test, _, ids_test = train_test_split(
        X, y, machine_ids, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=SEED
    )

    comparison, winner = compare_models(X_train, y_train)
    final_model = candidate_models(X_train)[winner]
    final_model.fit(X_train, y_train)
    validation_probability = final_model.predict_proba(X_validation)[:, 1]
    threshold = select_threshold(y_validation, validation_probability)

    final_model.fit(X_train_val, y_train_val)
    test_probability = final_model.predict_proba(X_test)[:, 1]
    metrics, test_prediction = evaluate(y_test, test_probability, threshold)
    metrics["selected_model"] = winner

    importance = permutation_importance(
        final_model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=10,
        random_state=SEED,
        n_jobs=-1,
    )
    feature_importance = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    feature_importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    pd.DataFrame(
        confusion_matrix(y_test, test_prediction),
        index=["actual_no_failure", "actual_failure"],
        columns=["predicted_no_failure", "predicted_failure"],
    ).to_csv(RESULTS_DIR / "confusion_matrix.csv")
    pd.DataFrame(
        {
            ID_COLUMN: ids_test.to_numpy(),
            "actual": y_test.to_numpy(),
            "failure_probability": test_probability,
            "predicted": test_prediction,
        }
    ).to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    (RESULTS_DIR / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print(comparison.to_string(index=False))
    print(f"\nSelected model: {winner}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

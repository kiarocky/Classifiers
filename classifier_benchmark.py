"""Reproducible classifier comparison with feature selection and cost-aware decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC


RANDOM_STATE = 42
TEST_SIZE = 0.25
N_SELECTED_FEATURES = 8
FALSE_POSITIVE_COST = 1.0
FALSE_NEGATIVE_COST = 5.0


def _metric_row(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
    }


def _expected_cost(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    false_positive = np.logical_and(y_true == 0, y_pred == 1)
    false_negative = np.logical_and(y_true == 1, y_pred == 0)
    return float(
        FALSE_POSITIVE_COST * false_positive.sum()
        + FALSE_NEGATIVE_COST * false_negative.sum()
    )


def run_experiment(output_dir: str | Path = "results") -> dict[str, Any]:
    """Run the benchmark; feature selection is fitted on training data only."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    # Make the positive class explicit: malignant = 1, benign = 0.
    y = (dataset.target == 0).astype(int).rename("malignant")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Sequential selectors mirror the original notebook's forward/backward study.
    selector_estimator = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    selectors: dict[str, SequentialFeatureSelector] = {}
    for direction in ("forward", "backward"):
        selector = SequentialFeatureSelector(
            selector_estimator,
            n_features_to_select=N_SELECTED_FEATURES,
            direction=direction,
            scoring="accuracy",
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
            n_jobs=1,
        )
        selector.fit(X_train, y_train)
        selectors[direction] = selector

    feature_sets: dict[str, list[str]] = {
        "all_features": list(X.columns),
        **{
            direction: list(X.columns[selector.get_support()])
            for direction, selector in selectors.items()
        },
    }
    models = {
        "Gaussian Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)
        ),
        "RBF SVM": CalibratedClassifierCV(
            make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", random_state=RANDOM_STATE)),
            method="sigmoid",
            cv=3,
        ),
        "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1,
        ),
    }

    rows: list[dict[str, Any]] = []
    for feature_set, columns in feature_sets.items():
        for model_name, estimator in models.items():
            scores = cross_val_score(
                estimator, X_train[columns], y_train, cv=cv, scoring="roc_auc", n_jobs=1
            )
            estimator.fit(X_train[columns], y_train)
            prob = estimator.predict_proba(X_test[columns])[:, 1]
            pred = (prob >= 0.5).astype(int)
            rows.append({
                "feature_set": feature_set,
                "classifier": model_name,
                "n_features": len(columns),
                "cv_roc_auc_mean": float(scores.mean()),
                "cv_roc_auc_std": float(scores.std()),
                **_metric_row(y_test.to_numpy(), pred, prob),
            })

    # Demonstrate cost-sensitive thresholding with costs fixed before evaluation.
    # This analytic threshold assumes calibrated probabilities; the plot/report state
    # that the example is illustrative and not a clinical recommendation.
    rf = models["Random Forest"]
    rf.fit(X_train, y_train)
    risk_prob = rf.predict_proba(X_test)[:, 1]
    default_pred = (risk_prob >= 0.5).astype(int)
    cost_threshold = FALSE_POSITIVE_COST / (FALSE_POSITIVE_COST + FALSE_NEGATIVE_COST)
    cost_pred = (risk_prob >= cost_threshold).astype(int)
    y_test_np = y_test.to_numpy()
    cost_results = {
        "false_positive_cost": FALSE_POSITIVE_COST,
        "false_negative_cost": FALSE_NEGATIVE_COST,
        "threshold": float(cost_threshold),
        "default_threshold_0_5": {
            **_metric_row(y_test_np, default_pred, risk_prob),
            "total_expected_cost": _expected_cost(y_test_np, default_pred),
        },
        "cost_sensitive_threshold": {
            **_metric_row(y_test_np, cost_pred, risk_prob),
            "total_expected_cost": _expected_cost(y_test_np, cost_pred),
        },
    }

    metrics = {
        "project": "Classifier comparison and cost-sensitive decisions",
        "dataset": "Wisconsin Diagnostic Breast Cancer (scikit-learn bundled copy)",
        "target_mapping": {"0": "benign", "1": "malignant"},
        "samples": int(len(X)),
        "features": int(X.shape[1]),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "feature_sets": feature_sets,
        "benchmark": rows,
        "cost_sensitive_example": cost_results,
        "caveat": "One stratified holdout split; illustrative educational example, not clinical advice.",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "classifier_metrics.csv", index=False)
    pd.DataFrame(
        [{"feature_set": name, "feature": feature} for name, names in feature_sets.items() for feature in names]
    ).to_csv(out / "selected_features.csv", index=False)

    frame = pd.DataFrame(rows)
    pivot = frame.pivot(index="classifier", columns="feature_set", values="roc_auc")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pivot.plot(kind="bar", ax=axes[0], ylim=(0.85, 1.01), rot=25)
    axes[0].set_title("Holdout ROC-AUC by classifier and feature set")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_xlabel("")
    axes[0].legend(title="Feature set", fontsize=8)
    labels = ["Threshold 0.5", f"Cost threshold {cost_threshold:.3f}"]
    values = [cost_results["default_threshold_0_5"]["total_expected_cost"], cost_results["cost_sensitive_threshold"]["total_expected_cost"]]
    axes[1].bar(labels, values, color=["#4C78A8", "#F58518"])
    axes[1].set_title("Illustrative holdout misclassification cost")
    axes[1].set_ylabel("Total cost (FP=1, FN=5)")
    axes[1].tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    fig.savefig(out / "classifier_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results", help="Where to write CSV, JSON, and plot outputs")
    args = parser.parse_args()
    metrics = run_experiment(args.output_dir)
    top = sorted(metrics["benchmark"], key=lambda row: row["roc_auc"], reverse=True)[:5]
    print(f"Dataset: {metrics['dataset']} ({metrics['samples']} rows, {metrics['features']} features)")
    print("Top holdout ROC-AUC results:")
    for row in top:
        print(f"  {row['classifier']:22s} | {row['feature_set']:14s} | AUC={row['roc_auc']:.3f} | accuracy={row['accuracy']:.3f}")
    costs = metrics["cost_sensitive_example"]
    print(f"Cost example: threshold={costs['threshold']:.3f}, expected cost {costs['default_threshold_0_5']['total_expected_cost']:.1f} -> {costs['cost_sensitive_threshold']['total_expected_cost']:.1f}")
    print(f"Results written to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()

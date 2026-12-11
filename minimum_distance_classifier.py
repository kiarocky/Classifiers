"""Minimum Distance Classifier (nearest class centroid) experiments."""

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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.metrics import pairwise_distances


DEFAULT_SEED = 42
DEFAULT_RESAMPLINGS = 100
DEFAULT_TEST_SIZE = 0.20


class MinimumDistanceClassifier(ClassifierMixin, BaseEstimator):
    """Assign each sample to its nearest class centroid using Euclidean distance."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MinimumDistanceClassifier":
        X, y = check_X_y(X, y, ensure_2d=True, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, inverse = np.unique(y, return_inverse=True)
        self.centroids_ = np.vstack(
            [X[inverse == class_index].mean(axis=0) for class_index in range(len(self.classes_))]
        )
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, attributes=["classes_", "centroids_"])
        X = check_array(X, ensure_2d=True, dtype=np.float64)
        distances = pairwise_distances(X, self.centroids_, metric="euclidean")
        return self.classes_[np.argmin(distances, axis=1)]


def load_datasets() -> dict[str, Any]:
    """Load the four public datasets used in the supplied notebook."""
    return {
        "Iris": load_iris(),
        "Digits": load_digits(),
        "Wine": load_wine(),
        "Breast cancer": load_breast_cancer(),
    }


def run_experiment(
    n_resamplings: int = DEFAULT_RESAMPLINGS,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if n_resamplings < 2:
        raise ValueError("n_resamplings must be at least 2")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    records: list[dict[str, Any]] = []
    dataset_info: dict[str, dict[str, Any]] = {}
    for dataset_index, (name, data) in enumerate(load_datasets().items()):
        X = np.asarray(data.data, dtype=float)
        y = np.asarray(data.target)
        dataset_info[name] = {
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_classes": int(np.unique(y).size),
            "class_names": [str(item) for item in getattr(data, "target_names", np.unique(y))],
        }
        splitter = StratifiedShuffleSplit(
            n_splits=n_resamplings,
            test_size=test_size,
            random_state=random_state + dataset_index,
        )
        for split_index, (train_idx, test_idx) in enumerate(splitter.split(X, y), start=1):
            model = make_pipeline(MinMaxScaler(), MinimumDistanceClassifier())
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            model.fit(X_train, y_train)
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            records.append({
                "dataset": name,
                "split": split_index,
                "train_accuracy": float(accuracy_score(y_train, train_pred)),
                "test_accuracy": float(accuracy_score(y_test, test_pred)),
                "train_balanced_accuracy": float(balanced_accuracy_score(y_train, train_pred)),
                "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
            })

    frame = pd.DataFrame(records)
    summary: dict[str, dict[str, float]] = {}
    for name, group in frame.groupby("dataset", sort=False):
        summary[name] = {}
        for metric in (
            "train_accuracy", "test_accuracy",
            "train_balanced_accuracy", "test_balanced_accuracy",
        ):
            summary[name][f"{metric}_mean"] = float(group[metric].mean())
            summary[name][f"{metric}_std"] = float(group[metric].std(ddof=1))
    return {
        "records": records,
        "dataset_info": dataset_info,
        "summary": summary,
        "n_resamplings": n_resamplings,
        "test_size": test_size,
        "random_state": random_state,
    }


def save_results(result: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "classifier": "Minimum Distance Classifier (nearest class centroid, Euclidean)",
        "scaling": "MinMaxScaler fitted separately within each training split",
        "centroid_rule": "Choose the class with the smallest Euclidean distance to its training centroid",
        "dataset_info": result["dataset_info"],
        "resamplings_per_dataset": result["n_resamplings"],
        "test_size": result["test_size"],
        "random_state": result["random_state"],
        "summary": result["summary"],
        "interpretation_note": "Repeated stratified splits overlap; mean and standard deviation describe split sensitivity, not a confidence interval.",
        "assumption_note": "Nearest-centroid classification is most suitable when classes have comparable, roughly spherical within-class spread in the scaled feature space.",
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(result["records"]).to_csv(output / "resampling_scores.csv", index=False)
    pd.DataFrame.from_dict(result["summary"], orient="index").rename_axis("dataset").to_csv(
        output / "summary.csv"
    )

    names = list(result["summary"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for ax, name in zip(axes.flat, names):
        values = [r["test_accuracy"] for r in result["records"] if r["dataset"] == name]
        ax.boxplot(values, tick_labels=["test accuracy"], showmeans=True)
        ax.set_title(f"{name} (mean {np.mean(values):.3f})")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Minimum Distance Classifier: repeated holdout accuracy")
    fig.tight_layout()
    fig.savefig(output / "accuracy_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    save_iris_projection(output / "iris_pca_decision_regions.png", result["random_state"])
    return metrics


def save_iris_projection(path: str | Path, random_state: int = DEFAULT_SEED) -> dict[str, float]:
    """Create an Iris decision-region view from a train-fitted 2D PCA model."""
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=DEFAULT_TEST_SIZE,
        stratify=data.target, random_state=random_state,
    )
    scaler = MinMaxScaler().fit(X_train)
    X_train_scaled, X_test_scaled = scaler.transform(X_train), scaler.transform(X_test)
    pca = PCA(n_components=2, random_state=random_state).fit(X_train_scaled)
    X_train_2d, X_test_2d = pca.transform(X_train_scaled), pca.transform(X_test_scaled)
    model = MinimumDistanceClassifier().fit(X_train_2d, y_train)

    all_points = np.vstack([X_train_2d, X_test_2d])
    low, high = all_points.min(axis=0), all_points.max(axis=0)
    padding = (high - low) * 0.08
    gx, gy = np.meshgrid(
        np.linspace(low[0] - padding[0], high[0] + padding[0], 300),
        np.linspace(low[1] - padding[1], high[1] + padding[1], 300),
    )
    grid = model.predict(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.contourf(gx, gy, grid, alpha=0.18, cmap="viridis")
    markers = ["o", "s", "^"]
    for class_id, class_name in enumerate(data.target_names):
        mask_tr, mask_ts = y_train == class_id, y_test == class_id
        ax.scatter(X_train_2d[mask_tr, 0], X_train_2d[mask_tr, 1], marker=markers[class_id], label=f"{class_name} train", s=32, edgecolors="white", linewidths=0.35)
        ax.scatter(X_test_2d[mask_ts, 0], X_test_2d[mask_ts, 1], marker="x", label=f"{class_name} test", s=38)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} of train variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} of train variance)")
    ax.set_title("Iris MDC regions in a train-fitted PCA projection")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {
        "pca_train_explained_variance_ratio_pc1": float(pca.explained_variance_ratio_[0]),
        "pca_train_explained_variance_ratio_pc2": float(pca.explained_variance_ratio_[1]),
        "projected_holdout_accuracy": float(accuracy_score(y_test, model.predict(X_test_2d))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamplings", type=int, default=DEFAULT_RESAMPLINGS)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results" / "minimum_distance")
    args = parser.parse_args()
    result = run_experiment(args.resamplings, args.test_size, args.random_state)
    metrics = save_results(result, args.output_dir)
    print(pd.DataFrame(metrics["summary"]).T.round(3).to_string())
    print(f"\nResults saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

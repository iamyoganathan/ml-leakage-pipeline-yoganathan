from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def task_1_flawed_leakage_demo(X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Incorrect workflow: scale full dataset before train-test split."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)  # Data leakage: uses information from all rows.

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    return train_acc, test_acc


def task_2_pipeline_cv(
    X: np.ndarray, y: np.ndarray
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Correct workflow: split first; use pipeline for cross-validation."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    # CV is run on training data only to avoid test-set contamination.
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy")
    mean_acc = cv_scores.mean()
    std_acc = cv_scores.std()

    return mean_acc, std_acc, X_train, X_test, y_train, y_test


def task_3_decision_tree_depths(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    depths: List[int],
) -> List[Tuple[int, float, float]]:
    """Train DecisionTreeClassifier models at several depths."""
    rows: List[Tuple[int, float, float]] = []

    for depth in depths:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
        tree.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, tree.predict(X_train))
        test_acc = accuracy_score(y_test, tree.predict(X_test))
        rows.append((depth, train_acc, test_acc))

    return rows


def print_results() -> None:
    X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

    print("=" * 70)
    print("TASK 1: FLAWED BASELINE (DATA LEAKAGE)")
    print("=" * 70)
    t1_train_acc, t1_test_acc = task_1_flawed_leakage_demo(X, y)
    print(f"Train accuracy (flawed): {t1_train_acc:.4f}")
    print(f"Test accuracy  (flawed): {t1_test_acc:.4f}")
    print("What is wrong?")
    print(
        "- StandardScaler was fit on the full dataset before splitting, so test-set "
        "distribution statistics leaked into training-time preprocessing."
    )

    print("\n" + "=" * 70)
    print("TASK 2: CORRECTED PIPELINE + 5-FOLD CV")
    print("=" * 70)
    mean_acc, std_acc, X_train, X_test, y_train, y_test = task_2_pipeline_cv(X, y)
    print(f"5-fold CV mean accuracy (train split only): {mean_acc:.4f}")
    print(f"5-fold CV std dev: {std_acc:.4f}")

    print("\n" + "=" * 70)
    print("TASK 3: DECISION TREE DEPTH EXPERIMENT")
    print("=" * 70)
    rows = task_3_decision_tree_depths(
        X_train, X_test, y_train, y_test, depths=[1, 5, 20]
    )

    print(f"{'max_depth':<12}{'train_accuracy':<18}{'test_accuracy':<18}")
    print("-" * 48)
    for depth, train_acc, test_acc in rows:
        print(f"{depth:<12}{train_acc:<18.4f}{test_acc:<18.4f}")

    # Basic interpretation for submission narrative.
    best_depth = max(rows, key=lambda x: x[2])[0]
    print("\nInterpretation:")
    print(
        "- Depth 1 usually underfits (low train and test accuracy). "
        "Depth 20 often overfits (very high train, weaker test)."
    )
    print(
        f"- In this run, depth {best_depth} gives the strongest test performance, "
        "which best balances fit and generalization."
    )


if __name__ == "__main__":
    print_results()

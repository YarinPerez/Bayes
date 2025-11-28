"""
Core comparison logic for Naive Bayes implementations.

Loads data, runs both NumPy and scikit-learn implementations,
and computes comprehensive metrics for comparison.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.naive_bayes_numpy import train_and_predict_numpy
from src.naive_bayes_sklearn import train_and_predict_sklearn


def load_dataset(test_size=0.25, random_state=42):
    """
    Load and split Iris dataset.

    Args:
        test_size: Proportion of test set (default 0.25)
        random_state: Random seed for reproducibility (default 42)

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test


def calculate_metrics(y_true, y_pred, implementation_name=""):
    """
    Calculate comprehensive metrics for predictions.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        implementation_name: Name of implementation (for reference)

    Returns:
        Dictionary containing metrics
    """
    # Basic accuracy
    accuracy = np.mean(y_pred == y_true)

    # Per-class metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    # Error metrics
    mse = np.mean((y_pred - y_true) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_pred - y_true))

    # Misclassification count
    n_misclassified = np.sum(y_pred != y_true)

    return {
        'accuracy': accuracy,
        'precision': precision.tolist(),
        'recall': recall.tolist(),
        'f1': f1.tolist(),
        'confusion_matrix': cm.tolist(),
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'n_misclassified': n_misclassified,
        'n_correct': len(y_true) - n_misclassified,
    }


def run_comparison():
    """
    Run full comparison between NumPy and scikit-learn implementations.

    Returns:
        Dictionary containing all results and metrics
    """
    print("[1/4] Loading dataset...")
    X_train, X_test, y_train, y_test = load_dataset()
    print(f"  [OK] Loaded {len(X_train)} train, {len(X_test)} test samples")

    print("\n[2/4] Running NumPy implementation...")
    y_pred_numpy = train_and_predict_numpy(X_train, y_train, X_test)
    metrics_numpy = calculate_metrics(y_test, y_pred_numpy, "NumPy")
    print(f"  [OK] NumPy accuracy: {metrics_numpy['accuracy']:.4f}")

    print("\n[3/4] Running scikit-learn implementation...")
    y_pred_sklearn, model_sklearn = train_and_predict_sklearn(X_train, y_train, X_test)
    metrics_sklearn = calculate_metrics(y_test, y_pred_sklearn, "scikit-learn")
    print(f"  [OK] sklearn accuracy: {metrics_sklearn['accuracy']:.4f}")

    print("\n[4/4] Comparing predictions...")
    n_agree = np.sum(y_pred_numpy == y_pred_sklearn)
    n_total = len(y_pred_numpy)
    agreement = n_agree / n_total * 100
    print(f"  [OK] Implementations agree on {agreement:.1f}% of predictions")

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred_numpy': y_pred_numpy,
        'y_pred_sklearn': y_pred_sklearn,
        'metrics_numpy': metrics_numpy,
        'metrics_sklearn': metrics_sklearn,
        'model_sklearn': model_sklearn,
        'agreement': agreement,
    }


if __name__ == "__main__":
    results = run_comparison()
    print("\n=== Results ===")
    print(f"NumPy Accuracy: {results['metrics_numpy']['accuracy']:.4f}")
    print(f"sklearn Accuracy: {results['metrics_sklearn']['accuracy']:.4f}")

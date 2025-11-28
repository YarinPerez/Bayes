"""
Naive Bayes implementation using scikit-learn (practical/production-level).

This module uses scikit-learn's built-in Gaussian Naive Bayes classifier,
demonstrating the high-level API approach used in practice.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score


def train_and_predict_sklearn(X_train, y_train, X_test):
    """
    Train scikit-learn implementation and make predictions.

    Args:
        X_train: Training features (n_samples, n_features)
        y_train: Training labels (n_samples,)
        X_test: Test features (n_samples, n_features)

    Returns:
        Tuple of (predicted_labels, trained_model)
    """
    model = GaussianNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return y_pred, model


if __name__ == "__main__":
    # Original script behavior for standalone execution
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    y_pred, model = train_and_predict_sklearn(X_train, y_train, X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Scikit-learn Naive Bayes Accuracy: {accuracy:.4f}")
    print(f"Classification Report:\n{np.bincount(y_test, minlength=3)} actual vs {np.bincount(y_pred, minlength=3)} predicted")
    print("Model priors:", model.class_prior_)

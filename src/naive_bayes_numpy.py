"""
Naive Bayes implementation using NumPy (educational/from-scratch).

This module implements Gaussian Naive Bayes from scratch using NumPy,
demonstrating the mathematical foundations of the algorithm.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


class GaussianNaiveBayesNumPy:
    """Custom Gaussian Naive Bayes implementation using NumPy."""

    def __init__(self):
        """Initialize the classifier."""
        self.classes = None
        self.means = None
        self.stds = None
        self.priors = None

    def fit(self, X_train, y_train):
        """
        Train the classifier on the given data.

        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training labels (n_samples,)
        """
        self.classes = np.unique(y_train)
        n_classes = len(self.classes)
        n_features = X_train.shape[1]

        self.means = np.zeros((n_classes, n_features))
        self.stds = np.zeros((n_classes, n_features))
        self.priors = np.zeros(n_classes)

        for idx, c in enumerate(self.classes):
            X_c = X_train[y_train == c]
            self.means[idx] = X_c.mean(axis=0)
            self.stds[idx] = X_c.std(axis=0) + 1e-8  # Epsilon for stability
            self.priors[idx] = len(X_c) / len(X_train)

        return self

    def predict(self, X_test):
        """
        Make predictions on the given data.

        Args:
            X_test: Test features (n_samples, n_features)

        Returns:
            Predicted labels (n_samples,)
        """
        n_samples = X_test.shape[0]
        y_pred = np.zeros(n_samples, dtype=int)

        for i in range(n_samples):
            posteriors = []
            for c in range(len(self.classes)):
                # Gaussian probability for each feature
                probs = np.prod(1 / (np.sqrt(2 * np.pi) * self.stds[c]) *
                               np.exp(-0.5 * ((X_test[i] - self.means[c]) / self.stds[c])**2))
                posteriors.append(probs * self.priors[c])
            y_pred[i] = self.classes[np.argmax(posteriors)]

        return y_pred


def train_and_predict_numpy(X_train, y_train, X_test):
    """
    Train NumPy implementation and make predictions.

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features

    Returns:
        Predicted labels for test data
    """
    model = GaussianNaiveBayesNumPy()
    model.fit(X_train, y_train)
    return model.predict(X_test)


if __name__ == "__main__":
    # Original script behavior for standalone execution
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    y_pred = train_and_predict_numpy(X_train, y_train, X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"NumPy Naive Bayes Accuracy: {accuracy:.4f}")
    print(f"Classification Report:\n{np.bincount(y_test, minlength=3)} actual vs {np.bincount(y_pred, minlength=3)} predicted")

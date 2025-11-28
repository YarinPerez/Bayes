"""
Visualization module for comparing predictions using dimensionality reduction.

Generates 2D visualizations using PCA, LDA, and t-SNE to show prediction differences.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from pathlib import Path


def get_misclassified_indices(y_true, y_pred):
    """
    Get indices of misclassified samples.

    Args:
        y_true: True labels
        y_pred: Predicted labels

    Returns:
        Boolean array where True indicates misclassification
    """
    return y_pred != y_true


def plot_2d_projection(X_test, y_true, y_pred, reducer, title, save_path):
    """
    Create 2D scatter plot with dimensionality reduction.

    Args:
        X_test: Test features
        y_true: True labels
        y_pred: Predicted labels
        reducer: Fitted dimensionality reducer (PCA or LDA)
        title: Plot title
        save_path: Path to save the figure
    """
    # Transform to 2D
    X_2d = reducer.transform(X_test)

    # Get misclassifications
    is_correct = y_true == y_pred
    is_misclass = ~is_correct

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # Define colors for classes
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green
    class_names = ['Class 0', 'Class 1', 'Class 2']

    # Plot correct predictions (filled circles)
    for class_id in np.unique(y_true):
        mask = (y_true == class_id) & is_correct
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                  c=colors[class_id], label=class_names[class_id],
                  marker='o', s=100, alpha=0.7, edgecolors='black', linewidth=0.5)

    # Plot misclassifications with X markers
    if np.any(is_misclass):
        ax.scatter(X_2d[is_misclass, 0], X_2d[is_misclass, 1],
                  c='red', marker='x', s=150, alpha=0.9, linewidth=2,
                  label='Misclassified')

    ax.set_xlabel('Component 1', fontsize=12)
    ax.set_ylabel('Component 2', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    return str(save_path)


def visualize_pca(X_test, y_true, y_pred_numpy, y_pred_sklearn, output_dir):
    """
    Create PCA visualizations for both implementations.

    Args:
        X_test: Test features
        y_true: True labels
        y_pred_numpy: NumPy predictions
        y_pred_sklearn: sklearn predictions
        output_dir: Directory to save plots

    Returns:
        List of created plot paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fit PCA
    pca = PCA(n_components=2)
    pca.fit(X_test)

    plots = []

    # NumPy implementation
    numpy_path = output_dir / 'pca_numpy.png'
    plot_2d_projection(X_test, y_true, y_pred_numpy, pca,
                      'PCA: NumPy Implementation', numpy_path)
    plots.append(numpy_path)

    # scikit-learn implementation
    sklearn_path = output_dir / 'pca_sklearn.png'
    plot_2d_projection(X_test, y_true, y_pred_sklearn, pca,
                      'PCA: scikit-learn Implementation', sklearn_path)
    plots.append(sklearn_path)

    return plots


def visualize_lda(X_test, y_true, y_pred_numpy, y_pred_sklearn, output_dir):
    """Create LDA visualizations for both implementations."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lda = LinearDiscriminantAnalysis(n_components=2)
    lda.fit(X_test, y_true)
    plots = []
    for name, y_pred in [('numpy', y_pred_numpy), ('sklearn', y_pred_sklearn)]:
        path = output_dir / f'lda_{name}.png'
        plot_2d_projection(X_test, y_true, y_pred, lda,
                          f'LDA: {name.title()} Implementation', path)
        plots.append(path)
    return plots


def visualize_tsne(X_test, y_true, y_pred_numpy, y_pred_sklearn, output_dir):
    """Create t-SNE visualizations for both implementations."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tsne = TSNE(n_components=2, random_state=42, max_iter=1000)
    X_tsne = tsne.fit_transform(X_test)
    plots = []
    for name, y_pred in [('numpy', y_pred_numpy), ('sklearn', y_pred_sklearn)]:
        path = output_dir / f'tsne_{name}.png'
        is_correct = y_true == y_pred
        is_misclass = ~is_correct
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        for class_id in np.unique(y_true):
            mask = (y_true == class_id) & is_correct
            ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], c=colors[class_id],
                      label=f'Class {class_id}', marker='o', s=100, alpha=0.7,
                      edgecolors='black', linewidth=0.5)
        if np.any(is_misclass):
            ax.scatter(X_tsne[is_misclass, 0], X_tsne[is_misclass, 1],
                      c='red', marker='x', s=150, alpha=0.9, linewidth=2,
                      label='Misclassified')
        ax.set_xlabel('t-SNE 1', fontsize=12)
        ax.set_ylabel('t-SNE 2', fontsize=12)
        ax.set_title(f't-SNE: {name.title()} Implementation', fontsize=14,
                    fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        plots.append(path)
    return plots


def visualize_all(results, output_dir='output/plots'):
    """Generate all visualizations (PCA, LDA, t-SNE)."""
    print("\nGenerating visualizations...")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X_test = results['X_test']
    y_test = results['y_test']
    y_pred_numpy = results['y_pred_numpy']
    y_pred_sklearn = results['y_pred_sklearn']
    pca_plots = visualize_pca(X_test, y_test, y_pred_numpy, y_pred_sklearn, output_dir)
    lda_plots = visualize_lda(X_test, y_test, y_pred_numpy, y_pred_sklearn, output_dir)
    tsne_plots = visualize_tsne(X_test, y_test, y_pred_numpy, y_pred_sklearn, output_dir)
    print(f"  [OK] Generated {len(pca_plots)} PCA plots")
    print(f"  [OK] Generated {len(lda_plots)} LDA plots")
    print(f"  [OK] Generated {len(tsne_plots)} t-SNE plots")
    return {
        'pca_numpy': str(pca_plots[0]), 'pca_sklearn': str(pca_plots[1]),
        'lda_numpy': str(lda_plots[0]), 'lda_sklearn': str(lda_plots[1]),
        'tsne_numpy': str(tsne_plots[0]), 'tsne_sklearn': str(tsne_plots[1]),
    }

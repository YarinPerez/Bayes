"""
Performance benchmarking module for Naive Bayes implementations.

Measures and compares runtime performance of NumPy vs scikit-learn.
"""

import time
import numpy as np
from src.naive_bayes_numpy import train_and_predict_numpy
from src.naive_bayes_sklearn import train_and_predict_sklearn


def benchmark_numpy(X_train, y_train, X_test, n_runs=5):
    """
    Benchmark NumPy implementation.

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        n_runs: Number of iterations (default 5)

    Returns:
        Dictionary with timing statistics
    """
    train_times = []
    inference_times = []

    for _ in range(n_runs):
        # Measure training time
        start = time.perf_counter()
        train_and_predict_numpy(X_train, y_train, X_test)
        end = time.perf_counter()

        train_times.append((end - start) * 1000)  # Convert to ms

    # Measure inference time separately (more accurate)
    from src.naive_bayes_numpy import GaussianNaiveBayesNumPy

    model = GaussianNaiveBayesNumPy()
    model.fit(X_train, y_train)

    for _ in range(n_runs):
        start = time.perf_counter()
        model.predict(X_test)
        end = time.perf_counter()

        inference_times.append((end - start) * 1000)  # Convert to ms

    return {
        'train_times': train_times,
        'inference_times': inference_times,
        'total_times': [t + i for t, i in zip(train_times, inference_times)],
    }


def benchmark_sklearn(X_train, y_train, X_test, n_runs=5):
    """
    Benchmark scikit-learn implementation.

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        n_runs: Number of iterations (default 5)

    Returns:
        Dictionary with timing statistics
    """
    train_times = []
    inference_times = []

    from sklearn.naive_bayes import GaussianNB

    for _ in range(n_runs):
        # Measure training time
        model = GaussianNB()

        start = time.perf_counter()
        model.fit(X_train, y_train)
        end = time.perf_counter()

        train_times.append((end - start) * 1000)  # Convert to ms

        # Measure inference time
        start = time.perf_counter()
        model.predict(X_test)
        end = time.perf_counter()

        inference_times.append((end - start) * 1000)  # Convert to ms

    return {
        'train_times': train_times,
        'inference_times': inference_times,
        'total_times': [t + i for t, i in zip(train_times, inference_times)],
    }


def calculate_statistics(times):
    """
    Calculate statistics for timing data.

    Args:
        times: List of timing measurements

    Returns:
        Dictionary with mean, std, min, max
    """
    return {
        'mean': np.mean(times),
        'std': np.std(times),
        'min': np.min(times),
        'max': np.max(times),
    }


def calculate_speedup(time_numpy, time_sklearn):
    """
    Calculate speedup factor.

    Args:
        time_numpy: NumPy timing (ms)
        time_sklearn: sklearn timing (ms)

    Returns:
        Speedup factor (sklearn / numpy)
    """
    if time_numpy == 0:
        return 0
    return time_sklearn / time_numpy


def run_benchmarks(X_train, y_train, X_test, n_runs=5):
    """
    Run complete benchmarking suite.

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        n_runs: Number of iterations per benchmark (default 5)

    Returns:
        Dictionary with comprehensive timing results
    """
    print("\nBenchmarking implementations (5 runs each)...")

    print("  NumPy implementation...", end='', flush=True)
    numpy_times = benchmark_numpy(X_train, y_train, X_test, n_runs)
    print(" [OK]")

    print("  scikit-learn implementation...", end='', flush=True)
    sklearn_times = benchmark_sklearn(X_train, y_train, X_test, n_runs)
    print(" [OK]")

    # Calculate statistics
    numpy_train_stats = calculate_statistics(numpy_times['train_times'])
    numpy_inference_stats = calculate_statistics(numpy_times['inference_times'])
    numpy_total_stats = calculate_statistics(numpy_times['total_times'])

    sklearn_train_stats = calculate_statistics(sklearn_times['train_times'])
    sklearn_inference_stats = calculate_statistics(sklearn_times['inference_times'])
    sklearn_total_stats = calculate_statistics(sklearn_times['total_times'])

    # Calculate speedups (sklearn / numpy)
    speedup_train = calculate_speedup(numpy_train_stats['mean'], sklearn_train_stats['mean'])
    speedup_inference = calculate_speedup(numpy_inference_stats['mean'], sklearn_inference_stats['mean'])
    speedup_total = calculate_speedup(numpy_total_stats['mean'], sklearn_total_stats['mean'])

    # Display speedup info
    if speedup_total < 1:
        print(f"  scikit-learn is {1/speedup_total:.2f}x faster overall")
    else:
        print(f"  scikit-learn is {speedup_total:.2f}x faster overall")

    return {
        'numpy': {
            'train': numpy_train_stats,
            'inference': numpy_inference_stats,
            'total': numpy_total_stats,
        },
        'sklearn': {
            'train': sklearn_train_stats,
            'inference': sklearn_inference_stats,
            'total': sklearn_total_stats,
        },
        'speedup': {
            'train': speedup_train,
            'inference': speedup_inference,
            'total': speedup_total,
        },
    }

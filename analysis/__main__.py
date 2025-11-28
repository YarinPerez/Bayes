"""
Main entry point for Naive Bayes analysis tool.

Usage:
    uv run python -m analysis
"""

import sys
import traceback

from analysis.comparison import run_comparison
from analysis.visualizer import visualize_all
from analysis.benchmarker import run_benchmarks
from analysis.reporter import generate_report


def main():
    """Orchestrate the complete analysis pipeline."""
    print("=" * 60)
    print("Naive Bayes Implementation Analysis Tool")
    print("=" * 60)

    try:
        # Phase 1: Run comparison and get metrics
        print("\n[PHASE 1/4] Running comparison...")
        results = run_comparison()

        # Phase 2: Generate visualizations
        print("\n[PHASE 2/4] Generating visualizations...")
        visualize_all(results)

        # Phase 3: Run benchmarks
        print("\n[PHASE 3/4] Running performance benchmarks...")
        benchmarks = run_benchmarks(
            results['X_train'],
            results['y_train'],
            results['X_test'],
            n_runs=5
        )

        # Phase 4: Generate report
        print("\n[PHASE 4/4] Generating analysis report...")
        report_path = generate_report(results, benchmarks)

        # Summary
        print("\n" + "=" * 60)
        print("Analysis Complete!")
        print("=" * 60)

        print("\nResults Summary:")
        print(f"  NumPy Accuracy:     {results['metrics_numpy']['accuracy']:.4f}")
        print(f"  sklearn Accuracy:   {results['metrics_sklearn']['accuracy']:.4f}")
        print(f"  Implementation Agreement: {results['agreement']:.1f}%")

        print("\nGenerated Files:")
        print(f"  Report: {report_path}")
        print(f"  Plots:  output/plots/")
        print("    - pca_numpy.png")
        print("    - pca_sklearn.png")
        print("    - lda_numpy.png")
        print("    - lda_sklearn.png")

        print("\n" + "=" * 60)
        print("See docs/analysis_report.md for complete analysis")
        print("=" * 60 + "\n")

        return 0

    except ImportError as e:
        print(f"\n[ERROR] Import Error: {e}", file=sys.stderr)
        print("\nMake sure to run: uv sync", file=sys.stderr)
        traceback.print_exc()
        return 1

    except Exception as e:
        print(f"\n[ERROR] Error: {e}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

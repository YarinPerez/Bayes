# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a machine learning educational project demonstrating **Gaussian Naive Bayes classification**. It contains two implementations of the same algorithm:
- **naive_bayes_numpy.py**: From-scratch implementation using NumPy showing mathematical foundations
- **naive_bayes_sklearn.py**: Practical implementation using scikit-learn's built-in classifier

Both implementations train and evaluate on the Iris dataset with a 75/25 train/test split.

## Common Development Commands

### Running the Original Implementations

```bash
# Run NumPy implementation (shows mathematical approach)
python src/naive_bayes_numpy.py

# Run scikit-learn implementation (shows high-level approach)
python src/naive_bayes_sklearn.py
```

### Running the Analysis Tool (UV Environment)

```bash
# First time: sync dependencies and create virtual environment
uv sync

# Run the full analysis and comparison
uv run python -m analysis

# Run individual modules (if needed)
uv run python -m analysis.comparison
uv run python -m analysis.visualizer
uv run python -m analysis.benchmarker
```

### Environment Setup with UV

The project uses **UV** as the package manager for the analysis module:

```bash
# Create or update the UV environment
uv sync

# Run commands in UV environment
uv run python <script.py>
uv run python -m <module>
```

Configuration is in `pyproject.toml`. Dependencies are locked in `uv.lock`.

### Dependencies

**Core (Original)**:
- NumPy
- scikit-learn

**Analysis Tool (UV)**:
- numpy >= 1.21.0
- scikit-learn >= 1.0.0
- matplotlib >= 3.5.0
- pandas >= 1.3.0 (optional)

## Architecture and Design

### Comparative Implementation Pattern

The project uses a **comparative approach** to teach machine learning fundamentals:

1. **NumPy Implementation** (Educational Level)
   - Manually computes class statistics: means, standard deviations, and priors
   - Implements prediction using explicit Gaussian probability density formula
   - Shows the mathematical foundation: `P(X_i|C) = (1 / √(2π*σ²)) * exp(-0.5 * ((X_i - μ) / σ)²)`
   - Adds epsilon (`1e-8`) to standard deviations for numerical stability

2. **Scikit-learn Implementation** (Production Level)
   - Uses `GaussianNB` classifier directly
   - Demonstrates the high-level API approach used in practice
   - Same dataset and evaluation methodology as NumPy version

### Key Algorithm Details

**Gaussian Naive Bayes** assumes:
- Features follow a Gaussian (normal) distribution within each class
- Features are conditionally independent given the class label (the "naive" assumption)
- Uses Bayes' theorem to compute class posteriors from feature likelihoods

### Data Pipeline

Both implementations follow the same pipeline:
1. Load Iris dataset (150 samples, 4 features, 3 classes)
2. Stratified train/test split (75% train, 25% test with `random_state=42`)
3. Train the classifier on training data
4. Evaluate using accuracy metric and class distribution

The use of `random_state=42` and `stratify=y` ensures:
- Reproducible results across runs
- Balanced class representation in train/test sets

## File Organization

### Original Code Structure

```
src/
├── naive_bayes_numpy.py   # Custom implementation with NumPy
└── naive_bayes_sklearn.py # Implementation using scikit-learn
```

### Analysis Module Structure

```
analysis/                   # Analysis tool package
├── __init__.py            # Package initialization
├── __main__.py            # Entry point (run with: uv run python -m analysis)
├── comparison.py          # Load data, run models, compute metrics
├── visualizer.py          # PCA/LDA 2D visualizations
├── benchmarker.py         # Runtime performance measurement
└── reporter.py            # Generate analysis report (markdown)

output/                     # Generated outputs
└── plots/                  # Saved visualization plots
    ├── pca_numpy.png
    ├── pca_sklearn.png
    ├── lda_numpy.png
    ├── lda_sklearn.png
    └── comparison.png

docs/
├── PRD.md                 # Product requirements document
├── PLANNING.md            # Technical planning and architecture
├── TASKS.md               # Task checklist for implementation
└── analysis_report.md     # Generated analysis report
```

## Analysis Module Architecture

The analysis tool is a modular package designed to compare NumPy and scikit-learn Naive Bayes implementations:

### Module Design

**Constraint**: Each module is ≤200 lines to enforce modularity and clarity.

1. **comparison.py** - Core comparison logic
   - Load Iris dataset with consistent split (random_state=42, stratified)
   - Execute both implementations on same data
   - Calculate metrics: accuracy, precision, recall, F1, MSE, RMSE, MAE
   - Compare predictions side-by-side

2. **visualizer.py** - Dimensionality reduction and plotting
   - PCA (unsupervised): 2D projection showing variance structure
   - LDA (supervised): 2D projection showing class separation
   - Mark correct predictions as circles, errors as X/triangles
   - Generate separate plots for each implementation
   - Create combined comparison figure

3. **benchmarker.py** - Performance measurement
   - Time both implementations (training + inference)
   - Run multiple iterations for statistical significance
   - Calculate mean, std, speedup factor
   - Report timing breakdown

4. **reporter.py** - Report generation
   - Format metrics into markdown tables
   - Create executive summary with key findings
   - Reference generated plots
   - Include accuracy comparison, error analysis, runtime comparison

5. **__main__.py** - Orchestration layer
   - Load dataset → Run models → Calculate metrics → Benchmark → Visualize → Report
   - Handle errors gracefully
   - Print progress to console

### Data Pipeline

```
Iris Dataset (150 samples)
    ↓
Train/Test Split (75/25, stratified, seed=42)
    ↓
[NumPy Model] ───────────┐     ┌──────────→ Comparison
[sklearn Model] ─────────┤────→ Metrics
    ↓                    │     └──────────→ Benchmarks
Predictions (both)       ↓
    ├──→ PCA 2D plot
    ├──→ LDA 2D plot
    ├──→ Runtime comparison
    └──→ analysis_report.md
```

## Implementation Phases

The analysis module is implemented in phases documented in `docs/TASKS.md` and `docs/PLANNING.md`:

1. **Phase 1**: Project setup (pyproject.toml, directories)
2. **Phase 2**: Source code refactoring (make importable)
3. **Phase 3**: comparison.py implementation
4. **Phase 4**: visualizer.py implementation (PCA/LDA)
5. **Phase 5**: benchmarker.py implementation
6. **Phase 6**: reporter.py implementation
7. **Phase 7**: __main__.py orchestration
8. **Phase 8**: Testing and validation

## Technical Notes

### Key Design Decisions

- **PCA vs LDA**: Both 2D projections are computed to show different perspectives
  - PCA: unsupervised, shows variance structure
  - LDA: supervised, shows discriminative features

- **Error Metrics**: MSE calculated on numeric class labels (0,1,2) for comparison

- **Timing**: Uses `time.perf_counter()` for high-resolution measurement; runs 5 iterations by default

- **Data Consistency**: Both implementations use identical splits and random seed for fair comparison

### Module Constraints

- **Max 200 lines per module**: Forces modular design and separation of concerns
- **Single package namespace**: All functionality accessible via `import analysis`
- **No external data files**: Uses sklearn's built-in Iris dataset

## Notes for Development

- Both original implementations evaluate on the same test set for direct comparison
- The analysis tool imports existing implementations rather than modifying them
- Output plots are saved to `output/plots/` and referenced in generated report
- `docs/` contains planning documents (PRD.md, PLANNING.md, TASKS.md) and generated analysis report
- All dependencies managed via UV; see `pyproject.toml` for configuration

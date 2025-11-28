# Naive Bayes Analysis & Comparison Tool

A comprehensive Python tool for comparing NumPy (educational) and scikit-learn (production) implementations of Gaussian Naive Bayes. This tool performs side-by-side evaluation, generates 2D visualizations using PCA and LDA, benchmarks runtime performance, and creates detailed analysis reports.

## Features

- **Implementation Comparison**: Execute both NumPy and scikit-learn Naive Bayes implementations on identical test data
- **Visual Analysis**: 2D projections using three dimensionality reduction methods:
  - **PCA** (unsupervised, variance-based)
  - **LDA** (supervised, class-separation)
  - **t-SNE** (nonlinear, probability-based)
- **Performance Benchmarking**: Runtime comparison with statistical analysis (mean, std, min, max)
- **Comprehensive Metrics**: Accuracy, precision, recall, F1-score, confusion matrices, MSE, RMSE, MAE
- **Automated Reporting**: Generate markdown reports with formatted tables and analysis
- **100% Agreement Validation**: Verify that both implementations produce identical predictions

## Project Structure

```
Bayes/
├── src/
│   ├── __init__.py
│   ├── naive_bayes_numpy.py      # Educational NumPy implementation
│   └── naive_bayes_sklearn.py    # scikit-learn wrapper
├── analysis/
│   ├── __init__.py
│   ├── __main__.py               # Entry point & orchestration (82 lines)
│   ├── comparison.py             # Data loading & metrics (128 lines)
│   ├── visualizer.py             # 2D visualizations (189 lines)
│   ├── benchmarker.py            # Performance benchmarking (188 lines)
│   └── reporter.py               # Report generation (158 lines)
├── output/
│   └── plots/                    # Generated PNG visualizations
├── docs/
│   ├── PRD.md                    # Product Requirements Document
│   ├── PLANNING.md               # Technical Architecture
│   ├── TASKS.md                  # Implementation Checklist
│   ├── CLAUDE.md                 # Project Documentation
│   └── analysis_report.md        # Generated Analysis Report
├── pyproject.toml                # UV package configuration
├── uv.lock                       # Locked dependencies
├── .gitignore                    # Python project defaults
└── README.md                     # This file
```

## Requirements

- Python >= 3.8
- numpy >= 1.21.0
- scikit-learn >= 1.0.0
- matplotlib >= 3.5.0

## Installation

Using UV (recommended):

```bash
# Create and sync environment
uv sync

# Activate environment
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows
```

Using pip:

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

```bash
# Run full analysis pipeline
uv run python -m analysis
```

This will:
1. Load the Iris dataset
2. Train both NumPy and scikit-learn implementations
3. Generate 4 visualization plots (PCA & LDA for each)
4. Benchmark both implementations (5 runs each)
5. Generate comprehensive markdown report

### Run Individual Implementations

```bash
# NumPy implementation
python src/naive_bayes_numpy.py

# scikit-learn implementation
python src/naive_bayes_sklearn.py
```

### Generated Output

After running `uv run python -m analysis`, you'll find:

**Visualizations** (`output/plots/`):
- `pca_numpy.png` - PCA (unsupervised) of NumPy predictions
- `pca_sklearn.png` - PCA (unsupervised) of scikit-learn predictions
- `lda_numpy.png` - LDA (supervised) of NumPy predictions
- `lda_sklearn.png` - LDA (supervised) of scikit-learn predictions
- `tsne_numpy.png` - t-SNE (nonlinear) of NumPy predictions
- `tsne_sklearn.png` - t-SNE (nonlinear) of scikit-learn predictions

**Report** (`docs/analysis_report.md`):
- Dataset information (samples, features, classes)
- Accuracy metrics (per-class precision, recall, F1)
- Error analysis (MSE, RMSE, MAE, misclassifications)
- Runtime performance (training, inference, total time)
- Visual references and conclusions

## Code Organization

### `comparison.py` (128 lines)
Core comparison logic:
- `load_dataset()` - Load and split Iris dataset (75/25, stratified, random_state=42)
- `calculate_metrics()` - Compute accuracy, precision, recall, F1, MSE, RMSE, MAE
- `run_comparison()` - Orchestrate both implementations and return results

### `visualizer.py` (188 lines)
2D visualization using dimensionality reduction:
- `visualize_pca()` - Unsupervised PCA (variance-based) visualization
- `visualize_lda()` - Supervised LDA (class-separation) visualization
- `visualize_tsne()` - Nonlinear t-SNE visualization
- `plot_2d_projection()` - Generic 2D scatter plot with correct/incorrect markers
- `visualize_all()` - Generate all visualizations

**Dimensionality Reduction Methods**:
- **PCA**: Preserves global structure, finds directions of maximum variance
- **LDA**: Uses class labels, maximizes class separation
- **t-SNE**: Nonlinear, excellent for clustering visualization, uses KL divergence

**Plot Symbols** (consistent across all methods):
- **Circles (o)** - Correct predictions
- **X markers** - Misclassified samples
- **Colors** - True class labels (blue=0, orange=1, green=2)

### `benchmarker.py` (188 lines)
Performance measurement and comparison:
- `benchmark_numpy()` - Time NumPy implementation (5+ runs)
- `benchmark_sklearn()` - Time scikit-learn implementation (5+ runs)
- `run_benchmarks()` - Complete benchmarking suite with statistics
- `calculate_speedup()` - Compute speedup factors

**Measured Metrics**:
- Training time (ms)
- Inference time (ms)
- Total time (ms)
- Mean, std, min, max for each

### `reporter.py` (158 lines)
Markdown report generation:
- `generate_header()` - Report title and timestamp
- `generate_dataset_section()` - Dataset summary
- `generate_accuracy_section()` - Accuracy metrics table
- `generate_error_section()` - Error metrics table
- `generate_runtime_section()` - Performance comparison table
- `generate_visual_section()` - Plot references
- `generate_conclusion_section()` - Summary and recommendations
- `generate_report()` - Orchestrate all sections

### `__main__.py` (82 lines)
Entry point and pipeline orchestration:
- `main()` - Execute full pipeline with error handling
- Progress reporting to console
- Output management and validation

## Example Output

### Accuracy Metrics
```
| Metric | NumPy | scikit-learn |
|---|---|---|
| Overall Accuracy | 0.9211 | 0.9211 |
| Class 0 Precision | 1.0000 | 1.0000 |
| Class 1 Recall | 0.9231 | 0.9231 |
| Class 2 F1-Score | 0.8800 | 0.8800 |
```

### Runtime Performance
```
| Phase | NumPy | scikit-learn |
|---|---|---|
| Training (mean±std) | 1.09±0.05 ms | 0.58±0.19 ms |
| Inference (mean±std) | 0.92±0.24 ms | 0.14±0.05 ms |
| Total (mean±std) | 2.01±0.21 ms | 0.73±0.22 ms |
```

## Architecture Highlights

### Modular Design
- Each module has a clear, single responsibility
- All modules ≤200 lines for readability
- Reusable functions with comprehensive docstrings

### Data Consistency
- Both implementations use identical data splits
- Fixed random_state=42 for reproducibility
- Stratified 75/25 train/test split

### Cross-Platform Compatibility
- Windows cp1252 encoding compatibility (ASCII output)
- UTF-8 file encoding for markdown reports
- Relative path handling for output directories

### Error Handling
- Graceful exception handling in main pipeline
- Helpful error messages for missing dependencies
- Proper exit codes for automation

## Development

### Testing
The tool includes built-in validation:
- All modules import successfully
- Dataset loads correctly
- Both implementations execute
- Metrics calculate accurately
- Visualizations generate without errors
- Reports write to disk correctly

### Code Quality
- PEP 8 compliant formatting
- Comprehensive docstrings on all functions
- Type hints in function signatures
- Clear variable naming

### Extending the Tool
To add new features:
1. Add functions to relevant modules
2. Update `analysis/__main__.py` to call new functions
3. Update `docs/TASKS.md` with changes
4. Run `uv run python -m analysis` to test

## Analysis Results

### 1. Dataset Information

| Metric | Value |
|--------|-------|
| Dataset | Iris |
| Total Samples | 150 |
| Training Samples | 112 |
| Test Samples | 38 |
| Number of Features | 4 |
| Number of Classes | 3 |

### 2. Accuracy Metrics

| Metric | NumPy | scikit-learn |
|--------|-------|--------------|
| Overall Accuracy | 0.9211 | 0.9211 |
| Class 0 Precision | 1.0000 | 1.0000 |
| Class 1 Precision | 0.8571 | 0.8571 |
| Class 2 Precision | 0.9167 | 0.9167 |
| Class 0 Recall | 1.0000 | 1.0000 |
| Class 1 Recall | 0.9231 | 0.9231 |
| Class 2 Recall | 0.8462 | 0.8462 |
| Class 0 F1-Score | 1.0000 | 1.0000 |
| Class 1 F1-Score | 0.8889 | 0.8889 |
| Class 2 F1-Score | 0.8800 | 0.8800 |

**Agreement**: 100.0%

### 3. Error Analysis

| Metric | NumPy | scikit-learn |
|--------|-------|--------------|
| MSE (Avg Error²) | 0.0789 | 0.0789 |
| RMSE | 0.2810 | 0.2810 |
| MAE | 0.0789 | 0.0789 |
| Misclassifications | 3 | 3 |
| Correct Predictions | 35 | 35 |

### 4. Runtime Performance

| Phase | NumPy | scikit-learn |
|-------|-------|--------------|
| Training (mean±std) | 0.68±0.04 ms | 0.39±0.16 ms |
| Inference (mean±std) | 0.60±0.02 ms | 0.09±0.02 ms |
| Total (mean±std) | 1.28±0.06 ms | 0.47±0.17 ms |

**Conclusion**: scikit-learn is **2.70x faster**.

### 5. Visual Analysis

Symbols: o = correct, x = misclassified; Colors = true classes

#### PCA (Unsupervised Variance)

**NumPy Implementation:**
![PCA NumPy](output/plots/pca_numpy.png)

**scikit-learn Implementation:**
![PCA scikit-learn](output/plots/pca_sklearn.png)

#### LDA (Supervised Separation)

**NumPy Implementation:**
![LDA NumPy](output/plots/lda_numpy.png)

**scikit-learn Implementation:**
![LDA scikit-learn](output/plots/lda_sklearn.png)

#### t-SNE (Nonlinear)

**NumPy Implementation:**
![t-SNE NumPy](output/plots/tsne_numpy.png)

**scikit-learn Implementation:**
![t-SNE scikit-learn](output/plots/tsne_sklearn.png)

### 6. Conclusions

1. **Accuracy**: identical on test set
2. **Agreement**: 100.0% of predictions match
3. **Trade-offs**: NumPy=educational, scikit-learn=production-optimized
4. **Recommendation**: scikit-learn for production; NumPy for learning

---

## Key Results (Iris Dataset)

- **Overall Accuracy**: 0.9211 (both implementations identical)
- **Training Samples**: 112 (75%)
- **Test Samples**: 38 (25%)
- **Misclassifications**: 3 out of 38
- **Implementation Agreement**: 100% (all predictions match)
- **MSE**: 0.0789
- **RMSE**: 0.2810
- **MAE**: 0.0789
- **Visualizations Generated**: 6 PNG plots (PCA, LDA, t-SNE for each implementation)
- **Performance**: scikit-learn is 2.70x faster than NumPy implementation

## Documentation

- **PRD.md** - Complete product requirements (11K)
- **PLANNING.md** - Technical architecture and design (19K)
- **TASKS.md** - Implementation checklist with 224 tasks (11K)
- **CLAUDE.md** - Project notes and architecture diagrams
- **analysis_report.md** - Auto-generated analysis report

## License

MIT License - See LICENSE file for details

## Notes

### Design Philosophy
- **NumPy Implementation**: Educational reference showing Gaussian Naive Bayes from scratch
- **scikit-learn Implementation**: Production-grade optimized classifier
- **Comparison**: Demonstrates that both achieve identical predictions on Iris dataset

### Performance Insights
- scikit-learn is optimized for efficiency
- NumPy implementation is more readable for learning
- Both implementations are suitable for their respective purposes

### Limitations
- Iris dataset is small (150 samples) - results may vary on larger datasets
- LDA visualization limited to 2 components
- Benchmarking is single-threaded

## Support

For issues or questions, refer to:
1. `docs/PLANNING.md` for architecture details
2. Inline docstrings in source code
3. Generated `docs/analysis_report.md` for analysis results

---

**Generated by**: Naive Bayes Analysis & Comparison Tool
**Last Updated**: November 28, 2025

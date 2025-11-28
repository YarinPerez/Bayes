# Implementation Planning Document

This document outlines the technical planning and architectural decisions for implementing the Naive Bayes Analysis & Comparison Tool.

---

## 1. Executive Summary

**Goal**: Create a modular Python package that compares NumPy and scikit-learn Naive Bayes implementations through visualization, benchmarking, and statistical analysis.

**Key Constraints**:
- Each module must be ≤200 lines
- Must run in UV virtual environment
- Must be executable as a Python module
- Must generate comprehensive analysis report

**Timeline**: ~4-6 hours for complete implementation

---

## 2. Architecture Overview

### 2.1 High-Level Design

```
┌─────────────────────────────────────────────────────┐
│                  analysis/__main__.py               │
│              (Orchestration Layer)                  │
└─────────────────────────────────────────────────────┘
           │           │           │           │
           ▼           ▼           ▼           ▼
    ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
    │comparison│ │visualizer│ │benchmark │ │ reporter │
    │   .py    │ │   .py    │ │   er.py  │ │   .py    │
    └──────────┘ └──────────┘ └──────────┘ └──────────┘
           │           │           │           │
           └───────────┴───────────┴───────────┘
                       ▼
              ┌─────────────────┐
              │  src/naive_*    │
              │ (Existing Code) │
              └─────────────────┘
```

### 2.2 Module Responsibilities

| Module | Responsibility | Max Lines |
|--------|---------------|-----------|
| `comparison.py` | Load data, run models, calculate metrics | 200 |
| `visualizer.py` | PCA/LDA plots, error visualization | 200 |
| `benchmarker.py` | Time measurements, statistics | 200 |
| `reporter.py` | Generate markdown report | 200 |
| `__main__.py` | Orchestrate all components | 200 |

### 2.3 Data Flow

```
1. Load Iris Dataset (comparison.py)
          ↓
2. Split Train/Test (75/25, stratified, seed=42)
          ↓
3. Train & Predict (both NumPy and sklearn)
          ↓
    ┌─────┴─────┬──────────┬──────────┐
    ▼           ▼          ▼          ▼
  Metrics   Visuals   Benchmarks   Report
    │           │          │          │
    └───────────┴──────────┴──────────┘
                  ▼
          Output Files Generated
```

---

## 3. Detailed Module Design

### 3.1 comparison.py

**Purpose**: Core comparison logic and metric calculation

**Key Functions**:
```python
load_dataset() -> tuple
    Returns: (X_train, X_test, y_train, y_test)

run_numpy_model(X_train, y_train, X_test) -> np.ndarray
    Returns: predictions

run_sklearn_model(X_train, y_train, X_test) -> np.ndarray
    Returns: predictions

calculate_accuracy(y_true, y_pred) -> float
    Returns: accuracy score

calculate_per_class_metrics(y_true, y_pred) -> dict
    Returns: {class_id: {precision, recall, f1}}

calculate_mse(y_true, y_pred) -> float
    Returns: mean squared error

calculate_rmse(y_true, y_pred) -> float
    Returns: root mean squared error

calculate_mae(y_true, y_pred) -> float
    Returns: mean absolute error

compare_predictions(y_true, y_pred_numpy, y_pred_sklearn) -> dict
    Returns: comprehensive metrics for both implementations
```

**Data Structures**:
```python
metrics = {
    'numpy': {
        'accuracy': float,
        'precision_per_class': [float, float, float],
        'recall_per_class': [float, float, float],
        'f1_per_class': [float, float, float],
        'mse': float,
        'rmse': float,
        'mae': float,
        'n_misclassified': int
    },
    'sklearn': { ... }  # Same structure
}
```

**Line Budget**: ~180 lines estimated

---

### 3.2 visualizer.py

**Purpose**: Generate 2D visualizations using PCA and LDA

**Key Functions**:
```python
plot_pca(X_test, y_true, y_pred, title, save_path) -> None
    - Reduce X_test to 2D using PCA
    - Plot correct/incorrect predictions
    - Save to file

plot_lda(X_test, y_true, y_pred, title, save_path) -> None
    - Reduce X_test to 2D using LDA
    - Plot correct/incorrect predictions
    - Save to file

plot_comparison(X_test, y_true, y_pred_numpy, y_pred_sklearn, save_dir) -> None
    - Create 2x2 subplot with all combinations
    - Save combined figure

get_misclassified_indices(y_true, y_pred) -> np.ndarray
    - Return indices where predictions are wrong

visualize_all(X_test, y_true, y_pred_numpy, y_pred_sklearn, output_dir) -> list
    - Generate all plots
    - Return list of file paths
```

**Visualization Design**:

For PCA plots:
- Scatter plot with 2 principal components
- Color by true class (3 colors for Iris)
- Correct predictions: filled circles (○)
- NumPy errors: red X markers (×)
- sklearn errors: red triangle markers (▲)
- Legend showing class names
- Explained variance in axis labels

For LDA plots:
- Scatter plot with 2 linear discriminants
- Same marker scheme as PCA
- Show decision boundaries (optional, if space allows)

**Line Budget**: ~190 lines estimated

---

### 3.3 benchmarker.py

**Purpose**: Measure and compare runtime performance

**Key Functions**:
```python
time_function(func, *args, **kwargs) -> tuple
    Returns: (elapsed_time, result)

benchmark_numpy(X_train, y_train, X_test, n_runs=5) -> dict
    Returns: {
        'train_times': [float, ...],
        'inference_times': [float, ...],
        'total_times': [float, ...],
        'train_mean': float,
        'train_std': float,
        'inference_mean': float,
        'inference_std': float,
        'total_mean': float,
        'total_std': float
    }

benchmark_sklearn(X_train, y_train, X_test, n_runs=5) -> dict
    Returns: Same structure as benchmark_numpy

calculate_statistics(times: list) -> dict
    Returns: {mean, std, min, max}

calculate_speedup(time1, time2) -> float
    Returns: time1 / time2

run_benchmarks(X_train, y_train, X_test, n_runs=5) -> dict
    Returns: {
        'numpy': {...},
        'sklearn': {...},
        'speedup': {train, inference, total},
        'percentage_diff': {train, inference, total}
    }
```

**Timing Strategy**:
- Use `time.perf_counter()` for high-resolution timing
- Run each implementation 5 times (configurable)
- Separate training and inference timing
- Calculate mean, std for statistical significance
- Report speedup as factor (e.g., "2.3x faster")

**Line Budget**: ~170 lines estimated

---

### 3.4 reporter.py

**Purpose**: Generate comprehensive markdown analysis report

**Key Functions**:
```python
format_float(value, decimals=4) -> str
    Format numbers consistently

format_table(headers: list, rows: list) -> str
    Generate markdown table

format_percentage(value: float) -> str
    Format as percentage with sign

generate_header(timestamp: str) -> str
    Generate report title and timestamp

generate_dataset_info(X_train, X_test, y_train, y_test) -> str
    Create dataset summary section

generate_accuracy_section(metrics_numpy, metrics_sklearn) -> str
    Create accuracy comparison table

generate_error_section(errors_numpy, errors_sklearn) -> str
    Create error metrics table

generate_runtime_section(benchmark_results) -> str
    Create runtime performance table

generate_visual_section(plot_files: list) -> str
    Create visualization section with plot references

generate_conclusions(metrics_numpy, metrics_sklearn, benchmarks) -> str
    Generate insights and recommendations

generate_report(metrics, benchmarks, plot_files, output_path) -> bool
    Orchestrate all sections and write to file
```

**Report Template**:
See PRD.md section 10 for complete template

**Line Budget**: ~180 lines estimated

---

### 3.5 __main__.py

**Purpose**: Orchestration and entry point

**Key Functions**:
```python
main() -> None
    1. Print welcome message
    2. Create output directories
    3. Load dataset
    4. Run NumPy model
    5. Run sklearn model
    6. Calculate metrics
    7. Run benchmarks
    8. Generate visualizations
    9. Generate report
    10. Print summary

if __name__ == "__main__":
    main()
```

**Error Handling**:
- Catch import errors (missing dependencies)
- Catch file I/O errors (permissions, disk space)
- Provide helpful error messages
- Exit gracefully with appropriate codes

**Console Output**:
```
Naive Bayes Analysis Tool
=========================

[1/6] Loading dataset...
  ✓ Loaded 150 samples (112 train, 38 test)

[2/6] Training NumPy implementation...
  ✓ Trained in 0.0024s

[3/6] Training scikit-learn implementation...
  ✓ Trained in 0.0018s

[4/6] Calculating metrics...
  ✓ NumPy accuracy: 0.9737
  ✓ sklearn accuracy: 0.9737

[5/6] Running benchmarks (5 runs)...
  ✓ Complete (sklearn 1.3x faster)

[6/6] Generating visualizations and report...
  ✓ Created 5 plots in output/plots/
  ✓ Generated analysis report

Analysis complete! See docs/analysis_report.md
```

**Line Budget**: ~150 lines estimated

---

## 4. Source Code Refactoring Strategy

### 4.1 Current State

Both `naive_bayes_numpy.py` and `naive_bayes_sklearn.py` are standalone scripts that:
1. Load data
2. Train model
3. Predict
4. Print results

### 4.2 Required Changes

**Option A: Minimal Changes (Recommended)**
- Keep existing files as-is
- Import them and call their code within comparison.py
- May need to suppress print statements

**Option B: Refactor into Functions**
- Extract training logic into functions
- Extract prediction logic into functions
- Make reusable by accepting parameters
- Requires modifying existing files

**Decision**: Use Option A initially
- Less invasive
- Preserves original implementations
- Can capture stdout if needed

If Option A has issues, fall back to Option B.

### 4.3 Implementation

```python
# In comparison.py
import sys
from io import StringIO
import src.naive_bayes_numpy as nb_numpy
import src.naive_bayes_sklearn as nb_sklearn

# Option: Capture output
def run_with_captured_output(module):
    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        # Execute module code
        pass
    finally:
        sys.stdout = old_stdout
```

**Alternative**: Refactor existing files to expose functions:
```python
# In src/naive_bayes_numpy.py
def train_and_predict(X_train, y_train, X_test):
    # Existing logic
    return y_pred

if __name__ == "__main__":
    # Keep existing script behavior
    pass
```

---

## 5. Technical Decisions

### 5.1 Dimensionality Reduction

**PCA (Principal Component Analysis)**:
- Use `sklearn.decomposition.PCA`
- Components: 2 (for 2D plot)
- Unsupervised - doesn't use labels
- Shows variance-based structure

**LDA (Linear Discriminant Analysis)**:
- Use `sklearn.discriminant_analysis.LinearDiscriminantAnalysis`
- Components: 2 (for 2D plot)
- Supervised - uses labels
- Shows class separation

Both are fitted on the same test data for consistency.

### 5.2 Error Metrics

**Classification Context**:
- True classes: 0, 1, 2 (Iris species)
- Predictions: 0, 1, 2

**MSE Calculation**:
```python
mse = np.mean((y_pred - y_true) ** 2)
```
This treats class labels as numeric values, which is appropriate for calculating average squared error.

**Interpretation**:
- MSE = 0: Perfect predictions
- MSE > 0: Errors present (magnitude depends on class distance)

### 5.3 Timing Methodology

```python
import time

start = time.perf_counter()
# ... code to time ...
end = time.perf_counter()
elapsed = end - start  # in seconds
```

**Multiple Runs**:
- Run 5 times (default, configurable)
- Discard first run (warm-up) - optional
- Calculate mean and standard deviation
- Report in milliseconds for readability

### 5.4 Plot Styling

**Matplotlib Configuration**:
```python
import matplotlib.pyplot as plt

plt.style.use('default')  # or 'seaborn' if available
plt.rcParams['figure.figsize'] = (10, 8)
plt.rcParams['font.size'] = 10
```

**Color Scheme**:
- Class 0: Blue
- Class 1: Orange
- Class 2: Green
- Errors: Red overlays

**Marker Scheme**:
- Correct: `'o'` (circles)
- NumPy errors: `'x'` (X marks)
- sklearn errors: `'^'` (triangles)

---

## 6. Dependency Management with UV

### 6.1 pyproject.toml Structure

```toml
[project]
name = "bayes-analysis"
version = "0.1.0"
description = "Naive Bayes comparison and analysis tool"
requires-python = ">=3.8"
dependencies = [
    "numpy>=1.21.0",
    "scikit-learn>=1.0.0",
    "matplotlib>=3.5.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

### 6.2 UV Commands

```bash
# Initialize (if needed)
uv init

# Sync dependencies (creates uv.lock)
uv sync

# Run the analysis
uv run python -m analysis

# Or shorter
uv run -m analysis
```

---

## 7. File Organization

### 7.1 Directory Structure

```
Bayes/
├── src/
│   ├── __init__.py                 [NEW - empty or imports]
│   ├── naive_bayes_numpy.py        [EXISTING]
│   └── naive_bayes_sklearn.py      [EXISTING]
├── analysis/                       [NEW]
│   ├── __init__.py                 [NEW - package exports]
│   ├── comparison.py               [NEW - ≤200 lines]
│   ├── visualizer.py               [NEW - ≤200 lines]
│   ├── benchmarker.py              [NEW - ≤200 lines]
│   ├── reporter.py                 [NEW - ≤200 lines]
│   └── __main__.py                 [NEW - ≤200 lines]
├── output/                         [NEW]
│   └── plots/                      [NEW]
│       ├── pca_numpy.png           [GENERATED]
│       ├── pca_sklearn.png         [GENERATED]
│       ├── lda_numpy.png           [GENERATED]
│       ├── lda_sklearn.png         [GENERATED]
│       └── comparison.png          [GENERATED]
├── docs/
│   ├── PRD.md                      [EXISTING]
│   ├── TASKS.md                    [EXISTING]
│   ├── PLANNING.md                 [THIS FILE]
│   └── analysis_report.md          [GENERATED]
├── tests/                          [OPTIONAL]
│   └── test_analysis.py
├── pyproject.toml                  [NEW]
├── uv.lock                         [GENERATED]
├── CLAUDE.md                       [EXISTING]
└── .gitignore                      [NEW - recommended]
```

### 7.2 .gitignore Recommendations

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
.venv/

# UV
.venv/
uv.lock

# Output
output/

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db
```

---

## 8. Risk Management

### 8.1 Potential Issues

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Line count exceeds 200 | Medium | High | Modular design, refactor if needed |
| Import issues with src/ | Medium | Medium | Use proper package structure, test imports |
| Plots don't render correctly | Low | Medium | Test on multiple backends |
| Timing too granular | Low | Low | Use multiple runs, report ms |
| Dependencies not available | Low | High | Standard packages, UV handles this |

### 8.2 Contingency Plans

**If module exceeds 200 lines**:
1. Extract helper functions to separate utilities file
2. Reduce verbosity (compact code without sacrificing readability)
3. Split into sub-modules (e.g., `visualizer/pca.py`, `visualizer/lda.py`)

**If imports fail**:
1. Ensure `__init__.py` files exist
2. Use absolute imports
3. Add src/ to PYTHONPATH if needed

**If matplotlib backend issues**:
1. Use `Agg` backend (non-interactive)
2. Add `plt.switch_backend('Agg')` at import

---

## 9. Testing Strategy

### 9.1 Manual Testing

1. **Clean environment test**:
   ```bash
   rm -rf .venv uv.lock
   uv sync
   uv run python -m analysis
   ```

2. **Output verification**:
   - Check all 5 plots generated
   - Verify analysis_report.md created and readable
   - Inspect plots visually for correctness

3. **Metric validation**:
   - Manually calculate accuracy, compare with output
   - Verify MSE formula: `(1/n) * sum((y_pred - y_true)^2)`
   - Check timing values are reasonable (ms range)

### 9.2 Automated Testing (Optional)

Create `tests/test_analysis.py`:
```python
def test_load_dataset():
    # Test data loading
    pass

def test_metrics_calculation():
    # Test metric functions with known inputs/outputs
    pass

def test_line_count():
    # Verify all modules ≤200 lines
    for module in ['comparison', 'visualizer', 'benchmarker', 'reporter', '__main__']:
        assert count_lines(f'analysis/{module}.py') <= 200
```

---

## 10. Success Metrics

### 10.1 Functional Requirements

- [ ] Single command execution: `uv run python -m analysis`
- [ ] All 5 plots generated successfully
- [ ] Analysis report created with all sections
- [ ] Metrics match manual calculations
- [ ] Timing measurements are consistent across runs

### 10.2 Code Quality Requirements

- [ ] All modules ≤200 lines
- [ ] Proper package structure
- [ ] Docstrings on all functions
- [ ] No hardcoded paths (use pathlib)
- [ ] Clean console output

### 10.3 Performance Requirements

- [ ] Total execution time <10 seconds
- [ ] Plots saved in reasonable quality (≥150 DPI)
- [ ] Report is well-formatted markdown

---

## 11. Implementation Timeline

### Estimated Timeline: 4-6 hours

| Phase | Duration | Tasks |
|-------|----------|-------|
| 1. Setup | 30 min | pyproject.toml, directories, __init__ files |
| 2. Refactor | 30 min | Make src code importable |
| 3. comparison.py | 60 min | All metrics and comparison logic |
| 4. visualizer.py | 60 min | PCA/LDA plots |
| 5. benchmarker.py | 45 min | Timing and statistics |
| 6. reporter.py | 45 min | Report generation |
| 7. __main__.py | 30 min | Orchestration |
| 8. Testing | 45 min | Manual testing, fixes |
| 9. Documentation | 30 min | Update CLAUDE.md, docstrings |
| **Total** | **5.5 hours** | |

---

## 12. Next Steps

1. Review and approve this planning document
2. Begin Phase 1: Project setup
3. Implement modules in order (comparison → visualizer → benchmarker → reporter → main)
4. Test incrementally after each module
5. Generate final deliverables
6. Update documentation

**Ready to begin implementation?**

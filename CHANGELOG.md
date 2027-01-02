# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## 0.5.0 - 2027-01-02

- Require Python 3.14 or later. On earlier Python versions, use 0.4.0 if compatible.
- Minimum runtime dependencies are numpy 2.3.2, scipy 1.16.1, scikit-learn 1.10.0, matplotlib 3.10.7.

### Performance
- Pearson and Spearman distance fits keep one distance per pair, avoiding square
  matrices and triangle indexing during repeated objective evaluations.

### Fixed
- Set `distance_metric="mse"` when using `weight_by_distance=True`.
  Correlation metrics now reject unsupported weights and inputs whose
  pairwise distances are all equal.
- Reject unknown objective names at fit time.
- Compute distance distortion from the fitted embedding for reconstruction
  models even when the distance objective's nonlinearity is disabled.
- Apply `max_iter` to each SciPy start and cap grid refinement per component.
  Inspect each run in `optimizer_info_["starts"]` and the winning index in
  `optimizer_info_["selected_start"]`. Reject conflicting iteration limits,
  TNC and COBYLA. Pass `tol` through to other SciPy solvers.
- Reject unsupported fit arguments such as `sample_weight` in `fit_transform`
  and pipelines. Earlier versions silently fitted an unweighted model.
- For distance fits, `transform()` no longer applies the ridge function when the model was fitted with
  `use_nonlinearity_in_distance=False`. The objective is evaluated on the linear
  projection in that case, so the previous behavior returned an embedding the model
  had never been fitted to, and `distance_distortion(X)` disagreed with
  `evaluate(X)["distance_distortion"]` for the same fitted model. `reconstruct()` now
  uses the same embedding as `transform()`.
- Constructing or fitting a `ProjectionPursuit` (or any optimizer) no longer calls
  `np.random.seed`, so the caller's global NumPy random stream is left untouched.
  Initializations are drawn from private `RandomState` streams; results for a given
  `random_state` are unchanged.
- `loss_curve_` is reset at the start of each `fit()` instead of accumulating the
  values of previous fits.
- `fit()` no longer overwrites the `n_components` hyperparameter when it exceeds the
  number of features. The value actually used is exposed as `n_components_`.

### Added
- `n_components_` fitted attribute.

- Support scikit-learn pipelines, cloning and grid searches through the
  standard estimator interface.
- **New distance_metric parameter** for distance distortion objective
  - `"correlation"`: Pearson correlation (scale-invariant, new default)
  - `"spearman"`: Rank correlation (order-preserving)
  - `"mse"`: Mean squared error (original behavior)

### Changed
- Default `alpha` changed to 0.1 for better out-of-box performance
- Default `distance_metric` is now "correlation"
- Updated examples and documentation for new defaults

## [0.4.0] - 2025-12-21

### Changed
- **Complete modernization of type hints**
  - Updated to modern union syntax (`int | None` instead of `Optional[int]`)
  - Added comprehensive type annotations throughout the entire codebase
  - Enhanced function signatures with complete return type annotations
  - Removed unnecessary `from __future__ import annotations` (Python 3.12+ default)
  - Added proper type hints to test functions and fixtures

- **Comprehensive docstring standardization**
  - Converted all docstrings from NumPy/Sphinx style to Google style
  - Improved consistency and readability across all modules
  - Standardized format with single-line summaries and clear Args/Returns sections
  - Removed redundant type information now handled by type hints

- **Enhanced developer experience**
  - Improved code maintainability through modern Python standards
  - Better IDE support with comprehensive type annotations
  - Consistent documentation style for easier contribution
  - Code quality improvements with zero linting issues

### Technical Details
- All modules updated: core, objectives, optimizers, utils, tests, examples
  - Modernized API requires proper enum usage (no string parameters)
  - Removed deprecated class aliases and backward compatibility code
  - Clean, modern Python 3.12+ codebase with zero legacy cruft
- Sphinx documentation already configured with Furo theme and Napoleon for Google docstrings
- All tests pass with modernized codebase

## [0.3.1] - 2025-09-18

### Changed
- **Minimum Python version raised to 3.10+**
  - Removed support for Python 3.8 and 3.9
  - Updated CI matrix to test Python 3.10, 3.11, 3.12, 3.13
  - Updated documentation and requirements across all files
- **Development improvements**
  - Disabled mypy type checking in CI (requires systematic type design work)
  - Fixed test parameter validation to work with warning filtering
  - Improved Black formatting compliance

## [0.3.0] - 2025-09-18

### Added
- **Free decoder option for reconstruction objective** (`tied_weights=False`)
  - Separate encoder and decoder matrices for better reconstruction
  - Optional L2 regularization on decoder weights (`l2_reg` parameter)
  - New `decoder_weights_` property to access decoder matrix
- **Optional nonlinearity in distance distortion** (`use_nonlinearity_in_distance=False`)
  - Option to use linear projections for distance preservation
  - Better alignment with classical multidimensional scaling
- **Comprehensive Sphinx documentation**
  - Professional documentation site with GitHub Pages deployment
  - Mathematical theory section with LaTeX equations
  - Detailed API reference with auto-generated docstrings
  - Getting started guide and comprehensive examples
  - Automated documentation building via GitHub Actions

### Fixed
- **Normalization handling in optimization**
  - Moved normalization from objective functions to optimizer
  - Eliminates scale invariance and flat directions in optimization
  - Improved convergence behavior and stability
- **Mathematical correctness**
  - Fixed tied-weights reconstruction formula implementation
  - Proper parameter handling for untied weights in optimizer
  - Consistent normalization across all methods

### Changed
- **Enhanced and modernized API**
  - Modern enum-based parameter system
  - New parameters have sensible defaults
  - Improved parameter validation and error messages
- **Updated mathematical formulations in documentation**
  - Clarified tied vs untied weight formulations
  - Fixed notation inconsistencies in README theory section
  - Added comprehensive mathematical theory documentation

### Documentation
- Added complete Sphinx documentation with RTD theme
- GitHub Actions workflow for automatic documentation deployment
- Mathematical equations rendered with MathJax
- Cross-referenced API documentation
- Comprehensive examples and tutorials

## [0.2.0] - 2025-01-30

### Added
- Comprehensive test coverage (88% code coverage, 41 tests)
- CI/CD pipeline with GitHub Actions for Python 3.10-3.13
- Type annotations and mypy support
- Edge case testing and error handling improvements
- Extended visualization capabilities for non-image data
- Robust error handling for small datasets in trustworthiness calculations
- Enhanced visualization comparison functions with dimension validation
- Comprehensive docstrings and code documentation
- Development tools configuration (Black, isort, mypy)

### Fixed
- Fixed import inconsistencies in main projection_pursuit module  
- Fixed optimizer parameter handling in SciPy optimizer
- Fixed trustworthiness calculation edge cases for small datasets (n_neighbors validation)
- Fixed visualization functions for mixed-dimension embeddings
- Fixed test edge cases and improved test robustness
- Fixed code formatting compliance with Black and isort
- Fixed visualization reconstruction plot for general data types

### Changed
- Bumped version to 0.2.0
- Updated project metadata and classifiers in pyproject.toml
- Enhanced error messages and validation throughout codebase
- Improved mathematical implementation robustness
- Updated README with correct Python version requirements (3.10+)
- Enhanced package metadata with development status and audience

### Development
- Added comprehensive test suite covering edge cases
- Set up GitHub Actions CI/CD with full matrix testing
- Added code quality checks (Black, isort, mypy) 
- Improved developer experience with CLAUDE.md documentation
- Enhanced package building and distribution workflows

## [0.1.0] - 2025-01-XX

### Added
- Initial release of pyppur
- Projection pursuit implementation for dimensionality reduction
- Two optimization objectives: distance distortion and reconstruction
- Support for scikit-learn compatible API
- Ridge function autoencoders with tanh activation
- Multiple initialization strategies (PCA + random)
- Comprehensive evaluation metrics (trustworthiness, silhouette, distance distortion)
- Visualization utilities for embeddings and comparisons
- Preprocessing utilities for data standardization
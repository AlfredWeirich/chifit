# Changelog

All notable changes to this project will be documented in this file.

## [0.4.0] - 2026-12-31

### Added
- **Stack-allocated parameter bounds & fixing (`[ParamBound; N]`):**
  - `GenericFitProblem::with_bounds([ParamBound; N])` supporting `ParamBound::Free`, `Lower(min)`, `Upper(max)`, `Interval(min, max)`, `Fixed`, and `FixedAt(val)` with zero heap allocation.
  - Zero-Sized Type `Unbounded` (0 bytes) so unconstrained fits incur no runtime or memory overhead.
  - Cancellation- and overflow-free smooth coordinate transformations (hyperbolic for one-sided bounds, MINUIT sine transform for intervals), plus a bound-aware finite-difference fallback near domain boundaries.
  - Automatic free-subspace Cholesky inversion and `dof = N_data - N_free` adjustment in `fit_statistics()` when parameters are fixed (`std_errors[k] == 0.0`).
  - `BoundError` integrated into `FitError` via `#[from]`.
- **Extended `FitStatistics<N>` & error propagation:**
  - `FitStatistics::correlation()` returning the normalized `N × N` correlation matrix in `[-1.0, 1.0]` (`NaN`-free for fixed parameters).
  - `FitStatistics::chi_squared()` returning total χ² (`reduced_chi_squared * dof`).
  - `FitStatistics::propagate()` and `GenericFitProblem::propagate()` for first-order Gaussian error propagation including off-diagonal covariances, plus `FitStatistics::uncertainty_from_gradient()`.
  - `GenericFitProblem::predict_with_uncertainty()` returning `(y_pred, sigma_pred)` for confidence bands across 1D, 2D, multi-channel, and global models.
- **Relative Weighted Least Squares & residual diagnostics:**
  - `RelativeWeighted` weighting strategy via `GenericFitProblem::with_relative_uncertainties(&sigma_y)` (`covariance_scale = reduced_chi_squared`).
  - `GenericFitProblem::pulls()` on both `Weighted` and `RelativeWeighted`, plus `unweighted_residuals()` and `model()`.
- **Closure-based ad-hoc models:**
  - `FnModel<F>` and `GenericFitProblem::from_fn(x, y, initial_guess, |x, p| ...)` with automatic inference of `X` and `N`.
- **1D Brent-Dekker root / level crossing & FWHM analysis (`X = f64`):**
  - `find_level(target_y, start, end, steps)` (first crossing, zero heap allocation).
  - `find_all_levels(target_y, start, end, steps)` (all crossings in ascending order).
  - `find_fwhm(start, end, steps, baseline)` returning `Option<Fwhm>` via outward flank search from the peak maximum.
- **Examples & tests:**
  - Added `examples/spectroscopy_bounds_fwhm.rs` showcasing `from_fn`, `ParamBound` + `FixedAt`, `RelativeWeighted`, `find_fwhm`, `propagate`, ±2σ confidence bands, and pull residuals.
  - Updated `examples/radioactive_decay.rs`, `examples/optical_fiber.rs`, and `examples/impedance_eis.rs` to use bounds, `propagate`, `pulls`, `correlation`, `find_fwhm`, and `find_all_levels`.
  - Expanded unit, integration, and doc tests covering all new APIs.

### Changed
- **Breaking:** Added `#[non_exhaustive]` to `ProblemError`, `WeightError`, `BoundError`, `StatsError`, `FitError`, `FitStatistics`, `ParamBound`, and `Fwhm` to enable forward-compatible future extensions.
- **Breaking:** Added `FitError::Bound(BoundError)` variant.
- **Breaking:** Added trailing defaulted constraint parameter `C = Unbounded` to `GenericFitProblem<M, X, W, N, C>`.
- Internal crate modularization into `src/lib.rs`, `src/bounds.rs`, and `src/brent.rs` (all public items remain re-exported at the crate root).

## [0.3.4] - 2026-12-17

### Added
- 7-parameter 2D rotated Gaussian surface fitting example (`examples/gaussian_2d.rs`) with interactive 3D plot, heatmaps, contour ellipses, and 1D cross-sections.

### Changed
- Updated crate description, `README.md`, and crate-level docs to highlight 1D, 2D, N-D, and multi-channel/global fitting.

## [0.3.3] - 2026-12-15

### Added
- Two-phase Grid-Search + derivative-free **Brent's method** refinement for 1D extrema (`find_min` and `find_max`).
- Panic-free error handling via `thiserror`: `ProblemError`, `WeightError`, `StatsError`, and unified `FitError` implementing `Display` and `std::error::Error`.
- Comprehensive unit and integration test suite (`tests/fitting_integration.rs`).

## [0.3.2] - 2026-12-14

### Changed
- Switched `examples/radioactive_decay.rs` to native error bars provided by `cartesius 0.3`.

## [0.3.1] - 2026-12-14

### Changed
- Upgraded `cartesius` dev-dependency from `0.2` to `0.3`.

## [0.3.0] - 2026-12-14

### Added
- Generic input domain `FitModel<X, N>` supporting custom `enum` and `struct` inputs for multi-channel, multi-dimensional, and global fitting.
- Complex electrochemical impedance spectroscopy (EIS) multi-channel example (`examples/impedance_eis.rs`).

## [0.2.3] - 2026-12-14

### Added
- Damped sine wave oscillation example (`examples/damped_sine.rs`).
- Detailed Jacobian explanation and intuition section in `README.md`.

## [0.2.2] - 2026-12-13

### Changed
- Minor documentation improvements in `README.md`.

## [0.2.1] - 2026-12-13

### Added
- Dual `MIT` and `Apache-2.0` license files and optical fiber fit preview image in `README.md`.
- Excluded `target/*` from the published crate package.

## [0.2.0] - 2026-12-12

### Added
- Initial release of `chifit`: zero-cost, compile-time-sized (`const N: usize`) Levenberg-Marquardt non-linear least squares fitting on top of `levenberg-marquardt` and `nalgebra`.
- Typestate weighting (`Unweighted` ZST and `Weighted` WLS), automatic central finite-difference Jacobians with optional analytical override, and stack-allocated Cholesky `fit_statistics()`.
- Initial examples: `examples/optical_fiber.rs` and `examples/radioactive_decay.rs`.

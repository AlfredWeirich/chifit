# chifit

![Optical Fiber Fit](https://raw.githubusercontent.com/AlfredWeirich/chifit/master/assets/Optical.png)
![Gauss 2D Fit](https://raw.githubusercontent.com/AlfredWeirich/chifit/master/assets/Gauss_2D.png)
<sub><em>(pictures generated with Cartesius)</em></sub>

[![Crates.io](https://img.shields.io/crates/v/chifit.svg)](https://crates.io/crates/chifit)
[![Docs.rs](https://docs.rs/chifit/badge.svg)](https://docs.rs/chifit)
[![License](https://img.shields.io/crates/l/chifit.svg)](#license)

A generic, zero-cost Levenberg-Marquardt non-linear least squares fitting library for Rust, built on top of [`levenberg-marquardt`](https://crates.io/crates/levenberg-marquardt) and [`nalgebra`](https://crates.io/crates/nalgebra). Supports 1D, 2D, and N-D models (curves, surfaces, and arbitrary domains) as well as coupled multi-channel global fits.

## Features

- **Compile-Time Parameter Sizing (`const N: usize`)**: Parameter vectors (`SVector<f64, N>`) and normal matrices (J<sup>T</sup>J) are stack-allocated with zero heap overhead.
- **Generic Input Domain (`FitModel<X, N>`)**: Use `f64` for standard 1D curve fitting (`FitModel<f64, N>`), or pass any custom `enum` or `struct` for **multi-channel**, **multi-dimensional**, and **global fitting** across coupled datasets.
- **Zero-Cost Weighting (WLS)**: Uses a typestate strategy (`Unweighted`, `Weighted`, and `RelativeWeighted`). `Unweighted` is a Zero-Sized Type (0 bytes) whose scaling methods compile away completely—no branches or redundant multiplications in the solver hot loop.
- **Stack-Allocated Parameter Bounds & Fixing (`[ParamBound; N]`)**: Enforce one-sided bounds (`Lower`, `Upper`), intervals (`Interval(min, max)`), or freeze parameters (`Fixed`, `FixedAt(val)`) with zero heap allocation. Unconstrained fits use a 0-byte `Unbounded` ZST.
- **Ad-Hoc Closure or Struct Models**: Define quick models inline via `GenericFitProblem::from_fn` (`FnModel`), or implement `FitModel<X, N>` with optional analytical `jacobian_row` overrides.
- **Rich Fit Statistics & Error Propagation**: Compute the covariance matrix **C**, normalized correlation matrix **R**, 1σ parameter errors, confidence bands (`predict_with_uncertainty`), full-covariance Gaussian error propagation (`propagate`), and pull residuals (`pulls`).
- **Precise 1D Brent Analysis (`X = f64`)**: Locate global extrema (`find_min` / `find_max`), root/threshold crossings (`find_level` / `find_all_levels`), and peak **FWHM** (`find_fwhm`) via grid bracketing + derivative-free **Brent's method**.
- **Panic-Free Error Handling**: All validation and statistical errors implement `Display` and `std::error::Error` (`ProblemError`, `WeightError`, `BoundError`, `StatsError`, and unified `FitError`).

## Installation

Add `chifit` to your `Cargo.toml`:

```toml
[dependencies]
chifit = "0.4"
```

## Quick Start

### 1. Define a Model

Implement `FitModel<X, N>` for your mathematical function. For standard 1D curve fitting (`X = f64`), here is a 3-parameter exponential decay `N(t) = N₀ · exp(-λ · t) + B`:

```rust
use chifit::nalgebra::{DVector, SVector};
use chifit::{FitModel, GenericFitProblem, LevenbergMarquardt};

struct DecayModel;

impl FitModel<f64, 3> for DecayModel {
    fn eval(&self, t: &f64, p: &SVector<f64, 3>) -> f64 {
        let (n0, lambda, background) = (p[0], p[1], p[2]);
        n0 * (-lambda * *t).exp() + background
    }
    // `jacobian_row` is optional — defaults to central finite differences.
}
```

### 2. Run an Unweighted or Weighted Fit

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let y = DVector::from_vec(vec![102.0, 63.0, 41.0, 28.0, 21.0, 17.0]);
    let sigma_y = y.map(|v| v.sqrt()); // Poisson counting uncertainties

    // Unweighted (zero-cost `Unweighted` ZST):
    let problem = GenericFitProblem::new(DecayModel, t, y, [80.0, 0.5, 10.0])?;

    // Optional: Transition to Weighted Least Squares (WLS):
    let problem = problem.with_uncertainties(&sigma_y)?;

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-10)
        .with_patience(100)
        .minimize(problem);

    if !report.termination.was_successful() {
        return Err(format!("optimization failed: {:?}", report.termination).into());
    }

    // Extract parameter estimates and 1-sigma uncertainties
    let stats = result.fit_statistics()?;
    println!("Reduced chi^2: {:.4} (dof = {})", stats.reduced_chi_squared, stats.dof);

    for (i, (&val, &err)) in result.params().iter().zip(stats.std_errors.iter()).enumerate() {
        println!("p[{i}] = {val:.4} ± {err:.4}");
    }
    Ok(())
}
```

### 3. Quick Closure Models & Parameter Bounds (`from_fn` + `ParamBound`)

For rapid prototyping without defining a model `struct`, pass a closure to `GenericFitProblem::from_fn` and attach stack-allocated bounds or fixed parameters via `with_bounds([ParamBound; N])`:

```rust
use chifit::nalgebra::DVector;
use chifit::{FitError, GenericFitProblem, LevenbergMarquardt, ParamBound};

fn fit_bounded_decay() -> Result<(), FitError> {
    let t = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let y = DVector::from_vec(vec![102.0, 63.0, 41.0, 28.0, 21.0, 17.0]);

    // Types of `t` (&f64) and `p` (&SVector<f64, 3>) are inferred automatically:
    let problem = GenericFitProblem::from_fn(t, y, [80.0, 0.5, 0.0], |t, p| {
        p[0] * (-p[1] * t).exp() + p[2]
    })?
    .with_bounds([
        ParamBound::Lower(0.0),         // N0 >= 0
        ParamBound::Interval(0.0, 5.0), // 0 <= lambda <= 5
        ParamBound::FixedAt(12.0),      // freeze calibrated background B = 12.0
    ])?;

    let (result, _report) = LevenbergMarquardt::new().minimize(problem);
    let stats = result.fit_statistics()?; // dof = 6 - 2 free params = 4, std_errors[2] == 0.0

    // Full-covariance Gaussian error propagation for half-life t_1/2 = ln(2) / lambda:
    if let Some((half_life, err)) = result.propagate(&stats, |p| std::f64::consts::LN_2 / p[1]) {
        println!("t_1/2 = {half_life:.3} ± {err:.3}");
    }
    Ok(())
}
```

## Multi-Channel & Global Fitting

Because `FitModel<X, N>` is generic over the input type `X`, each observation can carry metadata identifying which channel, observable, or dataset it belongs to. This allows rows of the Jacobian matrix **J** to have different mathematical forms or sparse zero entries while sharing parameters across channels.

### Example: Fitting Coupled Real & Imaginary Channels

Consider electrochemical impedance spectroscopy of a parallel RC circuit (`p = [R, C]`), where each angular frequency `ω` produces two coupled observables with distinct formulas:

- **Real part:** `Re(ω) = R / (1 + (ω · R · C)²)`
- **Imaginary part:** `Im(ω) = -ω · R² · C / (1 + (ω · R · C)²)`

```rust
use chifit::nalgebra::{DVector, SVector};
use chifit::{FitModel, GenericFitProblem, LevenbergMarquardt};

#[derive(Clone, Copy)]
enum ImpedanceChannel {
    Real(f64), // angular frequency ω
    Imag(f64), // angular frequency ω
}

struct RcImpedanceModel;

impl FitModel<ImpedanceChannel, 2> for RcImpedanceModel {
    fn eval(&self, x: &ImpedanceChannel, p: &SVector<f64, 2>) -> f64 {
        let (r, c) = (p[0], p[1]);
        match *x {
            ImpedanceChannel::Real(omega) => {
                let denom = 1.0 + (omega * r * c).powi(2);
                r / denom
            }
            ImpedanceChannel::Imag(omega) => {
                let denom = 1.0 + (omega * r * c).powi(2);
                -(omega * r * r * c) / denom
            }
        }
    }
}

fn fit_impedance() -> Result<(), Box<dyn std::error::Error>> {
    let frequencies = [10.0, 100.0, 1_000.0, 10_000.0];
    let mut x_data = Vec::new();
    let mut y_data = Vec::new();

    // True values: R = 100.0 Ω, C = 1.0 µF
    let true_p = SVector::from([100.0, 1e-6]);
    for &w in &frequencies {
        let re = ImpedanceChannel::Real(w);
        let im = ImpedanceChannel::Imag(w);
        x_data.push(re);
        y_data.push(RcImpedanceModel.eval(&re, &true_p));
        x_data.push(im);
        y_data.push(RcImpedanceModel.eval(&im, &true_p));
    }

    // `X = ImpedanceChannel` and `N = 2` are inferred automatically
    let problem = GenericFitProblem::new(
        RcImpedanceModel,
        x_data,
        DVector::from_vec(y_data),
        [80.0, 2e-6],
    )?;

    let (result, report) = LevenbergMarquardt::new().minimize(problem);
    if !report.termination.was_successful() {
        return Err(format!("optimization failed: {:?}", report.termination).into());
    }
    println!("Fitted R = {:.2} Ω, C = {:.3e} F", result.params()[0], result.params()[1]);
    Ok(())
}
```

The same pattern extends directly to **multi-dimensional surfaces** (`X = (f64, f64)`) and **global fitting** (`X = DatasetId(f64)`), where dataset-specific parameters naturally produce `0.0` entries in the Jacobian rows of other datasets.

## Providing an Analytical Jacobian

For performance-critical fits or models with steep gradients, override `jacobian_row` to avoid `2N` extra model evaluations per data point:

```rust
impl FitModel<f64, 3> for DecayModel {
    fn eval(&self, t: &f64, p: &SVector<f64, 3>) -> f64 {
        p[0] * (-p[1] * *t).exp() + p[2]
    }

    fn jacobian_row(&self, t: &f64, p: &SVector<f64, 3>) -> Option<[f64; 3]> {
        let t = *t;
        let e = (-p[1] * t).exp();
        Some([
            e,             // d/dN0
            -p[0] * t * e, // d/dlambda
            1.0,           // d/dB
        ])
    }
}
```

## Understanding the Jacobian Matrix

To minimize the error between your model and the measured data, the Levenberg-Marquardt algorithm needs to know **which direction** and **how far** to adjust each parameter. That is the job of the **Jacobian matrix** (**J**).

You can think of **J** as a sensitivity table with one row per observation and one column per model parameter:

- **Row `i`** corresponds to the `i`-th observation (`xᵢ`).
- **Column `j`** corresponds to the `j`-th parameter (`pⱼ`).
- **Entry `J[i, j]`** is the partial derivative `∂f(xᵢ, p) / ∂pⱼ` — it tells the solver how much the predicted value at `xᵢ` changes if you nudge parameter `pⱼ` by a tiny amount.

Using this sensitivity information, the solver takes smart, curved steps toward the minimum instead of blindly searching the parameter space.

### Automatic Numerical Differentiation vs. Analytical Jacobians

In `chifit`, you do **not** have to derive the Jacobian by hand:

- **Automatic by default (Central Finite Differences):** If you only implement `FitModel::eval`, `chifit` automatically approximates every partial derivative numerically by evaluating your model slightly above and below each parameter:
  `∂f / ∂pⱼ ≈ (f(x, p + h·eⱼ) - f(x, p - h·eⱼ)) / (2h)`
  This is accurate enough for most curve-fitting tasks and lets you prototype new models in seconds.
- **Analytical override (Maximum Performance):** Because numerical differentiation requires `2N` extra `eval` calls per observation, you can optionally override `FitModel::jacobian_row` with exact analytical derivatives. This typically speeds up convergence and avoids finite-difference rounding errors on very steep or sensitive models.

### Concrete Example: The Optical Fiber Model

In the `optical_fiber` example, attenuation is modeled with **6 parameters** (`p = [R, m, c, A, μ, σ]`):

```text
f(x, p) = R / x⁴  +  m·x + c  +  A · exp(-0.5 · ((x - μ) / σ)²)
```

For `M` measured wavelengths (`x₀, x₁, ..., xₘ₋₁`), the Jacobian **J** is an `M × 6` matrix. Each row evaluates the 6 partial derivatives at a single wavelength `xᵢ`:

```text
        ∂f/∂R      ∂f/∂m   ∂f/∂c    ∂f/∂A        ∂f/∂μ                ∂f/∂σ
      ┌                                                                           ┐
x₀    │ 1/x₀⁴       x₀       1       E₀     A·E₀·(z₀ / σ)      A·E₀·(z₀² / σ)     │
x₁    │ 1/x₁⁴       x₁       1       E₁     A·E₁·(z₁ / σ)      A·E₁·(z₁² / σ)     │
 ⋮    │   ⋮          ⋮       ⋮        ⋮            ⋮                   ⋮            │
xₘ₋₁  │ 1/xₘ₋₁⁴    xₘ₋₁      1      Eₘ₋₁   A·Eₘ₋₁·(zₘ₋₁ / σ)  A·Eₘ₋₁·(zₘ₋₁² / σ)  │
      └                                                                           ┘
```

*(using the shorthands `zᵢ = (xᵢ - μ) / σ` and `Eᵢ = exp(-0.5 · zᵢ²)` for the Gaussian term)*

#### What Each Derivative Means

| Column | Parameter | Partial Derivative | Intuition |
| :--- | :--- | :--- | :--- |
| **0** | `R` (Rayleigh) | `1 / x⁴` | Linear in `R`. Sensitivity is huge at short wavelengths (`x` small) and tiny at long wavelengths. |
| **1** | `m` (Slope) | `x` | Linear in `m`. Changing the slope tilts the curve more strongly at larger `x`. |
| **2** | `c` (Intercept) | `1` | Linear in `c`. Nudging `c` shifts every data point up or down by the exact same amount. |
| **3** | `A` (Peak Amp) | `E` | Only data points near the peak center `μ` (where `E ≈ 1`) react to changes in amplitude; far away `E ≈ 0`. |
| **4** | `μ` (Peak Center) | `A · E · (z / σ)` | Derived via the **chain rule**. Shifting `μ` to the right lowers the left flank (`z < 0`) and raises the right flank (`z > 0`). |
| **5** | `σ` (Peak Width) | `A · E · (z² / σ)` | Derived via the **chain rule**. Since `z² ≥ 0`, widening the peak always lifts both flanks symmetrically while leaving the exact center (`z = 0`) unchanged. |

Notice that columns **0–2** do not depend on `R`, `m`, or `c` at all (the model is *linear* in these parameters), whereas columns **3–5** depend on `A`, `μ`, and `σ` (the *non-linear* Gaussian part that requires iterative Levenberg-Marquardt steps).

## Covariance, Correlation, Confidence Bands & Error Propagation

`fit_statistics()` computes the covariance matrix in physical parameter space as **C** = s<sup>2</sup> · (J<sup>T</sup>J)<sup>-1</sup> (automatically restricted to the free-parameter subspace when `ParamBound::Fixed` / `FixedAt` are active):

| Mode | Constructor | Scaling Factor s<sup>2</sup> | Interpretation |
| :--- | :--- | :--- | :--- |
| `Unweighted` | `GenericFitProblem::new` | ‖**r**‖<sup>2</sup> / dof | Noise variance is estimated from the residuals. |
| `Weighted` | `.with_uncertainties(&sigma_y)` | `1.0` | `sigma_y` represents true absolute measurement errors. |
| `RelativeWeighted` | `.with_relative_uncertainties(&w)` | ‖**r**‖<sup>2</sup> / dof | `w` represents relative uncertainty ratios with unknown global scale. |

Additional diagnostic and uncertainty helpers:

- **`stats.correlation()`**: Returns the normalized `N × N` correlation matrix **R** ∈ `[-1, 1]` (`0.0` for fixed parameters).
- **`stats.chi_squared()`**: Returns total χ<sup>2</sup> = `reduced_chi_squared * dof`.
- **`result.predict_with_uncertainty(&x, &stats)`**: Evaluates `(f(x), σ_f(x))` with `σ_f(x) = sqrt(g(x)ᵀ C g(x))` for plotting ±1σ / ±2σ confidence bands across 1D, 2D, or multi-channel domains.
- **`result.propagate(&stats, |p| ...)`**: Propagates the full covariance matrix (including off-diagonal terms) through arbitrary derived physical formulas via central finite differences.
- **`result.pulls()` / `result.unweighted_residuals()`**: Returns `(yᵢ - f(xᵢ, p)) / σᵢ` (on `Weighted` and `RelativeWeighted`) or raw residuals `yᵢ - f(xᵢ, p)`.

## 1D Curve Analysis: Extrema, Level Crossings & FWHM (`X = f64`)

> **Scope (`X = f64` only):** All 1D Brent search methods are implemented exclusively for **1D scalar models** (`GenericFitProblem<M, f64, W, N, C>`). Because grid bracketing over `[start, end]` and Brent's 1D refinement require a continuous scalar domain, these methods are intentionally unavailable at compile time for multi-channel (`enum`), multi-dimensional (`(f64, f64)`), or global-fit input types `X != f64`.

### Available 1D Methods

| Method | Algorithm on `[start, end]` | Typical Use Cases | Return Value |
| :--- | :--- | :--- | :--- |
| `find_min(start, end, steps)` | Grid search + Brent minimization | Optimal transmission window, deepest trough, energy minimum | `Option<(x_min, y_min)>` |
| `find_max(start, end, steps)` | Grid search + Brent maximization | Peak center & height, resonance crest | `Option<(x_max, y_max)>` |
| `find_level(target_y, start, end, steps)` | Grid sign-change + Brent-Dekker root finding | First threshold crossing, zero crossing (`target_y = 0.0`), `-3 dB` cutoff | `Option<f64>` |
| `find_all_levels(target_y, start, end, steps)` | Multi-bracket + Brent-Dekker root finding | All roots of an oscillation, passband boundaries | `Vec<f64>` |
| `find_fwhm(start, end, steps, baseline)` | `find_max` + outward flank search + Brent-Dekker | Full Width at Half Maximum (FWHM) of symmetric or asymmetric peaks | `Option<Fwhm>` |

### How the Two-Phase Search Works

Both methods share the same derivative-free, panic-free two-phase algorithm:

1. **Phase 1 — Coarse Grid Search (`steps` points on `[start, end]`):**
   Evaluates the fitted curve across `steps` evenly spaced points **including both endpoints** `start` and `end`. This reliably locates the *global* valley (`find_min`) or *global* peak (`find_max`) even on multimodal or oscillating curves (see `examples/damped_sine.rs`).
   - For smooth, unimodal intervals, `steps = 20..100` is typically sufficient.
   - For strongly oscillating curves, choose `steps` dense enough to sample every half-period at least once.
2. **Phase 2 — Brent's Method Refinement:**
   Takes the local bracket `[x_{i-1}, x_{i+1}]` around the best grid point and applies **Brent's method** (inverse parabolic interpolation with automatic golden-section fallback). Without requiring derivatives, this refines the extremum in ~5–15 extra evaluations to near IEEE-754 `f64` precision (`~O(sqrt(EPSILON)) ≈ 1.5e-8` in `x`, and `~1e-12` near `x = 0`).
   - **Boundary extrema preserved:** If the curve is strictly monotonic on `[start, end]`, the refined interior point is only accepted when it strictly improves on the best grid point—so exact boundary minima/maxima at `start` or `end` are preserved.

```rust
// Optical fiber: minimum attenuation (transmission window) & OH absorption peak maximum
if let Some((x_min, y_min)) = result.find_min(1.4, 2.0, 100) {
    println!("Minimum at x = {x_min:.6}, y = {y_min:.6}");
}
if let Some((x_max, y_max)) = result.find_max(1.2, 1.5, 100) {
    println!("Peak maximum at x = {x_max:.6}, y = {y_max:.6}");
}
```

Both methods return `None` if `steps == 0`, `start > end`, either bound is `NaN`/`inf`, or no finite model value is found in `[start, end]`.

## Examples

The repository includes plotting examples using `cartesius`:

```bash
# 6-parameter optical fiber attenuation fit (unweighted, analytical Jacobian, find_min/find_max)
cargo run --example optical_fiber

# 3-parameter radioactive decay fit (weighted with Poisson uncertainties, numerical Jacobian)
cargo run --example radioactive_decay

# 5-parameter damped sine wave fit (non-monotonic, unweighted, numerical Jacobian)
cargo run --example damped_sine

# 3-parameter complex impedance (EIS) multi-channel fit (weighted, analytical Jacobian)
cargo run --example impedance_eis

# 7-parameter 2D rotated Gaussian surface fit (weighted, analytical Jacobian, 3D + heatmaps + slices)
cargo run --example gaussian_2d

# 5-parameter resonance spectroscopy showcase (FnModel closure, bounds + fixed offset, RelativeWeighted, FWHM, ±2σ band & pulls)
cargo run --example spectroscopy_bounds_fwhm
```

## Architectural Scope

While `chifit` supports arbitrary input domains (`X`), dense multi-channel models, parameter bounds, and global fits, keep the following design boundaries in mind:

- **Dense Jacobian representation**: `chifit` stores **J** as a dense `nalgebra::OMatrix`. This is fast for typical curve-fitting and multi-channel problems (tens to hundreds of parameters), but not suited for large-scale sparse problems such as bundle adjustment or SLAM with thousands of variables.
- **Box bounds & parameter fixing**: `with_bounds([ParamBound; N])` supports independent per-parameter bounds (`Lower`, `Upper`, `Interval`) and parameter freezing (`Fixed`, `FixedAt`) via smooth internal coordinate transformations. General non-linear inequality couplings across multiple parameters (e.g., `p[0] + p[1] <= 1`) are out of scope.

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.
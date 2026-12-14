# chifit

![Optical Fiber Fit](https://raw.githubusercontent.com/AlfredWeirich/chifit/master/assets/Optical.png)

[![Crates.io](https://img.shields.io/crates/v/chifit.svg)](https://crates.io/crates/chifit)
[![Docs.rs](https://docs.rs/chifit/badge.svg)](https://docs.rs/chifit)
[![License](https://img.shields.io/crates/l/chifit.svg)](#license)

A generic, zero-cost **Levenberg-Marquardt** non-linear least squares curve-fitting library for Rust, built on top of [`levenberg-marquardt`](https://crates.io/crates/levenberg-marquardt) and [`nalgebra`](https://crates.io/crates/nalgebra).

## Features

- **Compile-Time Parameter Sizing (`const N: usize`)**: Parameter vectors (`SVector<f64, N>`) and normal matrices (J<sup>T</sup>J) are stack-allocated with zero heap overhead.
- **Zero-Cost Weighting (WLS)**: Uses a typestate strategy (`Unweighted` vs. `Weighted`). `Unweighted` is a Zero-Sized Type (0 bytes) whose scaling methods compile away completely—no branches or redundant multiplications in the solver hot loop.
- **Automatic or Analytical Jacobians**: Implement only `FitModel::eval` to get central finite-difference derivatives out of the box, or override `FitModel::jacobian_row` for maximum speed and precision.
- **Built-in Fit Statistics**: Compute the parameter covariance matrix **C**, 1σ standard errors, and reduced chi-squared (χ<sup>2</sup><sub>ν</sub>) at the optimum via stack-allocated Cholesky decomposition.

## Installation

Add `chifit` to your `Cargo.toml`:

```toml
[dependencies]
chifit = "0.2"
```

## Quick Start

### 1. Define a Model

Implement `FitModel<N>` for your mathematical function. For a 3-parameter exponential decay `N(t) = N₀ · exp(-λ · t) + B`:

```rust
use chifit::nalgebra::{DVector, SVector};
use chifit::{FitModel, GenericFitProblem, LevenbergMarquardt};

struct DecayModel;

impl FitModel<3> for DecayModel {
    fn eval(&self, t: f64, p: &SVector<f64, 3>) -> f64 {
        let (n0, lambda, background) = (p[0], p[1], p[2]);
        n0 * (-lambda * t).exp() + background
    }
    // `jacobian_row` is optional — defaults to central finite differences.
}
```

### 2. Run an Unweighted or Weighted Fit

```rust
fn main() {
    let t = DVector::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let y = DVector::from_vec(vec![102.0, 63.0, 41.0, 28.0, 21.0, 17.0]);
    let sigma_y = y.map(|v| v.sqrt()); // Poisson counting uncertainties

    // Unweighted (zero-cost `Unweighted` ZST):
    let problem = GenericFitProblem::new(DecayModel, t, y, [80.0, 0.5, 10.0]);

    // Optional: Transition to Weighted Least Squares (WLS):
    let problem = problem
        .with_uncertainties(&sigma_y)
        .expect("all uncertainties must be finite and > 0");

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-10)
        .with_patience(100)
        .minimize(problem);

    assert!(report.termination.was_successful());

    // Extract parameter estimates and 1-sigma uncertainties
    let stats = result.fit_statistics().expect("non-singular normal matrix");
    println!("Reduced chi^2: {:.4} (dof = {})", stats.reduced_chi_squared, stats.dof);

    for (i, (&val, &err)) in result.params().iter().zip(stats.std_errors.iter()).enumerate() {
        println!("p[{i}] = {val:.4} ± {err:.4}");
    }
}
```

## Providing an Analytical Jacobian

For performance-critical fits or models with steep gradients, override `jacobian_row` to avoid `2N` extra model evaluations per data point:

```rust
impl FitModel<3> for DecayModel {
    fn eval(&self, t: f64, p: &SVector<f64, 3>) -> f64 {
        p[0] * (-p[1] * t).exp() + p[2]
    }

    fn jacobian_row(&self, t: f64, p: &SVector<f64, 3>) -> Option<[f64; 3]> {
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

You can think of **J** as a sensitivity table with one row per data point and one column per model parameter:

- **Row `i`** corresponds to the `i`-th data point (`xᵢ`).
- **Column `j`** corresponds to the `j`-th parameter (`pⱼ`).
- **Entry `J[i, j]`** is the partial derivative `∂f(xᵢ, p) / ∂pⱼ` — it tells the solver how much the predicted value at `xᵢ` changes if you nudge parameter `pⱼ` by a tiny amount.

Using this sensitivity information, the solver takes smart, curved steps toward the minimum instead of blindly searching the parameter space.

### Automatic Numerical Differentiation vs. Analytical Jacobians

In `chifit`, you do **not** have to derive the Jacobian by hand:

- **Automatic by default (Central Finite Differences):** If you only implement `FitModel::eval`, `chifit` automatically approximates every partial derivative numerically by evaluating your model slightly above and below each parameter:
  `∂f / ∂pⱼ ≈ (f(x, p + h·eⱼ) - f(x, p - h·eⱼ)) / (2h)`
  This is accurate enough for most curve-fitting tasks and lets you prototype new models in seconds.
- **Analytical override (Maximum Performance):** Because numerical differentiation requires `2N` extra `eval` calls per data point, you can optionally override `FitModel::jacobian_row` with exact analytical derivatives. This typically speeds up convergence and avoids finite-difference rounding errors on very steep or sensitive models.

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

## Covariance & Uncertainty Scaling

`fit_statistics()` computes the covariance matrix as **C** = s<sup>2</sup> · (J<sup>T</sup>J)<sup>-1</sup>:

| Mode | Scaling Factor s<sup>2</sup> | Interpretation |
| :--- | :--- | :--- |
| `Unweighted` | ‖**r**‖<sup>2</sup> / dof | Noise variance is estimated from the residuals. |
| `Weighted` | `1.0` | Assumes `sigma_y` represents true absolute measurement errors. |

> **Tip:** If your `sigma_y` values are only *relative* weights, multiply `stats.covariance` by `stats.reduced_chi_squared` (and `stats.std_errors` by `stats.reduced_chi_squared.sqrt()`).

## Examples

The repository includes two plotting examples using `cartesius`:

```bash
# 6-parameter optical fiber attenuation fit (unweighted, analytical Jacobian)
cargo run --example optical_fiber

# 3-parameter radioactive decay fit (weighted with Poisson uncertainties, numerical Jacobian)
cargo run --example radioactive_decay
```

## Current Scope & Limitations

`chifit` is currently designed specifically for **1D scalar curve fitting** (`y = f(x, p)` where `x: f64` and `y: f64`). Because every data point is evaluated by the same scalar model, every row of the Jacobian matrix shares the same structural layout.

The following use cases are **not** supported out of the box in the current version:

- **Multi-dimensional inputs (`x ∈ ℝᵈ`)**: Surface or volume fitting such as `z = f(x, y, p)`.
- **Multi-channel / vector-valued outputs**: Fitting coupled observables simultaneously (for example, the real and imaginary parts of complex impedance `Z(ω) = Re(ω) + i·Im(ω)`).
- **Global fitting across multiple datasets**: Fitting several curves at once with a mix of shared global parameters and dataset-specific local parameters.
- **Sparse Jacobian structures**: `chifit` uses dense `nalgebra` matrices (`OMatrix`), so it is not suited for large-scale sparse problems such as bundle adjustment or SLAM.
- **Built-in parameter bounds**: Parameters are unconstrained during optimization (though positivity or interval bounds can typically be enforced via smooth reparameterization inside `eval`).

> **Outlook:** Generalizing `FitModel` over a generic input type `X` (defaulting to `X = f64`) is a natural next step to support multi-dimensional, multi-channel, and global fitting while preserving the zero-cost 1D `f64` fast path.

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.
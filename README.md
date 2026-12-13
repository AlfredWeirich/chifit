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
chifit = "0.1"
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

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.
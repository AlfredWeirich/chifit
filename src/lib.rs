//! Generische, Zero-Cost Levenberg-Marquardt Curve-Fitting Library.
//!
//! # Kernkonzepte
//! - **`FitModel<const N: usize>`**: Trait für beliebige Modelle mit `N` Parametern
//!   (Stack-allokierte `SVector<f64, N>`). Enthält eine numerische Default-Jacobi-Matrix,
//!   die bei Bedarf analytisch überschrieben werden kann.
//! - **`Weighting` (`Unweighted` / `Weighted`)**: Zero-Cost-Abstraktion für ungewichtete
//!   und gewichtete Fits (Weighted Least Squares). `Unweighted` ist ein Zero-Sized Type (0 Bytes),
//!   der im Hot-Loop vollständig wegoptimiert wird.
//! - **`FitStatistics<N>`**: Berechnung der Kovarianzmatrix, 1-Sigma-Standardfehler und des
//!   reduzierten Chi-Quadrat-Werts $\chi^2_\nu$ via Stack-allokierter Cholesky-Zerlegung.

use levenberg_marquardt::LeastSquaresProblem;
use nalgebra::base::storage::Owned;
use nalgebra::{Const, DVector, Dyn, OMatrix, OVector, SMatrix, SVector};

// Re-Exports für komfortable Nutzung in Examples und Downstream-Crates.
pub use levenberg_marquardt::{LevenbergMarquardt, MinimizationReport};
pub use nalgebra;

/// Trait für beliebige mathematische Modelle mit `N` Parametern.
pub trait FitModel<const N: usize> {
    /// Wertet das Modell $f(x, \mathbf{p})$ an der Stelle `x` aus.
    fn eval(&self, x: f64, params: &SVector<f64, N>) -> f64;

    /// Berechnet eine Zeile der **ungewichteten** Jacobi-Matrix an der Stelle `x`.
    ///
    /// # Default-Implementierung
    /// Nutzt zentrale Finite Differenzen mit adaptiver Schrittweite.
    /// Kann für zeitkritische Modelle analytisch überschrieben werden.
    fn jacobian_row(&self, x: f64, params: &SVector<f64, N>) -> Option<[f64; N]> {
        const H: f64 = 1e-6;
        let mut row = [0.0; N];
        let mut p_plus = *params;
        let mut p_minus = *params;

        for j in 0..N {
            let step = H * params[j].abs().max(1.0);
            p_plus[j] = params[j] + step;
            p_minus[j] = params[j] - step;

            let f_plus = self.eval(x, &p_plus);
            let f_minus = self.eval(x, &p_minus);

            if !f_plus.is_finite() || !f_minus.is_finite() {
                return None;
            }

            row[j] = (f_plus - f_minus) / (2.0 * step);
            p_plus[j] = params[j];
            p_minus[j] = params[j];
        }

        Some(row)
    }
}

/// Fehler beim Validieren von Messunsicherheiten ($\sigma_y$).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightError {
    /// Die Anzahl der Unsicherheiten stimmt nicht mit der Anzahl der Datenpunkte überein.
    LengthMismatch { expected: usize, got: usize },
    /// Mindestens ein $\sigma_i$ ist $\le 0$, `NaN` oder `inf`.
    InvalidSigma { index: usize },
}

/// Fehler bei der statistischen Auswertung nach dem Fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatsError {
    /// Nicht genügend Datenpunkte ($N_{\text{data}} \le N_{\text{params}}$).
    InsufficientDegreesOfFreedom { data_points: usize, params: usize },
    /// Residuen oder Jacobi-Matrix konnten am Optimum nicht ausgewertet werden.
    EvaluationFailed,
    /// Die Normalmatrix $J^T J$ ist singulär oder nicht positiv definit.
    SingularNormalMatrix,
}

/// Strategie-Trait für die Gewichtung von Residuen, Jacobi-Zeilen und Kovarianzmatrix.
pub trait Weighting {
    /// Skaliert das i-te Residuum $r_i$.
    fn scale_residual(&self, i: usize, residual: f64) -> f64;

    /// Skaliert die i-te Zeile der Jacobi-Matrix in-place.
    fn scale_jacobian_row<const N: usize>(&self, i: usize, row: &mut [f64; N]);

    /// Liefert den Varianz-Skalierungsfaktor $s^2$ für $\mathbf{C} = s^2 (J^T J)^{-1}$.
    fn covariance_scale(&self, reduced_chi_squared: f64) -> f64;
}

/// Zero-Sized Type (0 Bytes) für ungewichtete Fits ohne Laufzeit-Overhead.
#[derive(Debug, Clone, Copy, Default)]
pub struct Unweighted;

impl Weighting for Unweighted {
    #[inline(always)]
    fn scale_residual(&self, _i: usize, residual: f64) -> f64 {
        residual
    }

    #[inline(always)]
    fn scale_jacobian_row<const N: usize>(&self, _i: usize, _row: &mut [f64; N]) {}

    #[inline(always)]
    fn covariance_scale(&self, reduced_chi_squared: f64) -> f64 {
        reduced_chi_squared
    }
}

/// Speichert vorberechnete Kehrwerte $1 / \sigma_i$ für Weighted Least Squares (WLS).
#[derive(Debug, Clone)]
pub struct Weighted {
    inv_sigma: DVector<f64>,
}

impl Weighting for Weighted {
    #[inline(always)]
    fn scale_residual(&self, i: usize, residual: f64) -> f64 {
        residual * self.inv_sigma[i]
    }

    #[inline(always)]
    fn scale_jacobian_row<const N: usize>(&self, i: usize, row: &mut [f64; N]) {
        let w = self.inv_sigma[i];
        for val in row.iter_mut() {
            *val *= w;
        }
    }

    #[inline(always)]
    fn covariance_scale(&self, _reduced_chi_squared: f64) -> f64 {
        1.0
    }
}

/// Statistische Auswertung eines konvergierten Fits.
#[derive(Debug, Clone)]
pub struct FitStatistics<const N: usize> {
    /// Geschätzte Parameter-Kovarianzmatrix $\mathbf{C} \in \mathbb{R}^{N \times N}$.
    pub covariance: SMatrix<f64, N, N>,
    /// 1-Sigma-Standardfehler der Parameter: $\sigma_{p_j} = \sqrt{C_{j,j}}$.
    pub std_errors: SVector<f64, N>,
    /// Reduziertes Chi-Quadrat $\chi^2_\nu = \frac{\|\mathbf{r}\|_2^2}{\text{dof}}$.
    pub reduced_chi_squared: f64,
    /// Freiheitsgrade: $\text{dof} = N_{\text{data}} - N_{\text{params}}$.
    pub dof: usize,
}

/// Generischer Adapter zwischen einem [`FitModel`] und dem `levenberg_marquardt`-Solver.
pub struct GenericFitProblem<M, const N: usize, W = Unweighted>
where
    M: FitModel<N>,
    W: Weighting,
{
    model: M,
    x: DVector<f64>,
    y: DVector<f64>,
    weighting: W,
    params: SVector<f64, N>,
}

impl<M, const N: usize> GenericFitProblem<M, N, Unweighted>
where
    M: FitModel<N>,
{
    /// Erstellt ein **ungewichtetes** Optimierungsproblem.
    ///
    /// # Panics
    /// Panikt, wenn `x` und `y` unterschiedlich lang sind.
    pub fn new(model: M, x: DVector<f64>, y: DVector<f64>, initial_guess: [f64; N]) -> Self {
        assert_eq!(x.len(), y.len(), "x und y müssen gleich lang sein");
        Self {
            model,
            x,
            y,
            weighting: Unweighted,
            params: SVector::from_column_slice(&initial_guess),
        }
    }

    /// Wandelt das Problem per Typestate-Übergang in ein **gewichtetes** Problem (WLS) um.
    pub fn with_uncertainties(
        self,
        sigma_y: &DVector<f64>,
    ) -> Result<GenericFitProblem<M, N, Weighted>, WeightError> {
        if sigma_y.len() != self.y.len() {
            return Err(WeightError::LengthMismatch {
                expected: self.y.len(),
                got: sigma_y.len(),
            });
        }

        let mut inv_sigma = DVector::zeros(sigma_y.len());
        for (i, &s) in sigma_y.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 {
                return Err(WeightError::InvalidSigma { index: i });
            }
            inv_sigma[i] = 1.0 / s;
        }

        Ok(GenericFitProblem {
            model: self.model,
            x: self.x,
            y: self.y,
            weighting: Weighted { inv_sigma },
            params: self.params,
        })
    }
}

impl<M, const N: usize, W> GenericFitProblem<M, N, W>
where
    M: FitModel<N>,
    W: Weighting,
{
    /// Gibt die aktuell (oder final) gefitteten Parameter zurück.
    pub fn params(&self) -> &SVector<f64, N> {
        &self.params
    }

    /// Wertet das Modell mit den aktuellen Parametern an der Stelle `x` aus.
    pub fn predict(&self, x: f64) -> f64 {
        self.model.eval(x, &self.params)
    }

    /// Berechnet Kovarianzmatrix, 1-Sigma-Standardfehler und $\chi^2_\nu$ am Optimum.
    pub fn fit_statistics(&self) -> Result<FitStatistics<N>, StatsError> {
        let data_points = self.x.len();
        let dof = data_points
            .checked_sub(N)
            .filter(|&d| d > 0)
            .ok_or(StatsError::InsufficientDegreesOfFreedom {
                data_points,
                params: N,
            })?;

        let residuals = self.residuals().ok_or(StatsError::EvaluationFailed)?;
        let jac = self.jacobian().ok_or(StatsError::EvaluationFailed)?;

        let reduced_chi_squared = residuals.norm_squared() / dof as f64;
        let jtj: SMatrix<f64, N, N> = jac.tr_mul(&jac);

        let inv_jtj = jtj
            .cholesky()
            .ok_or(StatsError::SingularNormalMatrix)?
            .inverse();

        let scale = self.weighting.covariance_scale(reduced_chi_squared);
        let covariance = inv_jtj * scale;
        let std_errors = covariance.diagonal().map(|var| var.max(0.0).sqrt());

        Ok(FitStatistics {
            covariance,
            std_errors,
            reduced_chi_squared,
            dof,
        })
    }

    /// Sucht per gleichmäßigem Grid-Search im Intervall `[start, end]` das Minimum
    /// der gefitteten Kurve.
    pub fn find_min(&self, start: f64, end: f64, steps: usize) -> (f64, f64) {
        let mut min_val = f64::MAX;
        let mut min_x = start;

        for i in 0..steps {
            let x = start + (end - start) * (i as f64 / steps as f64);
            let y = self.predict(x);
            if y < min_val {
                min_val = y;
                min_x = x;
            }
        }
        (min_x, min_val)
    }
}

impl<M, const N: usize, W> LeastSquaresProblem<f64, Dyn, Const<N>> for GenericFitProblem<M, N, W>
where
    M: FitModel<N>,
    W: Weighting,
{
    type ParameterStorage = Owned<f64, Const<N>>;
    type ResidualStorage = Owned<f64, Dyn>;
    type JacobianStorage = Owned<f64, Dyn, Const<N>>;

    fn set_params(&mut self, params: &OVector<f64, Const<N>>) {
        self.params = *params;
    }

    fn params(&self) -> OVector<f64, Const<N>> {
        self.params
    }

    fn residuals(&self) -> Option<DVector<f64>> {
        let rows = self.x.len();
        let mut residuals = DVector::zeros(rows);

        for i in 0..rows {
            let pred = self.model.eval(self.x[i], &self.params);
            if !pred.is_finite() {
                return None;
            }
            residuals[i] = self.weighting.scale_residual(i, pred - self.y[i]);
        }

        Some(residuals)
    }

    fn jacobian(&self) -> Option<OMatrix<f64, Dyn, Const<N>>> {
        let rows = self.x.len();
        let mut jac = OMatrix::<f64, Dyn, Const<N>>::zeros(rows);

        for i in 0..rows {
            let mut row = self.model.jacobian_row(self.x[i], &self.params)?;
            self.weighting.scale_jacobian_row(i, &mut row);

            for (j, &val) in row.iter().enumerate() {
                jac[(i, j)] = val;
            }
        }

        Some(jac)
    }
}
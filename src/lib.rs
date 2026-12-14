//! Generische, Zero-Cost Levenberg-Marquardt Curve-Fitting Library.
//!
//! Unterstützt sowohl klassisches 1D-Curve-Fitting (`X = f64`) als auch
//! Multi-Channel- und Global-Fitting über beliebige Eingabetypen `X`.

use levenberg_marquardt::LeastSquaresProblem;
use nalgebra::base::storage::Owned;
use nalgebra::{Const, DVector, Dyn, OMatrix, OVector, SMatrix, SVector};

pub use levenberg_marquardt::{LevenbergMarquardt, MinimizationReport};
pub use nalgebra;

/// Trait für mathematische Modelle mit Eingabetyp `X` und `N` Parametern.
///
/// - Standardmäßig ist `X = f64` für klassisches 1D-Curve-Fitting.
/// - Für Multi-Channel- oder Global-Fitting kann `X` ein beliebiges `enum`
///   oder `struct` sein (z. B. `(Channel, f64)`).
pub trait FitModel<X = f64, const N: usize = 1> {
    /// Wertet das Modell `f(x, p)` für den Datenpunkt `x` aus.
    fn eval(&self, x: &X, params: &SVector<f64, N>) -> f64;

    /// Berechnet eine Zeile der **ungewichteten** Jacobi-Matrix für den Datenpunkt `x`.
    ///
    /// # Default-Implementierung
    /// Nutzt zentrale Finite Differenzen mit adaptiver Schrittweite.
    /// Bei Global-Fitting-Modellen liefert diese Default-Implementierung automatisch
    /// `0.0` für Parameter, die auf den aktuellen Kanal `x` keinen Einfluss haben.
    fn jacobian_row(&self, x: &X, params: &SVector<f64, N>) -> Option<[f64; N]> {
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

/// Fehler beim Validieren von Messunsicherheiten (`sigma_y`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightError {
    /// Die Anzahl der Unsicherheiten stimmt nicht mit der Anzahl der Datenpunkte überein.
    LengthMismatch { expected: usize, got: usize },
    /// Mindestens ein `sigma_i` ist `<= 0`, `NaN` oder `inf`.
    InvalidSigma { index: usize },
}

/// Fehler bei der statistischen Auswertung nach dem Fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatsError {
    /// Nicht genügend Datenpunkte (`N_data <= N_params`).
    InsufficientDegreesOfFreedom { data_points: usize, params: usize },
    /// Residuen oder Jacobi-Matrix konnten am Optimum nicht ausgewertet werden.
    EvaluationFailed,
    /// Die Normalmatrix `J^T * J` ist singulär oder nicht positiv definit.
    SingularNormalMatrix,
}

/// Strategie-Trait für die Gewichtung von Residuen, Jacobi-Zeilen und Kovarianzmatrix.
pub trait Weighting {
    /// Skaliert das i-te Residuum `r_i`.
    fn scale_residual(&self, i: usize, residual: f64) -> f64;

    /// Skaliert die i-te Zeile der Jacobi-Matrix in-place.
    fn scale_jacobian_row<const N: usize>(&self, i: usize, row: &mut [f64; N]);

    /// Liefert den Varianz-Skalierungsfaktor `s^2` für `C = s^2 * (J^T * J)^-1`.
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

/// Speichert vorberechnete Kehrwerte `1 / sigma_i` für Weighted Least Squares (WLS).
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

impl Weighted {
    /// Gibt eine Zero-Cost-Slice-Referenz auf die vorberechneten Kehrwerte `1 / sigma_i` zurück.
    #[inline]
    pub fn inv_sigmas(&self) -> &[f64] {
        self.inv_sigma.as_slice()
    }

    /// Rekonstruiert die ursprünglichen Messunsicherheiten `sigma_i = 1 / (1 / sigma_i)`.
    ///
    /// # Hinweis
    /// Allokiert einen neuen `DVector<f64>` und führt pro Element eine Division aus
    /// (kann gegenüber den Eingabewerten um maximal 1 ULP Rundungsfehler abweichen).
    pub fn sigmas(&self) -> DVector<f64> {
        self.inv_sigma.map(|inv| 1.0 / inv)
    }
}

/// Zusätzliche Getter ausschließlich für gewichtete Optimierungsprobleme (`W = Weighted`).
impl<M, X, const N: usize> GenericFitProblem<M, X, Weighted, N>
where
    M: FitModel<X, N>,
{
    /// Gibt die vorberechneten Gewichte `1 / sigma_i` als Slice zurück (ohne Allokation).
    #[inline]
    pub fn inv_sigmas(&self) -> &[f64] {
        self.weighting.inv_sigmas()
    }

    /// Gibt die Messunsicherheiten `sigma_y` als neuen `DVector<f64>` zurück,
    /// z. B. zum Zeichnen von Fehlerbalken nach dem Fit.
    pub fn sigmas(&self) -> DVector<f64> {
        self.weighting.sigmas()
    }
}

/// Statistische Auswertung eines konvergierten Fits.
#[derive(Debug, Clone)]
pub struct FitStatistics<const N: usize> {
    /// Geschätzte Parameter-Kovarianzmatrix `C` (N x N, Stack-allokiert).
    pub covariance: SMatrix<f64, N, N>,
    /// 1-Sigma-Standardfehler der Parameter: `sqrt(C[j, j])`.
    pub std_errors: SVector<f64, N>,
    /// Reduziertes Chi-Quadrat `||r||^2 / dof`.
    pub reduced_chi_squared: f64,
    /// Freiheitsgrade: `N_data - N_params`.
    pub dof: usize,
}

/// Generischer Adapter zwischen einem [`FitModel`] und dem `levenberg_marquardt`-Solver.
///
/// - `M`: Das konkrete Modell
/// - `X`: Eingabetyp der Datenpunkte (Default: `f64`)
/// - `W`: Gewichtungsstrategie (Default: [`Unweighted`])
/// - `N`: Anzahl der zu optimierenden Parameter (Compile-Zeit-Konstante)
pub struct GenericFitProblem<M, X = f64, W = Unweighted, const N: usize = 1>
where
    M: FitModel<X, N>,
    W: Weighting,
{
    model: M,
    x: Vec<X>,
    y: DVector<f64>,
    weighting: W,
    params: SVector<f64, N>,
}

impl<M, X, const N: usize> GenericFitProblem<M, X, Unweighted, N>
where
    M: FitModel<X, N>,
{
    /// Erstellt ein **ungewichtetes** Optimierungsproblem für beliebige Eingabetypen `X`.
    ///
    /// # Panics
    /// Panikt, wenn `x` und `y` unterschiedlich lang sind.
    pub fn new(model: M, x: Vec<X>, y: DVector<f64>, initial_guess: [f64; N]) -> Self {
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
    ) -> Result<GenericFitProblem<M, X, Weighted, N>, WeightError> {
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

impl<M, X, W, const N: usize> GenericFitProblem<M, X, W, N>
where
    M: FitModel<X, N>,
    W: Weighting,
{
    /// Gibt die aktuell (oder final) gefitteten Parameter zurück.
    pub fn params(&self) -> &SVector<f64, N> {
        &self.params
    }

    /// Wertet das Modell mit den aktuellen Parametern für den Eingabepunkt `x` aus.
    pub fn predict(&self, x: &X) -> f64 {
        self.model.eval(x, &self.params)
    }

    /// Berechnet Kovarianzmatrix, 1-Sigma-Standardfehler und reduziertes Chi-Quadrat am Optimum.
    pub fn fit_statistics(&self) -> Result<FitStatistics<N>, StatsError> {
        let data_points = self.x.len();
        let dof = data_points.checked_sub(N).filter(|&d| d > 0).ok_or(
            StatsError::InsufficientDegreesOfFreedom {
                data_points,
                params: N,
            },
        )?;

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
}

/// Spezialisierte Hilfsmethoden ausschließlich für klassisches 1D-Fitting (`X = f64`).
impl<M, W, const N: usize> GenericFitProblem<M, f64, W, N>
where
    M: FitModel<f64, N>,
    W: Weighting,
{
    /// Sucht per gleichmäßigem Grid-Search im Intervall `[start, end]` das Minimum
    /// der gefitteten 1D-Kurve.
    pub fn find_min(&self, start: f64, end: f64, steps: usize) -> (f64, f64) {
        let mut min_val = f64::MAX;
        let mut min_x = start;

        for i in 0..steps {
            let x = start + (end - start) * (i as f64 / steps as f64);
            let y = self.predict(&x);
            if y < min_val {
                min_val = y;
                min_x = x;
            }
        }
        (min_x, min_val)
    }
}

impl<M, X, W, const N: usize> GenericFitProblem<M, X, W, N>
where
    M: FitModel<X, N>,
    W: Weighting,
{
    /// Gibt eine Slice-Referenz auf die gespeicherten Eingabedaten `x` zurück.
    #[inline]
    pub fn x(&self) -> &[X] {
        &self.x
    }

    /// Gibt eine Slice-Referenz auf die gespeicherten Messwerte `y` zurück.
    #[inline]
    pub fn y(&self) -> &[f64] {
        self.y.as_slice()
    }
}

impl<M, X, W, const N: usize> LeastSquaresProblem<f64, Dyn, Const<N>>
    for GenericFitProblem<M, X, W, N>
where
    M: FitModel<X, N>,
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
            let pred = self.model.eval(&self.x[i], &self.params);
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
            let mut row = self.model.jacobian_row(&self.x[i], &self.params)?;
            self.weighting.scale_jacobian_row(i, &mut row);

            for (j, &val) in row.iter().enumerate() {
                jac[(i, j)] = val;
            }
        }

        Some(jac)
    }
}

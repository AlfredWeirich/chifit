//! Generische, Zero-Cost Levenberg-Marquardt Curve-Fitting Library.
//!
//! Unterstützt sowohl klassisches 1D-Curve-Fitting (`X = f64`) als auch
//! Multi-Channel- und Global-Fitting über beliebige Eingabetypen `X`.

use levenberg_marquardt::LeastSquaresProblem;
use nalgebra::base::storage::Owned;
use nalgebra::{Const, DVector, Dyn, OMatrix, OVector, SMatrix, SVector};
use thiserror::Error;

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

            let deriv = (f_plus - f_minus) / (2.0 * step);
            if !deriv.is_finite() {
                return None;
            }

            row[j] = deriv;
            p_plus[j] = params[j];
            p_minus[j] = params[j];
        }

        Some(row)
    }
}

/// Fehler beim Erstellen eines [`GenericFitProblem`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProblemError {
    /// Die Anzahl der `x`- und `y`-Werte stimmt nicht überein.
    #[error("length mismatch between x ({x_len}) and y ({y_len})")]
    LengthMismatch { x_len: usize, y_len: usize },
    /// Mindestens ein Messwert `y_i` ist `NaN` oder unendlich.
    #[error("non-finite observation y at index {index}")]
    InvalidObservation { index: usize },
    /// Mindestens ein Startparameter in `initial_guess` ist `NaN` oder unendlich.
    #[error("non-finite initial parameter at index {index}")]
    InvalidInitialGuess { index: usize },
}

/// Fehler beim Validieren von Messunsicherheiten (`sigma_y`).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WeightError {
    /// Die Anzahl der Unsicherheiten stimmt nicht mit der Anzahl der Datenpunkte überein.
    #[error("length mismatch for uncertainties: expected {expected}, got {got}")]
    LengthMismatch { expected: usize, got: usize },
    /// Mindestens ein `sigma_i` ist `<= 0`, `NaN`, `inf` oder nicht endlich invertierbar.
    #[error("invalid uncertainty sigma_y at index {index}: must be finite, > 0, and invertible")]
    InvalidSigma { index: usize },
}

/// Fehler bei der statistischen Auswertung nach dem Fit.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StatsError {
    /// Nicht genügend Datenpunkte (`N_data <= N_params`).
    #[error("insufficient degrees of freedom: {data_points} data points for {params} parameters")]
    InsufficientDegreesOfFreedom { data_points: usize, params: usize },
    /// Residuen oder Jacobi-Matrix konnten am Optimum nicht ausgewertet werden.
    #[error("failed to evaluate finite residuals or Jacobian at the current parameters")]
    EvaluationFailed,
    /// Die Normalmatrix `J^T * J` ist singulär oder nicht positiv definit.
    #[error("normal matrix (J^T * J) is singular or not positive definite")]
    SingularNormalMatrix,
}

/// Zusammenfassender Fehlertyp für alle Operationen in `chifit`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FitError {
    /// Fehler beim Erstellen des Optimierungsproblems.
    #[error(transparent)]
    Problem(#[from] ProblemError),
    /// Fehler beim Validieren von Messunsicherheiten.
    #[error(transparent)]
    Weight(#[from] WeightError),
    /// Fehler bei der statistischen Auswertung.
    #[error(transparent)]
    Stats(#[from] StatsError),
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
        self.inv_sigma
            .get(i)
            .copied()
            .map_or(residual, |w| residual * w)
    }

    #[inline(always)]
    fn scale_jacobian_row<const N: usize>(&self, i: usize, row: &mut [f64; N]) {
        if let Some(&w) = self.inv_sigma.get(i) {
            for val in row.iter_mut() {
                *val *= w;
            }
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
    /// # Fehler
    /// - [`ProblemError::LengthMismatch`], wenn `x` und `y` unterschiedlich lang sind.
    /// - [`ProblemError::InvalidObservation`], wenn ein Wert in `y` nicht endlich (`NaN`/`inf`) ist.
    /// - [`ProblemError::InvalidInitialGuess`], wenn ein Startparameter nicht endlich (`NaN`/`inf`) ist.
    pub fn new(
        model: M,
        x: Vec<X>,
        y: DVector<f64>,
        initial_guess: [f64; N],
    ) -> Result<Self, ProblemError> {
        if x.len() != y.len() {
            return Err(ProblemError::LengthMismatch {
                x_len: x.len(),
                y_len: y.len(),
            });
        }

        if let Some((index, _)) = y.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(ProblemError::InvalidObservation { index });
        }

        if let Some((index, _)) = initial_guess
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
        {
            return Err(ProblemError::InvalidInitialGuess { index });
        }

        Ok(Self {
            model,
            x,
            y,
            weighting: Unweighted,
            params: SVector::from(initial_guess),
        })
    }

    /// Wandelt das Problem per Typestate-Übergang in ein **gewichtetes** Problem (WLS) um.
    ///
    /// # Fehler
    /// - [`WeightError::LengthMismatch`], wenn `sigma_y` nicht dieselbe Länge wie `y` hat.
    /// - [`WeightError::InvalidSigma`], wenn ein Wert `<= 0`, nicht endlich oder sein Kehrwert
    ///   `1 / sigma_i` nicht endlich ist.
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

        let mut inv_sigma = Vec::with_capacity(sigma_y.len());
        for (i, &s) in sigma_y.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 {
                return Err(WeightError::InvalidSigma { index: i });
            }
            let inv = 1.0 / s;
            if !inv.is_finite() {
                return Err(WeightError::InvalidSigma { index: i });
            }
            inv_sigma.push(inv);
        }

        Ok(GenericFitProblem {
            model: self.model,
            x: self.x,
            y: self.y,
            weighting: Weighted {
                inv_sigma: DVector::from_vec(inv_sigma),
            },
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
        if !reduced_chi_squared.is_finite() {
            return Err(StatsError::EvaluationFailed);
        }

        let jtj: SMatrix<f64, N, N> = jac.tr_mul(&jac);
        if jtj.iter().any(|v| !v.is_finite()) {
            return Err(StatsError::EvaluationFailed);
        }

        let inv_jtj = jtj
            .cholesky()
            .ok_or(StatsError::SingularNormalMatrix)?
            .inverse();

        let scale = self.weighting.covariance_scale(reduced_chi_squared);
        let covariance = inv_jtj * scale;
        if covariance.iter().any(|v| !v.is_finite()) {
            return Err(StatsError::SingularNormalMatrix);
        }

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
    /// Sucht per gleichmäßigem Grid-Search im abgeschlossenen Intervall `[start, end]`
    /// das Minimum der gefitteten 1D-Kurve.
    ///
    /// Gibt `None` zurück, wenn `steps == 0`, `start`/`end` nicht endlich sind, `start > end`
    /// gilt oder alle ausgewerteten Funktionswerte nicht endlich (`NaN`/`inf`) sind.
    pub fn find_min(&self, start: f64, end: f64, steps: usize) -> Option<(f64, f64)> {
        if steps == 0 || !start.is_finite() || !end.is_finite() || start > end {
            return None;
        }

        let mut best: Option<(f64, f64)> = None;
        let denom = (steps - 1) as f64;

        for i in 0..steps {
            let x = if steps == 1 {
                start
            } else {
                start + (end - start) * (i as f64 / denom)
            };
            let y = self.predict(&x);
            if y.is_finite() && best.is_none_or(|(_, min_y)| y < min_y) {
                best = Some((x, y));
            }
        }

        best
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
        let mut residuals = Vec::with_capacity(self.x.len());

        for (i, (x_i, &y_i)) in self.x.iter().zip(self.y.iter()).enumerate() {
            let pred = self.model.eval(x_i, &self.params);
            if !pred.is_finite() {
                return None;
            }
            let scaled = self.weighting.scale_residual(i, pred - y_i);
            if !scaled.is_finite() {
                return None;
            }
            residuals.push(scaled);
        }

        Some(DVector::from_vec(residuals))
    }

    fn jacobian(&self) -> Option<OMatrix<f64, Dyn, Const<N>>> {
        let rows = self.x.len();
        let mut jac = OMatrix::<f64, Dyn, Const<N>>::zeros(rows);

        for (i, x_i) in self.x.iter().enumerate() {
            let mut row = self.model.jacobian_row(x_i, &self.params)?;
            self.weighting.scale_jacobian_row(i, &mut row);

            for (j, &val) in row.iter().enumerate() {
                if !val.is_finite() {
                    return None;
                }
                jac[(i, j)] = val;
            }
        }

        Some(jac)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    struct LinearModel;

    impl FitModel<f64, 2> for LinearModel {
        fn eval(&self, x: &f64, p: &SVector<f64, 2>) -> f64 {
            p[0] * x + p[1]
        }

        fn jacobian_row(&self, x: &f64, _p: &SVector<f64, 2>) -> Option<[f64; 2]> {
            Some([*x, 1.0])
        }
    }

    struct NumericExpModel;

    impl FitModel<f64, 2> for NumericExpModel {
        fn eval(&self, x: &f64, p: &SVector<f64, 2>) -> f64 {
            p[0] * (-p[1] * x).exp()
        }
    }

    struct CollinearModel;

    impl FitModel<f64, 2> for CollinearModel {
        fn eval(&self, x: &f64, p: &SVector<f64, 2>) -> f64 {
            (p[0] + p[1]) * x
        }
    }

    struct FailingEvalModel;

    impl FitModel<f64, 1> for FailingEvalModel {
        fn eval(&self, _x: &f64, _p: &SVector<f64, 1>) -> f64 {
            f64::NAN
        }
    }

    struct QuadraticModel;

    impl FitModel<f64, 3> for QuadraticModel {
        fn eval(&self, x: &f64, p: &SVector<f64, 3>) -> f64 {
            p[0] * x * x + p[1] * x + p[2]
        }
    }

    fn assert_std_error<E: Error + Send + Sync + 'static>() {}

    #[test]
    fn error_enums_implement_display_and_std_error() {
        assert_std_error::<ProblemError>();
        assert_std_error::<WeightError>();
        assert_std_error::<StatsError>();
        assert_std_error::<FitError>();

        let problem_err = ProblemError::LengthMismatch { x_len: 3, y_len: 5 };
        assert!(problem_err.to_string().contains("3"));
        assert!(problem_err.to_string().contains("5"));

        let obs_err = ProblemError::InvalidObservation { index: 2 };
        assert!(obs_err.to_string().contains("2"));

        let guess_err = ProblemError::InvalidInitialGuess { index: 1 };
        assert!(guess_err.to_string().contains("1"));

        let weight_len_err = WeightError::LengthMismatch {
            expected: 4,
            got: 2,
        };
        assert!(weight_len_err.to_string().contains("4"));
        assert!(weight_len_err.to_string().contains("2"));

        let weight_sigma_err = WeightError::InvalidSigma { index: 7 };
        assert!(weight_sigma_err.to_string().contains("7"));

        let dof_err = StatsError::InsufficientDegreesOfFreedom {
            data_points: 2,
            params: 3,
        };
        assert!(dof_err.to_string().contains("2"));
        assert!(dof_err.to_string().contains("3"));

        assert!(!StatsError::EvaluationFailed.to_string().is_empty());
        assert!(!StatsError::SingularNormalMatrix.to_string().is_empty());

        let fit_from_problem: FitError = problem_err.clone().into();
        assert_eq!(fit_from_problem.to_string(), problem_err.to_string());

        let fit_from_weight: FitError = weight_sigma_err.clone().into();
        assert_eq!(fit_from_weight.to_string(), weight_sigma_err.to_string());

        let fit_from_stats: FitError = dof_err.clone().into();
        assert_eq!(fit_from_stats.to_string(), dof_err.to_string());
    }

    #[test]
    fn problem_new_validates_inputs_without_panicking() {
        let res = GenericFitProblem::new(
            LinearModel,
            vec![1.0, 2.0],
            DVector::from_vec(vec![1.0]),
            [1.0, 0.0],
        );
        assert_eq!(
            res.err(),
            Some(ProblemError::LengthMismatch { x_len: 2, y_len: 1 })
        );

        let res = GenericFitProblem::new(
            LinearModel,
            vec![1.0, 2.0, 3.0],
            DVector::from_vec(vec![1.0, f64::NAN, 3.0]),
            [1.0, 0.0],
        );
        assert_eq!(res.err(), Some(ProblemError::InvalidObservation { index: 1 }));

        let res = GenericFitProblem::new(
            LinearModel,
            vec![1.0, 2.0],
            DVector::from_vec(vec![1.0, f64::INFINITY]),
            [1.0, 0.0],
        );
        assert_eq!(res.err(), Some(ProblemError::InvalidObservation { index: 1 }));

        let res = GenericFitProblem::new(
            LinearModel,
            vec![1.0, 2.0],
            DVector::from_vec(vec![1.0, 2.0]),
            [1.0, f64::NEG_INFINITY],
        );
        assert_eq!(
            res.err(),
            Some(ProblemError::InvalidInitialGuess { index: 1 })
        );
    }

    #[test]
    fn with_uncertainties_validates_sigmas() -> Result<(), FitError> {
        let make_problem = || {
            GenericFitProblem::new(
                LinearModel,
                vec![0.0, 1.0, 2.0],
                DVector::from_vec(vec![1.0, 2.0, 3.0]),
                [1.0, 1.0],
            )
        };

        assert_eq!(
            make_problem()?
                .with_uncertainties(&DVector::from_vec(vec![0.1, 0.1]))
                .err(),
            Some(WeightError::LengthMismatch {
                expected: 3,
                got: 2
            })
        );

        for bad in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e-320] {
            let sigmas = DVector::from_vec(vec![0.5, bad, 0.5]);
            assert_eq!(
                make_problem()?.with_uncertainties(&sigmas).err(),
                Some(WeightError::InvalidSigma { index: 1 }),
                "expected InvalidSigma for {bad:?}"
            );
        }

        let weighted = make_problem()?
            .with_uncertainties(&DVector::from_vec(vec![0.5, 2.0, 4.0]))?;
        assert_eq!(weighted.inv_sigmas(), &[2.0, 0.5, 0.25]);
        let reconstructed = weighted.sigmas();
        assert!((reconstructed[0] - 0.5).abs() < 1e-15);
        assert!((reconstructed[1] - 2.0).abs() < 1e-15);
        assert!((reconstructed[2] - 4.0).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn unweighted_is_zero_sized_and_weighted_is_panic_free_on_oob() {
        assert_eq!(std::mem::size_of::<Unweighted>(), 0);

        let uw = Unweighted;
        assert_eq!(uw.scale_residual(99, 3.5), 3.5);
        let mut row = [1.0, 2.0];
        uw.scale_jacobian_row(99, &mut row);
        assert_eq!(row, [1.0, 2.0]);
        assert_eq!(uw.covariance_scale(4.2), 4.2);

        let w = Weighted {
            inv_sigma: DVector::from_vec(vec![2.0, 4.0]),
        };
        assert_eq!(w.scale_residual(0, 3.0), 6.0);
        assert_eq!(w.scale_residual(99, 3.0), 3.0);
        let mut row = [1.0, 2.0];
        w.scale_jacobian_row(1, &mut row);
        assert_eq!(row, [4.0, 8.0]);
        w.scale_jacobian_row(99, &mut row);
        assert_eq!(row, [4.0, 8.0]);
        assert_eq!(w.covariance_scale(4.2), 1.0);
    }

    #[test]
    fn default_numerical_jacobian_matches_analytical_and_handles_non_finite() {
        let p = SVector::from([3.0, 0.5]);
        let x = 2.0;
        let row = NumericExpModel.jacobian_row(&x, &p);
        assert!(row.is_some());
        if let Some([d_a, d_lambda]) = row {
            let exp_val = (-0.5_f64 * 2.0).exp();
            assert!((d_a - exp_val).abs() < 1e-9);
            assert!((d_lambda - (-3.0 * 2.0 * exp_val)).abs() < 1e-9);
        }

        assert_eq!(
            FailingEvalModel.jacobian_row(&1.0, &SVector::from([1.0])),
            None
        );
    }

    #[test]
    fn residuals_and_jacobian_reject_non_finite_values() -> Result<(), ProblemError> {
        let p = GenericFitProblem::new(
            FailingEvalModel,
            vec![0.0, 1.0],
            DVector::from_vec(vec![0.0, 1.0]),
            [1.0],
        )?;
        assert!(p.residuals().is_none());
        assert!(p.jacobian().is_none());
        assert_eq!(p.fit_statistics().err(), Some(StatsError::EvaluationFailed));
        Ok(())
    }

    #[test]
    fn fit_statistics_reports_dof_and_singular_matrix_errors() -> Result<(), ProblemError> {
        let empty = GenericFitProblem::new(LinearModel, vec![], DVector::from_vec(vec![]), [1.0, 0.0])?;
        assert_eq!(
            empty.fit_statistics().err(),
            Some(StatsError::InsufficientDegreesOfFreedom {
                data_points: 0,
                params: 2,
            })
        );

        let exact_dof_zero = GenericFitProblem::new(
            LinearModel,
            vec![0.0, 1.0],
            DVector::from_vec(vec![1.0, 3.0]),
            [2.0, 1.0],
        )?;
        assert_eq!(
            exact_dof_zero.fit_statistics().err(),
            Some(StatsError::InsufficientDegreesOfFreedom {
                data_points: 2,
                params: 2,
            })
        );

        let singular = GenericFitProblem::new(
            CollinearModel,
            vec![1.0, 2.0, 3.0, 4.0],
            DVector::from_vec(vec![2.0, 4.0, 6.0, 8.0]),
            [1.0, 1.0],
        )?;
        assert_eq!(
            singular.fit_statistics().err(),
            Some(StatsError::SingularNormalMatrix)
        );
        Ok(())
    }

    #[test]
    fn find_min_handles_valid_and_invalid_intervals() -> Result<(), ProblemError> {
        // f(x) = (x - 2)^2 + 3 = x^2 - 4x + 7 -> minimum at x = 2, y = 3
        let problem = GenericFitProblem::new(
            QuadraticModel,
            vec![0.0],
            DVector::from_vec(vec![7.0]),
            [1.0, -4.0, 7.0],
        )?;

        assert_eq!(problem.find_min(0.0, 4.0, 0), None);
        assert_eq!(problem.find_min(4.0, 0.0, 10), None);
        assert_eq!(problem.find_min(f64::NAN, 4.0, 10), None);
        assert_eq!(problem.find_min(0.0, f64::INFINITY, 10), None);

        // Single step evaluates start
        assert_eq!(problem.find_min(2.0, 5.0, 1), Some((2.0, 3.0)));

        // Endpoints are included: on [0.0, 1.0], minimum is at right endpoint x = 1.0 (y = 4.0)
        assert_eq!(problem.find_min(0.0, 1.0, 11), Some((1.0, 4.0)));

        // Interior minimum hit exactly on odd grid
        let min = problem.find_min(0.0, 4.0, 41);
        assert!(min.is_some());
        if let Some((x, y)) = min {
            assert!((x - 2.0).abs() < 1e-12);
            assert!((y - 3.0).abs() < 1e-12);
        }

        // Model returning NaN everywhere yields None
        let nan_problem = GenericFitProblem::new(
            FailingEvalModel,
            vec![0.0],
            DVector::from_vec(vec![0.0]),
            [1.0],
        )?;
        assert_eq!(nan_problem.find_min(0.0, 1.0, 10), None);
        Ok(())
    }

    #[test]
    fn accessors_and_predict_work() -> Result<(), ProblemError> {
        let problem = GenericFitProblem::new(
            LinearModel,
            vec![1.0, 2.0, 3.0],
            DVector::from_vec(vec![5.0, 8.0, 11.0]),
            [3.0, 2.0],
        )?;
        assert_eq!(problem.x(), &[1.0, 2.0, 3.0]);
        assert_eq!(problem.y(), &[5.0, 8.0, 11.0]);
        assert_eq!(problem.params(), &SVector::from([3.0, 2.0]));
        assert_eq!(problem.predict(&4.0), 14.0);
        Ok(())
    }
}

//! Generische, Zero-Cost Levenberg-Marquardt Fitting-Library für nichtlineare kleinste Quadrate.
//!
//! Unterstützt 1D-, 2D- und N-D-Modelle (z. B. `f64`, `(f64, f64)`, `[f64; D]`) sowie
//! gekoppeltes Multi-Channel- und Global-Fitting über beliebige Eingabetypen `X`, gewichtete
//! Kleinste-Quadrate-Fits (absolut [`Weighted`] & relativ [`RelativeWeighted`]),
//! Stack-allokierte Parameter-Schranken und Fixierungen (`[ParamBound; N]`),
//! Kovarianz-Statistiken inkl. Korrelationsmatrix, Konfidenzbändern und Fehlerfortpflanzung
//! sowie präzise 1D-Kurvenanalyse ([`GenericFitProblem::find_min`], [`GenericFitProblem::find_max`],
//! [`GenericFitProblem::find_level`], [`GenericFitProblem::find_fwhm`]).

mod bounds;
mod brent;

use levenberg_marquardt::LeastSquaresProblem;
use nalgebra::base::storage::Owned;
use nalgebra::{Const, DMatrix, DVector, Dyn, OMatrix, OVector, SMatrix, SVector};
use thiserror::Error;

pub use bounds::{BoundError, Bounded, ParamBound, ParamConstraints, Unbounded};
pub use brent::Fwhm;
pub use levenberg_marquardt::{LevenbergMarquardt, MinimizationReport};
pub use nalgebra;

/// Trait für mathematische Modelle mit Eingabetyp `X` und `N` Parametern.
///
/// - Standardmäßig ist `X = f64` für klassisches 1D-Curve-Fitting.
/// - Für 2D- oder N-D-Fitting (z. B. Flächen/Felder) kann `X` ein Tupel, Array oder
///   Vektor sein (z. B. `(f64, f64)`, `[f64; D]`, `SVector<f64, D>`).
/// - Für Multi-Channel- oder Global-Fitting kann `X` ein beliebiges `enum`
///   oder `struct` sein (z. B. `(Channel, f64)`).
/// - Für schnelle Ad-hoc-Modelle ohne eigenes `struct` stehen [`FnModel`] und
///   [`GenericFitProblem::from_fn`] zur Verfügung.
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

/// Zero-Cost-Adapter, der eine Closure oder Funktion `Fn(&X, &SVector<f64, N>) -> f64`
/// als [`FitModel`] kapselt (nutzt automatisch die numerische Jacobi-Matrix).
///
/// # Beispiel
///
/// ```rust
/// use chifit::nalgebra::DVector;
/// use chifit::{GenericFitProblem, LevenbergMarquardt};
///
/// let x = vec![0.0, 1.0, 2.0, 3.0];
/// let y = DVector::from_vec(vec![1.0, 3.0, 5.0, 7.0]);
///
/// let problem = GenericFitProblem::from_fn(x, y, [0.5, 0.0], |x, p| p[0] * x + p[1]).unwrap();
/// let (res, report) = LevenbergMarquardt::new().minimize(problem);
/// assert!(report.termination.was_successful());
/// assert!((res.params()[0] - 2.0).abs() < 1e-7);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct FnModel<F>(pub F);

impl<X, const N: usize, F> FitModel<X, N> for FnModel<F>
where
    F: Fn(&X, &SVector<f64, N>) -> f64,
{
    #[inline]
    fn eval(&self, x: &X, params: &SVector<f64, N>) -> f64 {
        (self.0)(x, params)
    }
}

/// Fehler beim Erstellen und Validieren eines [`GenericFitProblem`].
///
/// Alle Varianten verhindern Laufzeit-Panics sowie das Einschleusen von `NaN`- oder
/// `inf`-Werten in den Levenberg-Marquardt-Solver. Der Typ implementiert [`std::fmt::Display`]
/// und [`std::error::Error`] und lässt sich via `?` direkt in [`FitError`] oder
/// `Box<dyn std::error::Error>` umwandeln.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProblemError {
    /// Die Anzahl der `x`- und `y`-Werte stimmt nicht überein.
    #[error("length mismatch between x ({x_len}) and y ({y_len})")]
    LengthMismatch {
        /// Anzahl der übergebenen Eingabepunkte `x`.
        x_len: usize,
        /// Anzahl der übergebenen Messwerte `y`.
        y_len: usize,
    },
    /// Mindestens ein Messwert `y[index]` ist `NaN` oder unendlich (`±inf`).
    #[error("non-finite observation y at index {index}")]
    InvalidObservation {
        /// 0-basierter Index des ersten ungültigen Messwerts in `y`.
        index: usize,
    },
    /// Mindestens ein Startparameter `initial_guess[index]` ist `NaN` oder unendlich (`±inf`).
    #[error("non-finite initial parameter at index {index}")]
    InvalidInitialGuess {
        /// 0-basierter Index des ersten ungültigen Startparameters.
        index: usize,
    },
}

/// Fehler beim Validieren von Messunsicherheiten (`sigma_y`) für Weighted Least Squares.
///
/// Implementiert [`std::fmt::Display`] und [`std::error::Error`] und konvertiert über `?`
/// automatisch in [`FitError`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WeightError {
    /// Die Anzahl der Unsicherheiten stimmt nicht mit der Anzahl der Datenpunkte überein.
    #[error("length mismatch for uncertainties: expected {expected}, got {got}")]
    LengthMismatch {
        /// Erwartete Länge (entspricht `y.len()`).
        expected: usize,
        /// Tatsächliche Länge des übergebenen `sigma_y`-Vektors.
        got: usize,
    },
    /// Mindestens ein `sigma_y[index]` ist `<= 0`, `NaN`, `inf` oder so klein (subnormal),
    /// dass der Kehrwert `1.0 / sigma_i` zu `inf` überläuft.
    #[error("invalid uncertainty sigma_y at index {index}: must be finite, > 0, and invertible")]
    InvalidSigma {
        /// 0-basierter Index des ersten ungültigen Unsicherheitswerts.
        index: usize,
    },
}

/// Fehler bei der statistischen Auswertung nach dem Fit ([`GenericFitProblem::fit_statistics`]).
///
/// Implementiert [`std::fmt::Display`] und [`std::error::Error`] und konvertiert über `?`
/// automatisch in [`FitError`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StatsError {
    /// Nicht genügend Datenpunkte (`N_data <= N_free_params`), sodass `dof <= 0`.
    #[error("insufficient degrees of freedom: {data_points} data points for {params} parameters")]
    InsufficientDegreesOfFreedom {
        /// Anzahl der vorhandenen Datenpunkte `N_data`.
        data_points: usize,
        /// Anzahl der freien Modellparameter `N_free_params`.
        params: usize,
    },
    /// Residuen, Jacobi-Matrix, Chi-Quadrat oder Normalmatrix `J^T * J` ergaben am aktuellen
    /// Punkt keinen endlichen Wert (z. B. durch `NaN` oder Überlauf).
    #[error("failed to evaluate finite residuals or Jacobian at the current parameters")]
    EvaluationFailed,
    /// Die Normalmatrix `J^T * J` (über die freien Parameter) ist singulär, nicht positiv definit
    /// (Cholesky-Zerlegung fehlgeschlagen) oder ihre Inverse enthält nicht-endliche Einträge —
    /// typischerweise ein Hinweis auf kollineare bzw. nicht identifizierbare Parameter.
    #[error("normal matrix (J^T * J) is singular or not positive definite")]
    SingularNormalMatrix,
}

/// Zusammenfassender Fehlertyp für alle fehlbaren Operationen in `chifit`.
///
/// Ermöglicht eine durchgehende Fehlerweitergabe per `?` über [`GenericFitProblem::new`],
/// [`GenericFitProblem::with_uncertainties`], [`GenericFitProblem::with_relative_uncertainties`],
/// [`GenericFitProblem::with_bounds`] und [`GenericFitProblem::fit_statistics`],
/// ohne `Box<dyn std::error::Error>` oder `anyhow` zu benötigen.
///
/// # Beispiel
///
/// ```rust
/// use chifit::nalgebra::DVector;
/// use chifit::{FitError, GenericFitProblem, LevenbergMarquardt, ParamBound};
///
/// fn run_fit() -> Result<f64, FitError> {
///     let x = vec![0.0, 1.0, 2.0, 3.0];
///     let y = DVector::from_vec(vec![1.0, 3.1, 4.9, 7.0]);
///     let sigma = DVector::from_element(4, 0.1);
///
///     let problem = GenericFitProblem::from_fn(x, y, [1.0, 0.0], |x, p| p[0] * x + p[1])?
///         .with_uncertainties(&sigma)?
///         .with_bounds([ParamBound::Lower(0.0), ParamBound::Free])?;
///     let (result, _report) = LevenbergMarquardt::new().minimize(problem);
///     let stats = result.fit_statistics()?;
///     Ok(stats.reduced_chi_squared)
/// }
///
/// assert!(run_fit().is_ok());
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FitError {
    /// Fehler beim Erstellen des Optimierungsproblems ([`ProblemError`]).
    #[error(transparent)]
    Problem(#[from] ProblemError),
    /// Fehler beim Validieren von Messunsicherheiten ([`WeightError`]).
    #[error(transparent)]
    Weight(#[from] WeightError),
    /// Fehler beim Konfigurieren von Parameter-Schranken ([`BoundError`]).
    #[error(transparent)]
    Bound(#[from] BoundError),
    /// Fehler bei der statistischen Auswertung ([`StatsError`]).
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

/// Validiert einen `sigma_y`-Vektor und erzeugt die vorberechneten Kehrwerte `1 / sigma_i`.
fn validate_and_invert_sigmas(
    sigma_y: &DVector<f64>,
    expected_len: usize,
) -> Result<DVector<f64>, WeightError> {
    if sigma_y.len() != expected_len {
        return Err(WeightError::LengthMismatch {
            expected: expected_len,
            got: sigma_y.len(),
        });
    }

    let mut inv_sigma = Vec::with_capacity(sigma_y.len());
    for (i, &s) in sigma_y.iter().enumerate() {
        if !s.is_finite() || s <= 0.0 {
            return Err(WeightError::InvalidSigma { index: i });
        }
        // Schutz gegen subnormale Werte (z. B. 1e-320), bei denen 1.0 / s zu +inf überläuft.
        let inv = 1.0 / s;
        if !inv.is_finite() {
            return Err(WeightError::InvalidSigma { index: i });
        }
        inv_sigma.push(inv);
    }

    Ok(DVector::from_vec(inv_sigma))
}

/// Speichert vorberechnete Kehrwerte `1 / sigma_i` für Weighted Least Squares (WLS)
/// mit **absoluten** Messunsicherheiten (`covariance_scale = 1.0`).
#[derive(Debug, Clone)]
pub struct Weighted {
    inv_sigma: DVector<f64>,
}

impl Weighting for Weighted {
    /// Skaliert das i-te Residuum mit `1 / sigma_i` (panic-frei via `.get(i)`).
    #[inline(always)]
    fn scale_residual(&self, i: usize, residual: f64) -> f64 {
        self.inv_sigma
            .get(i)
            .copied()
            .map_or(residual, |w| residual * w)
    }

    /// Skaliert alle Einträge der i-ten Jacobi-Zeile in-place mit `1 / sigma_i`.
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

/// Speichert vorberechnete Kehrwerte `1 / sigma_i` für Weighted Least Squares mit
/// **relativen** Unsicherheiten (`covariance_scale = reduced_chi_squared`).
///
/// Verwende diesen Typestate über [`GenericFitProblem::with_relative_uncertainties`], wenn
/// nur das Verhältnis der Fehlerbalken untereinander bekannt ist (z. B. `sigma_i ∝ y_i`),
/// der globale Skalenfaktor aber wie im ungewichteten Fall aus der empirischen Residualstreuung
/// geschätzt werden soll (`C = chi^2_red * (J^T W J)^-1`).
#[derive(Debug, Clone)]
pub struct RelativeWeighted {
    inv_sigma: DVector<f64>,
}

impl Weighting for RelativeWeighted {
    /// Skaliert das i-te Residuum mit `1 / sigma_i` (panic-frei via `.get(i)`).
    #[inline(always)]
    fn scale_residual(&self, i: usize, residual: f64) -> f64 {
        self.inv_sigma
            .get(i)
            .copied()
            .map_or(residual, |w| residual * w)
    }

    /// Skaliert alle Einträge der i-ten Jacobi-Zeile in-place mit `1 / sigma_i`.
    #[inline(always)]
    fn scale_jacobian_row<const N: usize>(&self, i: usize, row: &mut [f64; N]) {
        if let Some(&w) = self.inv_sigma.get(i) {
            for val in row.iter_mut() {
                *val *= w;
            }
        }
    }

    #[inline(always)]
    fn covariance_scale(&self, reduced_chi_squared: f64) -> f64 {
        reduced_chi_squared
    }
}

impl RelativeWeighted {
    /// Gibt eine Zero-Cost-Slice-Referenz auf die vorberechneten Kehrwerte `1 / sigma_i` zurück.
    #[inline]
    pub fn inv_sigmas(&self) -> &[f64] {
        self.inv_sigma.as_slice()
    }

    /// Rekonstruiert die relativen Unsicherheiten `sigma_i = 1 / (1 / sigma_i)`.
    pub fn sigmas(&self) -> DVector<f64> {
        self.inv_sigma.map(|inv| 1.0 / inv)
    }
}

/// Statistische Auswertung eines konvergierten Fits im physikalischen Parameterraum.
///
/// Bei eingefrorenen Parametern ([`ParamBound::Fixed`] / [`ParamBound::FixedAt`]) sind deren
/// Zeilen und Spalten in `covariance` sowie die zugehörigen Einträge in `std_errors` exakt `0.0`,
/// und `dof` berechnet sich als `N_data - N_free_params`.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct FitStatistics<const N: usize> {
    /// Geschätzte Parameter-Kovarianzmatrix `C` (N x N, Stack-allokiert).
    pub covariance: SMatrix<f64, N, N>,
    /// 1-Sigma-Standardfehler der Parameter: `sqrt(C[j, j])`.
    pub std_errors: SVector<f64, N>,
    /// Reduziertes Chi-Quadrat `||r||^2 / dof`.
    pub reduced_chi_squared: f64,
    /// Freiheitsgrade: `N_data - N_free_params`.
    pub dof: usize,
}

impl<const N: usize> FitStatistics<N> {
    /// Gibt die gesamte (nicht reduzierte) Residuenquadratsumme `chi^2 = reduced_chi_squared * dof` zurück.
    #[inline]
    pub fn chi_squared(&self) -> f64 {
        self.reduced_chi_squared * (self.dof as f64)
    }

    /// Berechnet die normierte Parameter-Korrelationsmatrix `R` (N x N, Stack-allokiert)
    /// mit Einträgen `R[i, j] = C[i, j] / (std_errors[i] * std_errors[j])` in `[-1.0, 1.0]`.
    ///
    /// Für eingefrorene Parameter (`std_errors[k] == 0.0`) werden sowohl Haupt- als auch
    /// Nebendiagonaleinträge ohne `NaN` auf `0.0` gesetzt.
    pub fn correlation(&self) -> SMatrix<f64, N, N> {
        let mut corr = SMatrix::<f64, N, N>::zeros();
        for i in 0..N {
            let si = self.std_errors[i];
            if si <= 0.0 || !si.is_finite() {
                continue;
            }
            corr[(i, i)] = 1.0;
            for j in (i + 1)..N {
                let sj = self.std_errors[j];
                let denom = si * sj;
                if sj > 0.0 && denom > 0.0 && denom.is_finite() {
                    let r = (self.covariance[(i, j)] / denom).clamp(-1.0, 1.0);
                    if r.is_finite() {
                        corr[(i, j)] = r;
                        corr[(j, i)] = r;
                    }
                }
            }
        }
        corr
    }

    /// Propagiert einen bekannten Parametergradienten `grad = ∇_p g(p)` über die volle
    /// Kovarianzmatrix `C` zur 1-Sigma-Unsicherheit `sqrt(max(0, grad^T * C * grad))`.
    pub fn uncertainty_from_gradient(&self, grad: &SVector<f64, N>) -> Option<f64> {
        if grad.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let cg = self.covariance * grad;
        let var = grad.dot(&cg);
        var.is_finite().then(|| var.max(0.0).sqrt())
    }

    /// Gaußsche Fehlerfortpflanzung erster Ordnung für eine beliebige abgeleitete Größe `g(p)`
    /// unter Berücksichtigung aller Parameter-Kovarianzen (Nebendiagonalelemente von `C`).
    ///
    /// Berechnet `(g(params), sigma_g)` mittels zentraler Finiter Differenzen für `∇_p g(params)`.
    /// Parameter mit Varianz `0.0` (z. B. fixierte Parameter) werden dabei nicht ausgelenkt.
    ///
    /// # Beispiel
    ///
    /// ```rust
    /// use chifit::nalgebra::{DVector, SVector};
    /// use chifit::{GenericFitProblem, LevenbergMarquardt};
    ///
    /// // Zeitkonstante tau = R * C mit Parametern R und C
    /// let x = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
    /// let y = DVector::from_vec(vec![10.0, 6.06, 3.68, 2.23, 1.35]);
    /// let problem = GenericFitProblem::from_fn(
    ///     x,
    ///     y,
    ///     [10.0, 2.0, 1.0],
    ///     |t, p| p[0] * (-t / (p[1] * p[2])).exp(),
    /// ).unwrap();
    /// // p[2] fixieren, damit R (p[1]) eindeutig identifizierbar ist:
    /// let problem = problem.with_bounds([
    ///     chifit::ParamBound::Free,
    ///     chifit::ParamBound::Lower(0.0),
    ///     chifit::ParamBound::FixedAt(1.0),
    /// ]).unwrap();
    /// let (res, _) = LevenbergMarquardt::new().minimize(problem);
    /// let stats = res.fit_statistics().unwrap();
    ///
    /// let (tau, tau_err) = stats.propagate(res.params(), |p| p[1] * p[2]).unwrap();
    /// assert!((tau - 2.0).abs() < 0.05);
    /// assert!(tau_err > 0.0);
    /// ```
    pub fn propagate<F>(&self, params: &SVector<f64, N>, g: F) -> Option<(f64, f64)>
    where
        F: Fn(&SVector<f64, N>) -> f64,
    {
        const H: f64 = 1e-6;
        let value = g(params);
        if !value.is_finite() {
            return None;
        }

        let mut grad = SVector::<f64, N>::zeros();
        let mut p_plus = *params;
        let mut p_minus = *params;

        for j in 0..N {
            // Fixierte bzw. varianzfreie Parameter tragen 0 zu grad^T * C * grad bei
            if self.std_errors[j] == 0.0 && self.covariance[(j, j)] == 0.0 {
                continue;
            }
            let step = H * params[j].abs().max(1.0);
            p_plus[j] = params[j] + step;
            p_minus[j] = params[j] - step;

            let g_plus = g(&p_plus);
            let g_minus = g(&p_minus);
            p_plus[j] = params[j];
            p_minus[j] = params[j];

            if !g_plus.is_finite() || !g_minus.is_finite() {
                return None;
            }
            let deriv = (g_plus - g_minus) / (2.0 * step);
            if !deriv.is_finite() {
                return None;
            }
            grad[j] = deriv;
        }

        let sigma = self.uncertainty_from_gradient(&grad)?;
        Some((value, sigma))
    }
}

/// Generischer Adapter zwischen einem [`FitModel`] und dem `levenberg_marquardt`-Solver.
///
/// - `M`: Das konkrete Modell
/// - `X`: Eingabetyp der Datenpunkte (Default: `f64`)
/// - `W`: Gewichtungsstrategie (Default: [`Unweighted`])
/// - `N`: Anzahl der Modellparameter (Compile-Zeit-Konstante)
/// - `C`: Parameter-Constraints (Default: [`Unbounded`], 0 Bytes Overhead)
pub struct GenericFitProblem<
    M,
    X = f64,
    W = Unweighted,
    const N: usize = 1,
    C = Unbounded,
> where
    M: FitModel<X, N>,
    W: Weighting,
    C: ParamConstraints<N>,
{
    model: M,
    x: Vec<X>,
    y: DVector<f64>,
    weighting: W,
    constraints: C,
    params: SVector<f64, N>,
}

impl<M, X, const N: usize> GenericFitProblem<M, X, Unweighted, N, Unbounded>
where
    M: FitModel<X, N>,
{
    /// Erstellt ein **ungewichtetes, unbeschränktes** Optimierungsproblem für beliebige Eingabetypen `X`.
    ///
    /// Die Eingabedaten werden vollständig validiert, bevor sie dem Solver übergeben werden,
    /// sodass zur Laufzeit keine Panics durch Längenabweichungen oder nicht-endliche Werte
    /// auftreten.
    ///
    /// # Fehler
    /// - [`ProblemError::LengthMismatch`], wenn `x.len() != y.len()`.
    /// - [`ProblemError::InvalidObservation`], wenn ein Messwert in `y` `NaN` oder `±inf` ist.
    /// - [`ProblemError::InvalidInitialGuess`], wenn ein Startparameter `NaN` oder `±inf` ist.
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
            constraints: Unbounded,
            // `SVector::from([f64; N])` konvertiert compile-zeitgeprüft ohne Slice-Assert.
            params: SVector::from(initial_guess),
        })
    }
}

impl<F, X, const N: usize> GenericFitProblem<FnModel<F>, X, Unweighted, N, Unbounded>
where
    F: Fn(&X, &SVector<f64, N>) -> f64,
{
    /// Erstellt ein Optimierungsproblem direkt aus einer Closure `|x, params| -> f64`,
    /// ohne ein eigenes Modell-`struct` definieren zu müssen.
    ///
    /// Da `x` und `initial_guess` vor der Closure übergeben werden (analog zu
    /// `nalgebra::DVector::from_fn`), inferiert der Compiler sowohl `X` als auch `N`
    /// in der Closure vollständig ohne Typannotationen.
    pub fn from_fn(
        x: Vec<X>,
        y: DVector<f64>,
        initial_guess: [f64; N],
        f: F,
    ) -> Result<Self, ProblemError> {
        Self::new(FnModel(f), x, y, initial_guess)
    }
}

impl<M, X, const N: usize, C> GenericFitProblem<M, X, Unweighted, N, C>
where
    M: FitModel<X, N>,
    C: ParamConstraints<N>,
{
    /// Wandelt das Problem per Typestate-Übergang in ein **absolut gewichtetes** Problem (WLS) um
    /// (`C = (J^T W J)^-1`, Skalierung `s^2 = 1.0`).
    ///
    /// Speichert einmalig die Kehrwerte `1 / sigma_i`, sodass in der heißen Solver-Schleife
    /// pro Residuum und Jacobi-Zeile nur schnelle Multiplikationen statt Divisionen anfallen.
    ///
    /// # Fehler
    /// - [`WeightError::LengthMismatch`], wenn `sigma_y` nicht dieselbe Länge wie `y` hat.
    /// - [`WeightError::InvalidSigma`], wenn ein Wert `<= 0`, nicht endlich oder so klein
    ///   (subnormal) ist, dass `1.0 / sigma_i` zu `inf` überläuft.
    pub fn with_uncertainties(
        self,
        sigma_y: &DVector<f64>,
    ) -> Result<GenericFitProblem<M, X, Weighted, N, C>, WeightError> {
        let inv_sigma = validate_and_invert_sigmas(sigma_y, self.y.len())?;
        Ok(GenericFitProblem {
            model: self.model,
            x: self.x,
            y: self.y,
            weighting: Weighted { inv_sigma },
            constraints: self.constraints,
            params: self.params,
        })
    }

    /// Wandelt das Problem per Typestate-Übergang in ein **relativ gewichtetes** Problem (WLS) um
    /// (`C = reduced_chi_squared * (J^T W J)^-1`).
    ///
    /// Ideal, wenn nur relative Gewichte / Fehlerverhältnisse bekannt sind und die absolute
    /// Varianzskala aus der empirischen Residualstreuung mitgeschätzt werden soll.
    pub fn with_relative_uncertainties(
        self,
        sigma_y: &DVector<f64>,
    ) -> Result<GenericFitProblem<M, X, RelativeWeighted, N, C>, WeightError> {
        let inv_sigma = validate_and_invert_sigmas(sigma_y, self.y.len())?;
        Ok(GenericFitProblem {
            model: self.model,
            x: self.x,
            y: self.y,
            weighting: RelativeWeighted { inv_sigma },
            constraints: self.constraints,
            params: self.params,
        })
    }
}

impl<M, X, W, const N: usize, C> GenericFitProblem<M, X, W, N, C>
where
    M: FitModel<X, N>,
    W: Weighting,
    C: ParamConstraints<N>,
{
    /// Konfiguriert Stack-allokierte Parameter-Schranken und/oder Fixierungen (`[ParamBound; N]`).
    ///
    /// Kann in beliebiger Reihenfolge vor oder nach [`Self::with_uncertainties`] bzw.
    /// [`Self::with_relative_uncertainties`] verkettet werden.
    ///
    /// # Fehler
    /// - [`BoundError::InvalidBound`], wenn Schranken `NaN`/`±inf` enthalten oder `min >= max` gilt.
    /// - [`BoundError::InitialGuessOutOfBounds`], wenn der aktuelle Startwert außerhalb der
    ///   Schranke liegt (Werte exakt auf dem abgeschlossenen Rand `min` bzw. `max` sind zulässig).
    pub fn with_bounds(
        mut self,
        bounds: [ParamBound; N],
    ) -> Result<GenericFitProblem<M, X, W, N, Bounded<N>>, BoundError> {
        let bounded = Bounded::new(bounds, &mut self.params)?;
        Ok(GenericFitProblem {
            model: self.model,
            x: self.x,
            y: self.y,
            weighting: self.weighting,
            constraints: bounded,
            params: self.params,
        })
    }
}

impl<M, X, W, const N: usize> GenericFitProblem<M, X, W, N, Bounded<N>>
where
    M: FitModel<X, N>,
    W: Weighting,
{
    /// Gibt das konfigurierte Stack-Array der [`ParamBound`]-Einträge zurück.
    #[inline]
    pub fn bounds(&self) -> &[ParamBound; N] {
        self.constraints.bounds()
    }
}

/// Zusätzliche Getter und Pull-Diagnose für absolut gewichtete Probleme (`W = Weighted`).
impl<M, X, const N: usize, C> GenericFitProblem<M, X, Weighted, N, C>
where
    M: FitModel<X, N>,
    C: ParamConstraints<N>,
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

    /// Berechnet die normierten **Pull-Residuen** `pull_i = (y_i - f(x_i, p)) / sigma_i`
    /// für die Ausreißer- und Residuendiagnose.
    ///
    /// Positive Werte bedeuten, dass der Messwert `y_i` oberhalb der gefitteten Kurve liegt.
    pub fn pulls(&self) -> Option<DVector<f64>> {
        self.compute_pulls(self.weighting.inv_sigmas())
    }
}

/// Zusätzliche Getter und Pull-Diagnose für relativ gewichtete Probleme (`W = RelativeWeighted`).
impl<M, X, const N: usize, C> GenericFitProblem<M, X, RelativeWeighted, N, C>
where
    M: FitModel<X, N>,
    C: ParamConstraints<N>,
{
    /// Gibt die vorberechneten relativen Gewichte `1 / sigma_i` als Slice zurück (ohne Allokation).
    #[inline]
    pub fn inv_sigmas(&self) -> &[f64] {
        self.weighting.inv_sigmas()
    }

    /// Rekonstruiert den relativen Unsicherheitsvektor `sigma_y`.
    pub fn sigmas(&self) -> DVector<f64> {
        self.weighting.sigmas()
    }

    /// Berechnet die gewichteten Residuen `(y_i - f(x_i, p)) / sigma_i`.
    pub fn pulls(&self) -> Option<DVector<f64>> {
        self.compute_pulls(self.weighting.inv_sigmas())
    }
}

impl<M, X, W, const N: usize, C> GenericFitProblem<M, X, W, N, C>
where
    M: FitModel<X, N>,
    W: Weighting,
    C: ParamConstraints<N>,
{
    /// Gibt die aktuellen (bzw. nach dem Fit finalen) **physikalischen** Parameter zurück.
    #[inline]
    pub fn params(&self) -> &SVector<f64, N> {
        &self.params
    }

    /// Gibt eine Referenz auf das zugrunde liegende [`FitModel`] zurück.
    #[inline]
    pub fn model(&self) -> &M {
        &self.model
    }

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

    /// Wertet das Modell mit den aktuellen physikalischen Parametern für `x` aus.
    #[inline]
    pub fn predict(&self, x: &X) -> f64 {
        self.model.eval(x, &self.params)
    }

    /// Wertet das Modell am Punkt `x` zusammen mit seiner 1-Sigma-Konfidenzband-Unsicherheit
    /// `(y_pred, sigma_pred)` aus: `sigma_pred = sqrt(g(x)^T * C * g(x))` mit `g(x) = ∇_p f(x, p)`.
    ///
    /// Nutzt automatisch die analytische [`FitModel::jacobian_row`]-Implementierung (falls vorhanden)
    /// bzw. zentrale Finite Differenzen – funktioniert für beliebige 1D-, 2D-, Multi-Channel- und
    /// Global-Fitting-Domänen `X`.
    pub fn predict_with_uncertainty(
        &self,
        x: &X,
        stats: &FitStatistics<N>,
    ) -> Option<(f64, f64)> {
        let y = self.predict(x);
        if !y.is_finite() {
            return None;
        }
        let row = self.physical_jacobian_row(x)?;
        let grad = SVector::<f64, N>::from(row);
        let sigma = stats.uncertainty_from_gradient(&grad)?;
        Some((y, sigma))
    }

    /// Bequeme Kurzform für [`FitStatistics::propagate`] mit den aktuellen Parametern `self.params()`.
    pub fn propagate<F>(&self, stats: &FitStatistics<N>, g: F) -> Option<(f64, f64)>
    where
        F: Fn(&SVector<f64, N>) -> f64,
    {
        stats.propagate(&self.params, g)
    }

    /// Berechnet die ungewichteten Residuen `y_i - f(x_i, p)` für alle gespeicherten Messpunkte.
    pub fn unweighted_residuals(&self) -> Option<DVector<f64>> {
        let mut out = Vec::with_capacity(self.x.len());
        for (x_i, &y_i) in self.x.iter().zip(self.y.iter()) {
            let pred = self.model.eval(x_i, &self.params);
            let diff = y_i - pred;
            if !diff.is_finite() {
                return None;
            }
            out.push(diff);
        }
        Some(DVector::from_vec(out))
    }

    fn compute_pulls(&self, inv_sigmas: &[f64]) -> Option<DVector<f64>> {
        let mut out = Vec::with_capacity(self.x.len());
        for ((x_i, &y_i), &inv_s) in self.x.iter().zip(self.y.iter()).zip(inv_sigmas.iter()) {
            let pred = self.model.eval(x_i, &self.params);
            let pull = (y_i - pred) * inv_s;
            if !pull.is_finite() {
                return None;
            }
            out.push(pull);
        }
        Some(DVector::from_vec(out))
    }

    #[inline]
    fn physical_jacobian_row(&self, x_i: &X) -> Option<[f64; N]> {
        self.model
            .jacobian_row(x_i, &self.params)
            .or_else(|| self.constraints.fallback_jacobian_row(&self.model, x_i, &self.params))
    }

    /// Gewichtete Jacobi-Matrix bezgl. der **physikalischen** Parameter `p` (ohne `dp/du`).
    fn weighted_physical_jacobian(&self) -> Option<OMatrix<f64, Dyn, Const<N>>> {
        let rows = self.x.len();
        let mut jac = OMatrix::<f64, Dyn, Const<N>>::zeros(rows);

        for (i, x_i) in self.x.iter().enumerate() {
            let mut row = self.physical_jacobian_row(x_i)?;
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

    /// Berechnet Kovarianzmatrix, 1-Sigma-Standardfehler und reduziertes Chi-Quadrat am Optimum.
    ///
    /// Die Parameter-Kovarianzmatrix ergibt sich über eine Cholesky-Zerlegung der Normalmatrix
    /// als `C = s^2 * (J^T * J)^-1`:
    /// - Bei [`Unweighted`] und [`RelativeWeighted`] wird `s^2 = ||r||^2 / dof` verwendet.
    /// - Bei [`Weighted`] wird `s^2 = 1.0` verwendet (absolute Messunsicherheiten `sigma_y`).
    /// - Sind einzelne Parameter per [`ParamBound::Fixed`] / [`ParamBound::FixedAt`] eingefroren,
    ///   wird die Cholesky-Inversion automatisch auf den freien Parameter-Unterraum beschränkt
    ///   (`dof = N_data - N_free`) und für fixierte Parameter `0.0` in `covariance`/`std_errors`
    ///   eingetragen.
    ///
    /// # Fehler
    /// - [`StatsError::InsufficientDegreesOfFreedom`], wenn `x.len() <= N_free`.
    /// - [`StatsError::EvaluationFailed`], wenn Residuen, Jacobi-Matrix, reduziertes Chi-Quadrat
    ///   oder `J^T * J` nicht endlich ausgewertet werden können.
    /// - [`StatsError::SingularNormalMatrix`], wenn `J^T * J` auf den freien Parametern nicht
    ///   positiv definit ist oder die resultierende Kovarianzmatrix nicht-endliche Einträge enthält.
    pub fn fit_statistics(&self) -> Result<FitStatistics<N>, StatsError> {
        let data_points = self.x.len();
        let free_params = N.saturating_sub(self.constraints.fixed_count());
        let dof = data_points.checked_sub(free_params).filter(|&d| d > 0).ok_or(
            StatsError::InsufficientDegreesOfFreedom {
                data_points,
                params: free_params,
            },
        )?;

        let residuals = self.residuals().ok_or(StatsError::EvaluationFailed)?;
        let jac = self
            .weighted_physical_jacobian()
            .ok_or(StatsError::EvaluationFailed)?;

        let reduced_chi_squared = residuals.norm_squared() / dof as f64;
        if !reduced_chi_squared.is_finite() {
            return Err(StatsError::EvaluationFailed);
        }

        // Normalmatrix J_p^T * J_p (inkl. WLS-Skalierung 1 / sigma_i in J_p)
        let jtj: SMatrix<f64, N, N> = jac.tr_mul(&jac);
        if jtj.iter().any(|v| !v.is_finite()) {
            return Err(StatsError::EvaluationFailed);
        }

        let inv_jtj = if free_params == N {
            // Zero-Heap-Fastpath für alle freien Parameter
            jtj.cholesky()
                .ok_or(StatsError::SingularNormalMatrix)?
                .inverse()
        } else if free_params == 0 {
            SMatrix::<f64, N, N>::zeros()
        } else {
            // Reduzierte Cholesky-Zerlegung ausschließlich auf den freien Parametern
            let mut free_idx = [0usize; N];
            let mut count = 0usize;
            for (j, slot) in free_idx.iter_mut().enumerate() {
                if !self.constraints.is_fixed(j) && count < free_params {
                    *slot = j;
                    count += 1;
                }
            }
            let active = &free_idx[..count];
            let mut sub = DMatrix::<f64>::zeros(count, count);
            for (r, &ir) in active.iter().enumerate() {
                for (c, &ic) in active.iter().enumerate() {
                    sub[(r, c)] = jtj[(ir, ic)];
                }
            }
            let sub_inv = sub
                .cholesky()
                .ok_or(StatsError::SingularNormalMatrix)?
                .inverse();

            let mut full_inv = SMatrix::<f64, N, N>::zeros();
            for (r, &ir) in active.iter().enumerate() {
                for (c, &ic) in active.iter().enumerate() {
                    full_inv[(ir, ic)] = sub_inv[(r, c)];
                }
            }
            full_inv
        };

        let scale = self.weighting.covariance_scale(reduced_chi_squared);
        let covariance = inv_jtj * scale;
        if covariance.iter().any(|v| !v.is_finite()) {
            return Err(StatsError::SingularNormalMatrix);
        }

        // Diagonale vor sqrt() auf >= 0 klemmen, um -0.0 / Rundungsrauschen abzufangen
        let std_errors = covariance.diagonal().map(|var| var.max(0.0).sqrt());

        Ok(FitStatistics {
            covariance,
            std_errors,
            reduced_chi_squared,
            dof,
        })
    }
}

impl<M, X, W, const N: usize, C> LeastSquaresProblem<f64, Dyn, Const<N>>
    for GenericFitProblem<M, X, W, N, C>
where
    M: FitModel<X, N>,
    W: Weighting,
    C: ParamConstraints<N>,
{
    type ParameterStorage = Owned<f64, Const<N>>;
    type ResidualStorage = Owned<f64, Dyn>;
    type JacobianStorage = Owned<f64, Dyn, Const<N>>;

    fn set_params(&mut self, params: &OVector<f64, Const<N>>) {
        self.constraints.set_solver_params(params, &mut self.params);
    }

    fn params(&self) -> OVector<f64, Const<N>> {
        self.constraints.solver_params(&self.params)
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
            let mut row = self.physical_jacobian_row(x_i)?;
            self.constraints.scale_jacobian_params(&mut row);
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
        assert_std_error::<BoundError>();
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

        let bound_err = BoundError::InvalidBound { index: 4 };
        assert!(bound_err.to_string().contains("4"));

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

        let fit_from_bound: FitError = bound_err.clone().into();
        assert_eq!(fit_from_bound.to_string(), bound_err.to_string());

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
    fn with_uncertainties_and_relative_uncertainties_validate_sigmas() -> Result<(), FitError> {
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
            assert_eq!(
                make_problem()?.with_relative_uncertainties(&sigmas).err(),
                Some(WeightError::InvalidSigma { index: 1 }),
                "expected InvalidSigma for relative {bad:?}"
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
    fn unweighted_is_zero_sized_and_weightings_are_panic_free_on_oob() {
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

        let rw = RelativeWeighted {
            inv_sigma: DVector::from_vec(vec![2.0, 4.0]),
        };
        assert_eq!(rw.scale_residual(0, 3.0), 6.0);
        assert_eq!(rw.covariance_scale(4.2), 4.2);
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
        assert!(p.unweighted_residuals().is_none());
        assert_eq!(p.fit_statistics().err(), Some(StatsError::EvaluationFailed));
        Ok(())
    }

    #[test]
    fn fit_statistics_reports_dof_and_singular_matrix_errors_and_fixing_resolves_collinearity()
    -> Result<(), FitError> {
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

        // Fixieren eines der beiden kollinearen Parameter macht das Problem identifizierbar!
        let resolved = singular.with_bounds([ParamBound::Free, ParamBound::FixedAt(0.5)])?;
        let (fitted, report) = LevenbergMarquardt::new().minimize(resolved);
        assert!(report.termination.was_successful());
        assert!((fitted.params()[0] - 1.5).abs() < 1e-10);
        assert_eq!(fitted.params()[1], 0.5);

        let stats = fitted.fit_statistics()?;
        assert_eq!(stats.dof, 3); // 4 Datenpunkte - 1 freier Parameter
        assert_eq!(stats.std_errors[1], 0.0);
        let corr = stats.correlation();
        assert_eq!(corr[(1, 1)], 0.0);
        assert_eq!(corr[(0, 1)], 0.0);
        Ok(())
    }

    #[test]
    fn find_min_and_find_max_handle_valid_and_invalid_intervals() -> Result<(), ProblemError> {
        let problem = GenericFitProblem::new(
            QuadraticModel,
            vec![0.0],
            DVector::from_vec(vec![7.0]),
            [1.0, -4.0, 7.0],
        )?;

        for &(a, b, steps) in &[
            (0.0, 4.0, 0),
            (4.0, 0.0, 10),
            (f64::NAN, 4.0, 10),
            (0.0, f64::INFINITY, 10),
        ] {
            assert_eq!(problem.find_min(a, b, steps), None);
            assert_eq!(problem.find_max(a, b, steps), None);
        }

        assert_eq!(problem.find_min(2.0, 5.0, 1), Some((2.0, 3.0)));
        assert_eq!(problem.find_max(2.0, 5.0, 1), Some((2.0, 3.0)));
        assert_eq!(problem.find_min(1.0, 1.0, 20), Some((1.0, 4.0)));
        assert_eq!(problem.find_max(1.0, 1.0, 20), Some((1.0, 4.0)));

        assert_eq!(problem.find_min(0.0, 1.0, 11), Some((1.0, 4.0)));
        assert_eq!(problem.find_max(0.0, 1.0, 11), Some((0.0, 7.0)));

        let min = problem.find_min(0.0, 4.0, 2);
        assert!(min.is_some());
        if let Some((x, y)) = min {
            assert!((x - 2.0).abs() < 1e-7, "x = {x}");
            assert!((y - 3.0).abs() < 1e-12, "y = {y}");
        }

        let nan_problem = GenericFitProblem::new(
            FailingEvalModel,
            vec![0.0],
            DVector::from_vec(vec![0.0]),
            [1.0],
        )?;
        assert_eq!(nan_problem.find_min(0.0, 1.0, 10), None);
        assert_eq!(nan_problem.find_max(0.0, 1.0, 10), None);
        Ok(())
    }

    #[test]
    fn find_min_and_find_max_brent_refine_off_grid_irrational_extrema() -> Result<(), ProblemError> {
        let x_star = std::f64::consts::SQRT_2;
        let y_star = std::f64::consts::PI;

        let min_problem = GenericFitProblem::new(
            QuadraticModel,
            vec![0.0],
            DVector::from_vec(vec![0.0]),
            [1.0, -2.0 * x_star, x_star * x_star + y_star],
        )?;

        let min = min_problem.find_min(0.0, 4.0, 10);
        assert!(min.is_some());
        if let Some((x, y)) = min {
            assert!((x - x_star).abs() < 1e-7, "expected {x_star}, got {x}");
            assert!((y - y_star).abs() < 1e-12, "expected {y_star}, got {y}");
        }

        let x_peak = std::f64::consts::E;
        let y_peak = 5.0;
        let max_problem = GenericFitProblem::new(
            QuadraticModel,
            vec![0.0],
            DVector::from_vec(vec![0.0]),
            [-1.0, 2.0 * x_peak, y_peak - x_peak * x_peak],
        )?;

        let max = max_problem.find_max(0.0, 5.0, 10);
        assert!(max.is_some());
        if let Some((x, y)) = max {
            assert!((x - x_peak).abs() < 1e-7, "expected {x_peak}, got {x}");
            assert!((y - y_peak).abs() < 1e-12, "expected {y_peak}, got {y}");
        }
        Ok(())
    }

    #[test]
    fn find_min_and_find_max_locate_global_extremum_on_multimodal_curve() -> Result<(), ProblemError>
    {
        struct TiltedSine;
        impl FitModel<f64, 1> for TiltedSine {
            fn eval(&self, x: &f64, p: &SVector<f64, 1>) -> f64 {
                x.sin() + p[0] * x
            }
        }

        let problem =
            GenericFitProblem::new(TiltedSine, vec![0.0], DVector::from_vec(vec![0.0]), [0.1])?;

        let expected_min_x = 2.0 * std::f64::consts::PI - (-0.1_f64).acos();
        let expected_min_y = expected_min_x.sin() + 0.1 * expected_min_x;

        let min = problem.find_min(0.0, 12.0, 100);
        assert!(min.is_some());
        if let Some((x, y)) = min {
            assert!((x - expected_min_x).abs() < 1e-6);
            assert!((y - expected_min_y).abs() < 1e-11);
        }

        let expected_max_x = 2.0 * std::f64::consts::PI + (-0.1_f64).acos();
        let expected_max_y = expected_max_x.sin() + 0.1 * expected_max_x;

        let max = problem.find_max(0.0, 12.0, 100);
        assert!(max.is_some());
        if let Some((x, y)) = max {
            assert!((x - expected_max_x).abs() < 1e-6);
            assert!((y - expected_max_y).abs() < 1e-11);
        }
        Ok(())
    }

    #[test]
    fn find_level_all_levels_and_fwhm_reach_machine_precision() -> Result<(), ProblemError> {
        // sin(x) auf [0.5, 10.0]: Nullstellen bei pi, 2*pi, 3*pi
        let sine = GenericFitProblem::from_fn(
            vec![0.0_f64],
            DVector::from_vec(vec![0.0]),
            [1.0],
            |x, p| p[0] * x.sin(),
        )?;

        let first = sine.find_level(0.0, 0.5, 10.0, 50);
        assert!(first.is_some());
        if let Some(x0) = first {
            assert!((x0 - std::f64::consts::PI).abs() < 1e-12);
        }

        let all = sine.find_all_levels(0.0, 0.5, 10.0, 50);
        assert_eq!(all.len(), 3);
        for (k, &root) in all.iter().enumerate() {
            let expected = (k + 1) as f64 * std::f64::consts::PI;
            assert!((root - expected).abs() < 1e-12);
        }

        // Lorentz-Peak: f(x) = A / (1 + ((x - x0) / gamma)^2) + B -> exakte FWHM = 2 * gamma
        let gamma = 0.17_f64;
        let lorentz = GenericFitProblem::from_fn(
            vec![0.0],
            DVector::from_vec(vec![0.0]),
            [4.0, 1.35, gamma, 0.8],
            |x, p| p[0] / (1.0 + ((x - p[1]) / p[2]).powi(2)) + p[3],
        )?;
        let fwhm = lorentz.find_fwhm(0.5, 2.5, 80, 0.8);
        assert!(fwhm.is_some());
        if let Some(res) = fwhm {
            assert!((res.width - 2.0 * gamma).abs() < 1e-7);
            assert!((res.x_left - (1.35 - gamma)).abs() < 1e-7);
            assert!((res.x_right - (1.35 + gamma)).abs() < 1e-7);
            assert!((res.half_max - 2.8).abs() < 1e-10);
        }
        Ok(())
    }
}

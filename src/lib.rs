//! Generische, Zero-Cost Levenberg-Marquardt Fitting-Library für nichtlineare kleinste Quadrate.
//!
//! Unterstützt 1D-, 2D- und N-D-Modelle (z. B. `f64`, `(f64, f64)`, `[f64; D]`) sowie
//! gekoppeltes Multi-Channel- und Global-Fitting über beliebige Eingabetypen `X`, gewichtete
//! Kleinste-Quadrate-Fits (WLS), Kovarianz-Statistiken sowie präzise 1D-Extrema-Suche
//! ([`GenericFitProblem::find_min`] / [`GenericFitProblem::find_max`] mit Brent-Verfeinerung).

use levenberg_marquardt::LeastSquaresProblem;
use nalgebra::base::storage::Owned;
use nalgebra::{Const, DVector, Dyn, OMatrix, OVector, SMatrix, SVector};
use thiserror::Error;

pub use levenberg_marquardt::{LevenbergMarquardt, MinimizationReport};
pub use nalgebra;

/// Trait für mathematische Modelle mit Eingabetyp `X` und `N` Parametern.
///
/// - Standardmäßig ist `X = f64` für klassisches 1D-Curve-Fitting.
/// - Für 2D- oder N-D-Fitting (z. B. Flächen/Felder) kann `X` ein Tupel, Array oder
///   Vektor sein (z. B. `(f64, f64)`, `[f64; D]`, `SVector<f64, D>`).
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

/// Fehler beim Erstellen und Validieren eines [`GenericFitProblem`].
///
/// Alle Varianten verhindern Laufzeit-Panics sowie das Einschleusen von `NaN`- oder
/// `inf`-Werten in den Levenberg-Marquardt-Solver. Der Typ implementiert [`std::fmt::Display`]
/// und [`std::error::Error`] und lässt sich via `?` direkt in [`FitError`] oder
/// `Box<dyn std::error::Error>` umwandeln.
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
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StatsError {
    /// Nicht genügend Datenpunkte (`N_data <= N_params`), sodass `dof = N_data - N_params <= 0`.
    #[error("insufficient degrees of freedom: {data_points} data points for {params} parameters")]
    InsufficientDegreesOfFreedom {
        /// Anzahl der vorhandenen Datenpunkte `N_data`.
        data_points: usize,
        /// Anzahl der Modellparameter `N_params`.
        params: usize,
    },
    /// Residuen, Jacobi-Matrix, Chi-Quadrat oder Normalmatrix `J^T * J` ergaben am aktuellen
    /// Punkt keinen endlichen Wert (z. B. durch `NaN` oder Überlauf).
    #[error("failed to evaluate finite residuals or Jacobian at the current parameters")]
    EvaluationFailed,
    /// Die Normalmatrix `J^T * J` ist singulär, nicht positiv definit (Cholesky-Zerlegung
    /// fehlgeschlagen) oder ihre Inverse enthält nicht-endliche Einträge — typischerweise
    /// ein Hinweis auf kollineare bzw. nicht identifizierbare Parameter.
    #[error("normal matrix (J^T * J) is singular or not positive definite")]
    SingularNormalMatrix,
}

/// Zusammenfassender Fehlertyp für alle fehlbaren Operationen in `chifit`.
///
/// Ermöglicht eine durchgehende Fehlerweitergabe per `?` über [`GenericFitProblem::new`],
/// [`GenericFitProblem::with_uncertainties`] und [`GenericFitProblem::fit_statistics`],
/// ohne `Box<dyn std::error::Error>` oder `anyhow` zu benötigen.
///
/// # Beispiel
///
/// ```rust
/// use chifit::nalgebra::{DVector, SVector};
/// use chifit::{FitError, FitModel, GenericFitProblem, LevenbergMarquardt};
///
/// struct Line;
/// impl FitModel<f64, 2> for Line {
///     fn eval(&self, x: &f64, p: &SVector<f64, 2>) -> f64 {
///         p[0] * x + p[1]
///     }
/// }
///
/// fn run_fit() -> Result<f64, FitError> {
///     let x = vec![0.0, 1.0, 2.0, 3.0];
///     let y = DVector::from_vec(vec![1.0, 3.1, 4.9, 7.0]);
///     let sigma = DVector::from_element(4, 0.1);
///
///     let problem = GenericFitProblem::new(Line, x, y, [1.0, 0.0])?
///         .with_uncertainties(&sigma)?;
///     let (result, _report) = LevenbergMarquardt::new().minimize(problem);
///     let stats = result.fit_statistics()?;
///     Ok(stats.reduced_chi_squared)
/// }
///
/// assert!(run_fit().is_ok());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FitError {
    /// Fehler beim Erstellen des Optimierungsproblems ([`ProblemError`]).
    #[error(transparent)]
    Problem(#[from] ProblemError),
    /// Fehler beim Validieren von Messunsicherheiten ([`WeightError`]).
    #[error(transparent)]
    Weight(#[from] WeightError),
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

/// Speichert vorberechnete Kehrwerte `1 / sigma_i` für Weighted Least Squares (WLS).
#[derive(Debug, Clone)]
pub struct Weighted {
    inv_sigma: DVector<f64>,
}

impl Weighting for Weighted {
    /// Skaliert das i-te Residuum mit `1 / sigma_i`.
    ///
    /// Nutzt `.get(i)` statt direkter Indizierung, um Panics auch bei direktem
    /// Trait-Aufruf mit ungültigem Index auszuschließen. Innerhalb von
    /// [`GenericFitProblem`] ist `i < inv_sigma.len()` stets garantiert.
    #[inline(always)]
    fn scale_residual(&self, i: usize, residual: f64) -> f64 {
        self.inv_sigma
            .get(i)
            .copied()
            .map_or(residual, |w| residual * w)
    }

    /// Skaliert alle Einträge der i-ten Jacobi-Zeile in-place mit `1 / sigma_i`.
    ///
    /// Nutzt `.get(i)` für garantierte Panic-Freiheit.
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
            // `SVector::from([f64; N])` konvertiert compile-zeitgeprüft ohne Slice-Assert.
            params: SVector::from(initial_guess),
        })
    }

    /// Wandelt das Problem per Typestate-Übergang in ein **gewichtetes** Problem (WLS) um.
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
            // Schutz gegen subnormale Werte (z. B. 1e-320), bei denen 1.0 / s zu +inf überläuft.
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
    ///
    /// Die Parameter-Kovarianzmatrix ergibt sich über eine Stack-allokierte Cholesky-Zerlegung
    /// der Normalmatrix als `C = s^2 * (J^T * J)^-1`:
    /// - Bei [`Unweighted`] wird `s^2 = ||r||^2 / dof` (geschätzte Residualvarianz) verwendet.
    /// - Bei [`Weighted`] wird `s^2 = 1.0` verwendet (setzt absolute Messunsicherheiten `sigma_y`
    ///   voraus).
    ///
    /// # Fehler
    /// - [`StatsError::InsufficientDegreesOfFreedom`], wenn `x.len() <= N`.
    /// - [`StatsError::EvaluationFailed`], wenn Residuen, Jacobi-Matrix, reduziertes Chi-Quadrat
    ///   oder `J^T * J` nicht endlich ausgewertet werden können.
    /// - [`StatsError::SingularNormalMatrix`], wenn `J^T * J` nicht positiv definit ist oder
    ///   die resultierende Kovarianzmatrix nicht-endliche Einträge enthält.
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

        // Normalmatrix J^T * J (bereits inkl. WLS-Skalierung 1 / sigma_i in J)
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

/// Minimiert eine eindimensionale Zielfunktion `f` im offenen Klammerintervall `(a, b)`
/// mittels **Brents Methode** (Richard P. Brent, *Algorithms for Minimization without
/// Derivatives*, 1973, Kapitel 5).
///
/// # Funktionsweise
/// Das Verfahren kombiniert zwei Strategien ohne Ableitungen:
/// 1. **Inverse parabolische Interpolation** durch die drei zuletzt besten Stützstellen
///    `(x, w, v)` für superlineare Konvergenz auf glatten Kurven (typischerweise 5–15
///    Auswertungen).
/// 2. **Goldener-Schnitt-Fallback**, sobald der Parabelschritt außerhalb von `(a, b)` liegt,
///    die Konvergenz zu langsam ist (`|p| >= 0.5 * |q * e_prev|`) oder der Schritt zu dicht an
///    die Intervallgrenzen führt. Dadurch bleibt Konvergenz garantiert.
///
/// # Genauigkeit in `f64`
/// Nahe einem glatten Minimum verhält sich `f(x)` quadratisch (`f(x* + dx) ≈ f(x*) + 0.5*f''*dx^2`).
/// In IEEE-754-`f64` lässt sich `x*` daher grundsätzlich nur bis auf `O(sqrt(EPSILON) * |x*|)`
/// (`≈ 1.49e-8 * |x*|`) auflösen; `ABS_TOL = 1e-12` deckt zusätzlich Minima nahe `x* = 0` ab.
///
/// # Rückgabewert & Fehlerverhalten
/// - Gibt `None` zurück, wenn `a` oder `b` nicht endlich sind, `a >= b` gilt oder bereits
///   der erste innere Startpunkt einen nicht-endlichen Funktionswert (`NaN`/`inf`) liefert.
/// - Tritt während der Iteration ein nicht-endlicher Funktionswert auf, wird die Suche
///   sauber abgebrochen und das bis dahin beste endliche Paar `(x, f(x))` zurückgegeben.
fn brent_minimize<F>(mut a: f64, mut b: f64, f: F) -> Option<(f64, f64)>
where
    F: Fn(f64) -> f64,
{
    if !a.is_finite() || !b.is_finite() || a >= b {
        return None;
    }

    // Komplement zum Goldenen Schnitt: (3 - sqrt(5)) / 2 ≈ 0.3819660112501051
    const CGOLD: f64 = 0.381_966_011_250_105_1;
    // Sicherheitslimit gegen Endlosschleifen bei extrem flachen/verrauschten Kurven
    const MAX_ITER: usize = 100;
    // Absolute Mindesttoleranz für Minima nahe x = 0
    const ABS_TOL: f64 = 1e-12;
    let sqrt_eps = f64::EPSILON.sqrt();

    // Startpunkt im Goldenen Schnitt innerhalb (a, b)
    let mut x = a + CGOLD * (b - a);
    let mut fx = f(x);
    if !fx.is_finite() {
        return None;
    }

    // 3-Punkt-Historie für die parabolische Interpolation:
    // - `x` / `fx`: Punkt mit dem bisher kleinsten Funktionswert
    // - `w` / `fw`: Punkt mit dem zweitkleinsten Funktionswert
    // - `v` / `fv`: vorheriger Wert von `w` (drittbester Stützpunkt)
    let mut w = x;
    let mut v = x;
    let mut fw = fx;
    let mut fv = fx;

    // Schrittweiten-Historie:
    // - `d`: im aktuellen Schritt gewählter Versatz (u = x + d)
    // - `e`: Versatz aus dem vorletzten Schritt (Steuergröße für Parabel-Akzeptanz)
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _ in 0..MAX_ITER {
        let xm = 0.5 * (a + b);
        let tol1 = sqrt_eps * x.abs() + ABS_TOL;
        let tol2 = 2.0 * tol1;

        // Konvergenztest: `x` liegt innerhalb von `tol2` zu beiden Intervallgrenzen `a` und `b`
        // (äquivalent zu `max(x - a, b - x) <= tol2`).
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return Some((x, fx));
        }

        // Schritt 1: Parabolische Interpolation versuchen, sofern `e` oberhalb der Toleranz liegt
        let mut use_golden = true;
        if e.abs() > tol1 {
            // Scheitelpunkt-Versatz der Parabel durch (v, fv), (w, fw), (x, fx):
            //   u - x = -p / q
            // mit p = (x - v)^2*(fx - fw) - (x - w)^2*(fx - fv)
            // und q = 2 * [(x - v)*(fx - fw) - (x - w)*(fx - fv)].
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);

            // Vorzeichen so normieren, dass q > 0 gilt und d = p / q direkt den Versatz ergibt
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let e_temp = e;
            e = d;

            // Parabelschritt nur akzeptieren, wenn:
            // 1. q > 0 und p, q endlich (nicht kollinear / kein Überlauf),
            // 2. der Schritt kleiner als die Hälfte des vorletzten Schritts ist (Konvergenzgarantie),
            // 3. der neue Punkt x + p/q strikt innerhalb (a, b) liegt.
            if q > 0.0
                && p.is_finite()
                && q.is_finite()
                && p.abs() < (0.5 * q * e_temp).abs()
                && p > q * (a - x)
                && p < q * (b - x)
            {
                d = p / q;
                let u = x + d;
                // Auswertungen unmittelbar an den Rändern `a` oder `b` vermeiden
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if x < xm { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }

        // Schritt 2: Fallback auf sicheren Goldener-Schnitt-Schritt in das größere Teilintervall
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }

        // Mindestschrittweite `tol1` erzwingen, damit `u` von `x` numerisch unterscheidbar bleibt
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };

        let fu = f(u);
        if !fu.is_finite() {
            return Some((x, fx));
        }

        // Schritt 3: Klammerintervall [a, b] und 3-Punkt-Historie (x, w, v) aktualisieren
        if fu <= fx {
            // Neuer Bestpunkt gefunden: altes `x` wird zur neuen Intervallgrenze
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            // `x` bleibt Bestpunkt: `u` verengt das Klammerintervall
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }

    Some((x, fx))
}

/// Spezialisierte Hilfsmethoden ausschließlich für klassisches 1D-Fitting (`X = f64`).
impl<M, W, const N: usize> GenericFitProblem<M, f64, W, N>
where
    M: FitModel<f64, N>,
    W: Weighting,
{
    /// Sucht das globale Minimum der gefitteten 1D-Kurve im abgeschlossenen Intervall `[start, end]`.
    ///
    /// # Algorithmus
    /// Das Verfahren arbeitet zweistufig:
    /// 1. **Grober Grid-Search:** Wertet die Kurve an `steps` gleichmäßig verteilten Stützstellen
    ///    über `[start, end]` (inkl. beider Ränder `start` und `end`) aus, um bei multimodalen
    ///    Kurven zuverlässig das globale Tal zu lokalisieren.
    /// 2. **Brent-Verfeinerung:** Verfeinert das Minimum im lokalen Klammerintervall um den besten
    ///    Gitterpunkt mittels **Brents Methode** (parabolische Interpolation mit
    ///    Goldener-Schnitt-Fallback) ohne Ableitungen.
    ///
    /// # Parameter
    /// - `start`, `end`: Intervallgrenzen mit `start <= end` (beide endlich).
    /// - `steps`: Anzahl der Gitterpunkte in Phase 1. Für unimodale Kurven genügen bereits wenige
    ///   Stützstellen (z. B. `steps = 20..100`); bei stark oszillierenden Kurven sollte `steps`
    ///   groß genug gewählt werden, um jedes Tal mindestens einmal zu treffen.
    ///
    /// # Rückgabewert
    /// Gibt `Some((x_min, y_min))` zurück, oder `None`, wenn `steps == 0`, `start`/`end` nicht
    /// endlich sind, `start > end` gilt oder alle ausgewerteten Funktionswerte nicht endlich
    /// (`NaN`/`inf`) sind.
    ///
    /// # Beispiel
    ///
    /// ```rust
    /// use chifit::nalgebra::{DVector, SVector};
    /// use chifit::{FitModel, GenericFitProblem};
    ///
    /// struct Parabola;
    /// impl FitModel<f64, 3> for Parabola {
    ///     fn eval(&self, x: &f64, p: &SVector<f64, 3>) -> f64 {
    ///         p[0] * (x - p[1]).powi(2) + p[2]
    ///     }
    /// }
    ///
    /// let problem = GenericFitProblem::new(
    ///     Parabola,
    ///     vec![0.0],
    ///     DVector::from_vec(vec![0.0]),
    ///     [1.0, std::f64::consts::SQRT_2, 3.0],
    /// ).unwrap();
    ///
    /// let (x_min, y_min) = problem.find_min(0.0, 4.0, 20).unwrap();
    /// assert!((x_min - std::f64::consts::SQRT_2).abs() < 1e-7);
    /// assert!((y_min - 3.0).abs() < 1e-12);
    /// ```
    pub fn find_min(&self, start: f64, end: f64, steps: usize) -> Option<(f64, f64)> {
        self.find_extremum(start, end, steps, false)
    }

    /// Sucht das globale Maximum der gefitteten 1D-Kurve im abgeschlossenen Intervall `[start, end]`.
    ///
    /// Arbeitet analog zu [`Self::find_min`] zweistufig über einen Grid-Search mit `steps`
    /// Stützstellen (inkl. beider Ränder) und anschließender Verfeinerung mittels **Brents Methode**.
    ///
    /// # Rückgabewert
    /// Gibt `Some((x_max, y_max))` zurück, oder `None`, wenn `steps == 0`, `start`/`end` nicht
    /// endlich sind, `start > end` gilt oder alle ausgewerteten Funktionswerte nicht endlich
    /// (`NaN`/`inf`) sind.
    ///
    /// # Beispiel
    ///
    /// ```rust
    /// use chifit::nalgebra::{DVector, SVector};
    /// use chifit::{FitModel, GenericFitProblem};
    ///
    /// struct Gaussian;
    /// impl FitModel<f64, 3> for Gaussian {
    ///     fn eval(&self, x: &f64, p: &SVector<f64, 3>) -> f64 {
    ///         p[0] * (-0.5 * ((x - p[1]) / p[2]).powi(2)).exp()
    ///     }
    /// }
    ///
    /// let problem = GenericFitProblem::new(
    ///     Gaussian,
    ///     vec![0.0],
    ///     DVector::from_vec(vec![0.0]),
    ///     [5.0, 1.38, 0.1],
    /// ).unwrap();
    ///
    /// let (x_max, y_max) = problem.find_max(0.5, 2.5, 50).unwrap();
    /// assert!((x_max - 1.38).abs() < 1e-7);
    /// assert!((y_max - 5.0).abs() < 1e-12);
    /// ```
    pub fn find_max(&self, start: f64, end: f64, steps: usize) -> Option<(f64, f64)> {
        self.find_extremum(start, end, steps, true)
    }

    /// Gemeinsame zweistufige Implementierung (Grid-Search + Brent-Verfeinerung) für
    /// [`Self::find_min`] (`maximize = false`) und [`Self::find_max`] (`maximize = true`).
    ///
    /// Für die Maximierung wird das Vorzeichen der Zielfunktion negiert (`-f(x)`), sodass
    /// derselbe Minimierer [`brent_minimize`] verwendet werden kann; vor der Rückgabe wird
    /// der Funktionswert wieder zurücknegiert.
    fn find_extremum(
        &self,
        start: f64,
        end: f64,
        steps: usize,
        maximize: bool,
    ) -> Option<(f64, f64)> {
        if steps == 0 || !start.is_finite() || !end.is_finite() || start > end {
            return None;
        }

        // Zielfunktion, die stets minimiert wird: f(x) für find_min, -f(x) für find_max
        let eval_obj = |x: f64| {
            let y = self.predict(&x);
            if maximize { -y } else { y }
        };

        // Sonderfall: einzelner Punkt oder punktförmiges Intervall [start, start]
        if steps == 1 || start == end {
            let y = self.predict(&start);
            return y.is_finite().then_some((start, y));
        }

        // Inklusives Gitter auf [start, end]; der letzte Punkt nutzt exakt `end` ohne Rundungsdrift
        let denom = (steps - 1) as f64;
        let grid_x = |i: usize| {
            if i + 1 == steps {
                end
            } else {
                start + (end - start) * (i as f64 / denom)
            }
        };

        // Phase 1: Grober Grid-Search über das gesamte Intervall [start, end]
        let mut best: Option<(usize, f64, f64)> = None;
        for i in 0..steps {
            let x = grid_x(i);
            let obj = eval_obj(x);
            if obj.is_finite() && best.is_none_or(|(_, _, min_obj)| obj < min_obj) {
                best = Some((i, x, obj));
            }
        }

        let (best_idx, best_x, best_obj) = best?;

        // Phase 2: Lokales Klammerintervall [x_{i-1}, x_{i+1}] um den besten Gitterpunkt bilden.
        // Liegt der beste Punkt am Rand (`best_idx == 0` bzw. `steps - 1`), wird das angrenzende
        // Rand-Teilintervall durchsucht, um auch randnahe innere Extrema zu erfassen.
        let bracket_a = if best_idx == 0 {
            start
        } else {
            grid_x(best_idx - 1)
        };
        let bracket_b = if best_idx + 1 == steps {
            end
        } else {
            grid_x(best_idx + 1)
        };

        // Verfeinertes Ergebnis nur übernehmen, wenn es strikt besser als der beste Gitterpunkt
        // ist — dadurch bleiben exakte Rand-Extrema bei streng monotonen Kurven erhalten.
        if let Some((refined_x, refined_obj)) = brent_minimize(bracket_a, bracket_b, eval_obj)
            && refined_obj < best_obj
        {
            let y = if maximize { -refined_obj } else { refined_obj };
            return Some((refined_x, y));
        }

        let y = if maximize { -best_obj } else { best_obj };
        Some((best_x, y))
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
    fn find_min_and_find_max_handle_valid_and_invalid_intervals() -> Result<(), ProblemError> {
        // f(x) = (x - 2)^2 + 3 = x^2 - 4x + 7 -> minimum at x = 2, y = 3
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

        // Single step or degenerate interval [a, a] evaluates start
        assert_eq!(problem.find_min(2.0, 5.0, 1), Some((2.0, 3.0)));
        assert_eq!(problem.find_max(2.0, 5.0, 1), Some((2.0, 3.0)));
        assert_eq!(problem.find_min(1.0, 1.0, 20), Some((1.0, 4.0)));
        assert_eq!(problem.find_max(1.0, 1.0, 20), Some((1.0, 4.0)));

        // Boundary extrema are preserved on monotonic sub-interval [0.0, 1.0]
        // f(0) = 7.0 (max), f(1) = 4.0 (min)
        assert_eq!(problem.find_min(0.0, 1.0, 11), Some((1.0, 4.0)));
        assert_eq!(problem.find_max(0.0, 1.0, 11), Some((0.0, 7.0)));

        // Even with steps == 2, Brent finds the exact interior minimum on [0.0, 4.0]
        let min = problem.find_min(0.0, 4.0, 2);
        assert!(min.is_some());
        if let Some((x, y)) = min {
            assert!((x - 2.0).abs() < 1e-7, "x = {x}");
            assert!((y - 3.0).abs() < 1e-12, "y = {y}");
        }

        // Model returning NaN everywhere yields None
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
        // f(x) = (x - sqrt(2))^2 + pi = x^2 - 2*sqrt(2)*x + (2 + pi)
        let x_star = std::f64::consts::SQRT_2;
        let y_star = std::f64::consts::PI;

        let min_problem = GenericFitProblem::new(
            QuadraticModel,
            vec![0.0],
            DVector::from_vec(vec![0.0]),
            [1.0, -2.0 * x_star, x_star * x_star + y_star],
        )?;

        // Coarse grid (10 points -> grid spacing ~0.44), Brent refines x_star well beyond grid spacing
        let min = min_problem.find_min(0.0, 4.0, 10);
        assert!(min.is_some());
        if let Some((x, y)) = min {
            assert!((x - x_star).abs() < 1e-7, "expected {x_star}, got {x}");
            assert!((y - y_star).abs() < 1e-12, "expected {y_star}, got {y}");
        }

        // Inverted parabola: g(x) = -(x - e)^2 + 5 -> global maximum at x = e, y = 5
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
        // f(x) = sin(x) + 0.1 * x on [0, 12]:
        // Global minimum near x ≈ 3*pi/2 - arcsin(0.1) ≈ 4.61222
        // Global maximum near x ≈ 5*pi/2 - arcsin(0.1) ... actually at x ≈ 5*pi/2 + ... check:
        // f'(x) = cos(x) + 0.1 = 0 => cos(x) = -0.1
        struct TiltedSine;
        impl FitModel<f64, 1> for TiltedSine {
            fn eval(&self, x: &f64, p: &SVector<f64, 1>) -> f64 {
                x.sin() + p[0] * x
            }
        }

        let problem =
            GenericFitProblem::new(TiltedSine, vec![0.0], DVector::from_vec(vec![0.0]), [0.1])?;

        // First minimum in [0, 12] is deeper than second because +0.1*x slopes upward:
        // cos(x) = -0.1 in (pi, 2*pi) => x = 2*pi - acos(-0.1)
        let expected_min_x = 2.0 * std::f64::consts::PI - (-0.1_f64).acos();
        let expected_min_y = expected_min_x.sin() + 0.1 * expected_min_x;

        let min = problem.find_min(0.0, 12.0, 100);
        assert!(min.is_some());
        if let Some((x, y)) = min {
            assert!((x - expected_min_x).abs() < 1e-7, "x = {x}, expected {expected_min_x}");
            assert!((y - expected_min_y).abs() < 1e-12, "y = {y}, expected {expected_min_y}");
        }

        // Second peak in [0, 12] is higher than first because +0.1*x slopes upward:
        // cos(x) = -0.1 in (2*pi, 3*pi) => x = 2*pi + acos(-0.1)
        let expected_max_x = 2.0 * std::f64::consts::PI + (-0.1_f64).acos();
        let expected_max_y = expected_max_x.sin() + 0.1 * expected_max_x;

        let max = problem.find_max(0.0, 12.0, 100);
        assert!(max.is_some());
        if let Some((x, y)) = max {
            assert!((x - expected_max_x).abs() < 1e-7, "x = {x}, expected {expected_max_x}");
            assert!((y - expected_max_y).abs() < 1e-12, "y = {y}, expected {expected_max_y}");
        }
        Ok(())
    }

    #[test]
    fn brent_minimize_handles_invalid_bounds_and_nan_gracefully() {
        assert_eq!(brent_minimize(2.0, 1.0, |x| x * x), None);
        assert_eq!(brent_minimize(1.0, 1.0, |x| x * x), None);
        assert_eq!(brent_minimize(f64::NAN, 1.0, |x| x * x), None);
        assert_eq!(brent_minimize(0.0, 1.0, |_| f64::NAN), None);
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

//! Stack-allokierte Parameter-Schranken (`[ParamBound; N]`) und Fixierungen für `chifit`.
//!
//! Ermöglicht Box-Constraints (`[min, max]`, untere/obere Schranken) sowie das Einfrieren
//! einzelner Parameter ohne Heap-Allokation. Unbeschränkte Fits nutzen den Zero-Sized Type
//! [`Unbounded`] (0 Bytes, kein Laufzeit-Overhead).

use crate::FitModel;
use nalgebra::SVector;
use std::f64::consts::FRAC_PI_2;
use thiserror::Error;

/// Minimaler Start-Versatz im internen Solver-Raum `u`, falls ein Startwert exakt auf
/// einer Intervallgrenze liegt (`p == min` oder `p == max`).
///
/// Verhindert eine verschwindende Transformations-Ableitung (`dp/du == 0`) in Iteration 0
/// des Levenberg-Marquardt-Solvers, während die Abweichung im physikalischen Raum mit
/// `~5e-15` unterhalb typischer numerischer Toleranzen bleibt.
const BOUNDARY_NUDGE_U: f64 = 1e-7;

/// Schranken- oder Fixierungs-Spezifikation für einen einzelnen Modellparameter.
///
/// Ein Array `[ParamBound; N]` konfiguriert alle `N` Parameter komplett auf dem Stack
/// über [`crate::GenericFitProblem::with_bounds`].
///
/// # Mathematische Transformation
/// - **Beidseitig (`Interval(min, max)`):** Glatte MINUIT-Sinustransformation
///   `p(u) = (min + max)/2 + ((max - min)/2) * sin(u)` mit `dp/du = ((max - min)/2) * cos(u)`.
/// - **Einseitig (`Lower(min)` / `Upper(max)`):** Hyperbolische Transformation
///   `p(u) = min + (sqrt(u^2 + 1) - 1)` (ausgewertet ohne Auslöschung). Fernab der Grenze
///   verhält sich die Abbildung asymptotisch linear (`dp/du -> ±1`), sodass große Parameter
///   nicht quadratisch verzerrt werden.
/// - **Fixiert (`Fixed` / `FixedAt(val)`):** `dp/du = 0.0`; der Parameter wird in
///   [`crate::GenericFitProblem::fit_statistics`] automatisch aus den Freiheitsgraden (`dof`)
///   und der aktiven Kovarianz-Untermatrix herausgerechnet (`std_errors[j] == 0.0`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ParamBound {
    /// Unbeschränkter Parameter `(-∞, +∞)`.
    #[default]
    Free,
    /// Untere Schranke `[min, +∞)` (z. B. `ParamBound::Lower(0.0)` für `sigma >= 0`).
    Lower(f64),
    /// Obere Schranke `(-∞, max]`.
    Upper(f64),
    /// Abgeschlossenes Intervall `[min, max]` mit `min < max`.
    Interval(f64, f64),
    /// Friert den Parameter während des gesamten Fits auf seinem aktuellen Startwert ein.
    Fixed,
    /// Setzt und friert den Parameter während des gesamten Fits exakt auf `val` ein.
    FixedAt(f64),
}

impl ParamBound {
    /// Erstellt einen unbeschränkten Parameter (`(-∞, +∞)`).
    #[inline]
    pub const fn free() -> Self {
        Self::Free
    }

    /// Erstellt eine Nicht-Negativitäts-Schranke `[0.0, +∞)`.
    #[inline]
    pub const fn non_negative() -> Self {
        Self::Lower(0.0)
    }

    /// Erstellt eine untere Schranke `[min, +∞)`.
    #[inline]
    pub const fn lower(min: f64) -> Self {
        Self::Lower(min)
    }

    /// Erstellt eine obere Schranke `(-∞, max]`.
    #[inline]
    pub const fn upper(max: f64) -> Self {
        Self::Upper(max)
    }

    /// Erstellt ein beidseitiges Intervall `[min, max]`.
    #[inline]
    pub const fn interval(min: f64, max: f64) -> Self {
        Self::Interval(min, max)
    }

    /// Fixiert den Parameter auf seinem Startwert.
    #[inline]
    pub const fn fixed() -> Self {
        Self::Fixed
    }

    /// Fixiert den Parameter exakt auf `val` (überschreibt `initial_guess[j]`).
    #[inline]
    pub const fn fixed_at(val: f64) -> Self {
        Self::FixedAt(val)
    }

    /// Gibt `true` zurück, wenn der Parameter eingefroren ist (`Fixed` oder `FixedAt`).
    #[inline]
    pub const fn is_fixed(&self) -> bool {
        matches!(self, Self::Fixed | Self::FixedAt(_))
    }

    /// Validiert die Schranke und berechnet aus dem physikalischen Startwert `ext`
    /// das konsistente Paar `(internal_u, active_external_p)`.
    fn init_from_external(self, index: usize, ext: f64) -> Result<(f64, f64), BoundError> {
        match self {
            Self::Free => Ok((ext, ext)),
            Self::Fixed => Ok((ext, ext)),
            Self::FixedAt(val) => {
                if !val.is_finite() {
                    return Err(BoundError::InvalidBound { index });
                }
                Ok((val, val))
            }
            Self::Lower(min) => {
                if !min.is_finite() {
                    return Err(BoundError::InvalidBound { index });
                }
                if ext < min {
                    return Err(BoundError::InitialGuessOutOfBounds { index });
                }
                let d = ext - min;
                let u = hyp_offset_inv(d).max(BOUNDARY_NUDGE_U);
                let p = min + hyp_offset(u);
                Ok((u, p))
            }
            Self::Upper(max) => {
                if !max.is_finite() {
                    return Err(BoundError::InvalidBound { index });
                }
                if ext > max {
                    return Err(BoundError::InitialGuessOutOfBounds { index });
                }
                let d = max - ext;
                // Negativer Zweig u <= 0, sodass dp/du = -hyp_offset_deriv(u) >= 0 gilt.
                let u = -hyp_offset_inv(d).max(BOUNDARY_NUDGE_U);
                let p = max - hyp_offset(u);
                Ok((u, p))
            }
            Self::Interval(min, max) => {
                if !min.is_finite() || !max.is_finite() || min >= max {
                    return Err(BoundError::InvalidBound { index });
                }
                let half = 0.5 * max - 0.5 * min;
                if !half.is_finite() || half <= 0.0 {
                    return Err(BoundError::InvalidBound { index });
                }
                if ext < min || ext > max {
                    return Err(BoundError::InitialGuessOutOfBounds { index });
                }
                let mid = 0.5 * min + 0.5 * max;
                let t = ((ext - mid) / half).clamp(-1.0, 1.0);
                let u = t
                    .asin()
                    .clamp(-FRAC_PI_2 + BOUNDARY_NUDGE_U, FRAC_PI_2 - BOUNDARY_NUDGE_U);
                let p = (mid + half * u.sin()).clamp(min, max);
                Ok((u, p))
            }
        }
    }

    /// Transformiert die interne Solver-Variable `u` in den physikalischen Parameter `p`.
    #[inline]
    pub(crate) fn to_external(self, u: f64, current_ext: f64) -> f64 {
        match self {
            Self::Free => u,
            Self::Fixed => current_ext,
            Self::FixedAt(val) => val,
            Self::Lower(min) => min + hyp_offset(u),
            Self::Upper(max) => max - hyp_offset(u),
            Self::Interval(min, max) => {
                let mid = 0.5 * min + 0.5 * max;
                let half = 0.5 * max - 0.5 * min;
                (mid + half * u.sin()).clamp(min, max)
            }
        }
    }

    /// Ableitung `dp / du` der Transformation für die Kettenregel in der Jacobi-Matrix.
    #[inline]
    pub(crate) fn deriv_dext_dint(self, u: f64) -> f64 {
        match self {
            Self::Free => 1.0,
            Self::Fixed | Self::FixedAt(_) => 0.0,
            Self::Lower(_) => hyp_offset_deriv(u),
            Self::Upper(_) => -hyp_offset_deriv(u),
            Self::Interval(min, max) => {
                let half = 0.5 * max - 0.5 * min;
                half * u.cos()
            }
        }
    }

    /// Klemmt einen Testwert `p` auf den zulässigen physikalischen Bereich.
    #[inline]
    fn clamp_external(self, p: f64, fixed_val: f64) -> f64 {
        match self {
            Self::Free => p,
            Self::Fixed => fixed_val,
            Self::FixedAt(val) => val,
            Self::Lower(min) => p.max(min),
            Self::Upper(max) => p.min(max),
            Self::Interval(min, max) => p.clamp(min, max),
        }
    }
}

/// Auslöschungs- und überlauffreie Auswertung von `sqrt(u^2 + 1) - 1 >= 0`.
#[inline]
fn hyp_offset(u: f64) -> f64 {
    let h = u.hypot(1.0);
    if u.abs() < 1.0 {
        (u * u) / (h + 1.0)
    } else {
        h - 1.0
    }
}

/// Auslöschungs- und überlauffreie Umkehrfunktion `u >= 0` zu [`hyp_offset`] für `d >= 0`.
#[inline]
fn hyp_offset_inv(d: f64) -> f64 {
    let d = d.max(0.0);
    if d < 1.0 {
        (d * (d + 2.0)).sqrt()
    } else {
        let dp1 = d + 1.0;
        let inv = 1.0 / dp1;
        dp1 * (1.0 - inv * inv).max(0.0).sqrt()
    }
}

/// Überlauffreie Ableitung `d/du (sqrt(u^2 + 1) - 1) = u / sqrt(u^2 + 1)` in `(-1, 1)`.
#[inline]
fn hyp_offset_deriv(u: f64) -> f64 {
    if !u.is_finite() {
        return 0.0;
    }
    u / u.hypot(1.0)
}

/// Fehler beim Konfigurieren von Parameter-Schranken ([`ParamBound`]).
///
/// Implementiert [`std::fmt::Display`] und [`std::error::Error`] und konvertiert über `?`
/// automatisch in [`crate::FitError`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BoundError {
    /// Mindestens eine Schranke enthält `NaN`/`±inf`, oder bei [`ParamBound::Interval`]
    /// gilt `min >= max`.
    #[error("invalid parameter bound at index {index}")]
    InvalidBound {
        /// 0-basierter Index des ungültig konfigurierten Parameters.
        index: usize,
    },
    /// Der aktuelle Startparameter `params[index]` verletzt die angegebene Schranke.
    #[error("initial parameter at index {index} lies outside the configured bound")]
    InitialGuessOutOfBounds {
        /// 0-basierter Index des verletzten Startparameters.
        index: usize,
    },
}

/// Strategie-Trait für Parameter-Beschränkungen eines [`crate::GenericFitProblem`].
///
/// Ermöglicht Zero-Cost-Kompilierung für unbeschränkte Probleme ([`Unbounded`], 0 Bytes)
/// sowie Stack-allokierte Schranken und Fixierungen ([`Bounded<N>`]).
pub trait ParamConstraints<const N: usize> {
    /// Liefert den aktuellen Parametervektor im internen Solver-Raum `u`.
    fn solver_params(&self, external: &SVector<f64, N>) -> SVector<f64, N>;

    /// Aktualisiert interne Solver-Parameter `u` und schreibt die zugehörigen
    /// physikalischen Parameter `p` nach `external`.
    fn set_solver_params(&mut self, solver_p: &SVector<f64, N>, external: &mut SVector<f64, N>);

    /// Skaliert eine physikalische Jacobi-Zeile `∂f/∂p` per Kettenregel auf `∂f/∂u` in-place.
    fn scale_jacobian_params(&self, row: &mut [f64; N]);

    /// Gibt `true` zurück, falls Parameter `j` eingefroren ist.
    fn is_fixed(&self, j: usize) -> bool;

    /// Anzahl der eingefrorenen Parameter (`0..=N`).
    fn fixed_count(&self) -> usize;

    /// Optionaler Fallback für numerische Finite Differenzen innerhalb aktiver Schranken,
    /// falls `FitModel::jacobian_row` nahe einer Domänengrenze (z. B. `sqrt(p)` bei `p >= 0`)
    /// durch einen zentralen Schritt `p - h < min` `None` geliefert hat.
    fn fallback_jacobian_row<M, X>(
        &self,
        _model: &M,
        _x: &X,
        _external: &SVector<f64, N>,
    ) -> Option<[f64; N]>
    where
        M: FitModel<X, N>,
    {
        None
    }
}

/// Zero-Sized Type (0 Bytes) für unbeschränkte Fits ohne Laufzeit-Overhead.
#[derive(Debug, Clone, Copy, Default)]
pub struct Unbounded;

impl<const N: usize> ParamConstraints<N> for Unbounded {
    #[inline(always)]
    fn solver_params(&self, external: &SVector<f64, N>) -> SVector<f64, N> {
        *external
    }

    #[inline(always)]
    fn set_solver_params(&mut self, solver_p: &SVector<f64, N>, external: &mut SVector<f64, N>) {
        *external = *solver_p;
    }

    #[inline(always)]
    fn scale_jacobian_params(&self, _row: &mut [f64; N]) {}

    #[inline(always)]
    fn is_fixed(&self, _j: usize) -> bool {
        false
    }

    #[inline(always)]
    fn fixed_count(&self) -> usize {
        0
    }
}

/// Stack-allokierter Constraint-Zustand für Fits mit [`ParamBound`]-Schranken oder Fixierungen.
#[derive(Debug, Clone)]
pub struct Bounded<const N: usize> {
    bounds: [ParamBound; N],
    internal: SVector<f64, N>,
}

impl<const N: usize> Bounded<N> {
    /// Initialisiert und validiert alle `N` Schranken gegen `external` (in-place aktualisiert
    /// für [`ParamBound::FixedAt`] bzw. minimalen Rand-Nudge).
    pub(crate) fn new(
        bounds: [ParamBound; N],
        external: &mut SVector<f64, N>,
    ) -> Result<Self, BoundError> {
        let mut internal = SVector::<f64, N>::zeros();
        for (j, &bound) in bounds.iter().enumerate() {
            let (u, p) = bound.init_from_external(j, external[j])?;
            internal[j] = u;
            external[j] = p;
        }
        Ok(Self { bounds, internal })
    }

    /// Gibt das Stack-Array der konfigurierten [`ParamBound`]-Einträge zurück.
    #[inline]
    pub fn bounds(&self) -> &[ParamBound; N] {
        &self.bounds
    }
}

impl<const N: usize> ParamConstraints<N> for Bounded<N> {
    #[inline]
    fn solver_params(&self, _external: &SVector<f64, N>) -> SVector<f64, N> {
        self.internal
    }

    #[inline]
    fn set_solver_params(&mut self, solver_p: &SVector<f64, N>, external: &mut SVector<f64, N>) {
        self.internal = *solver_p;
        for (j, &bound) in self.bounds.iter().enumerate() {
            external[j] = bound.to_external(solver_p[j], external[j]);
        }
    }

    #[inline]
    fn scale_jacobian_params(&self, row: &mut [f64; N]) {
        for (j, val) in row.iter_mut().enumerate() {
            if let Some(&bound) = self.bounds.get(j) {
                *val *= bound.deriv_dext_dint(self.internal[j]);
            }
        }
    }

    #[inline]
    fn is_fixed(&self, j: usize) -> bool {
        self.bounds.get(j).is_some_and(ParamBound::is_fixed)
    }

    #[inline]
    fn fixed_count(&self) -> usize {
        self.bounds.iter().filter(|b| b.is_fixed()).count()
    }

    fn fallback_jacobian_row<M, X>(
        &self,
        model: &M,
        x: &X,
        external: &SVector<f64, N>,
    ) -> Option<[f64; N]>
    where
        M: FitModel<X, N>,
    {
        const H: f64 = 1e-6;
        let f_center = model.eval(x, external);
        if !f_center.is_finite() {
            return None;
        }

        let mut row = [0.0; N];
        let mut p_plus = *external;
        let mut p_minus = *external;

        for (j, &bound) in self.bounds.iter().enumerate() {
            if bound.is_fixed() {
                row[j] = 0.0;
                continue;
            }

            let step = H * external[j].abs().max(1.0);
            let hi = bound.clamp_external(external[j] + step, external[j]);
            let lo = bound.clamp_external(external[j] - step, external[j]);
            let span = hi - lo;
            if span <= 0.0 || !span.is_finite() {
                return None;
            }

            let f_hi = if hi == external[j] {
                f_center
            } else {
                p_plus[j] = hi;
                let v = model.eval(x, &p_plus);
                p_plus[j] = external[j];
                v
            };

            let f_lo = if lo == external[j] {
                f_center
            } else {
                p_minus[j] = lo;
                let v = model.eval(x, &p_minus);
                p_minus[j] = external[j];
                v
            };

            if !f_hi.is_finite() || !f_lo.is_finite() {
                return None;
            }

            let deriv = (f_hi - f_lo) / span;
            if !deriv.is_finite() {
                return None;
            }
            row[j] = deriv;
        }

        Some(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unbounded_is_zero_sized() {
        assert_eq!(std::mem::size_of::<Unbounded>(), 0);
    }

    #[test]
    fn hyperbolic_and_interval_transforms_roundtrip_and_match_finite_diff_derivatives() {
        for &val in &[1e-12, 2.5e-6, 0.5, 42.0, 1e8] {
            let mut ext = SVector::from([val, -val, 0.25]);
            let bounds = [
                ParamBound::Lower(0.0),
                ParamBound::Upper(0.0),
                ParamBound::Interval(-1.0, 2.0),
            ];
            let bounded = Bounded::new(bounds, &mut ext);
            assert!(bounded.is_ok());
            if let Ok(b) = bounded {
                for (j, &bound) in bounds.iter().enumerate() {
                    let u = b.internal[j];
                    let reconstructed = bound.to_external(u, ext[j]);
                    let tol = 1e-11 * val.max(1.0);
                    assert!(
                        (reconstructed - ext[j]).abs() <= tol,
                        "roundtrip mismatch at j={j}: got {reconstructed}, expected {}",
                        ext[j]
                    );

                    // Ableitung dp/du gegen zentrale Finite Differenz prüfen
                    let h = 1e-6 * u.abs().max(1.0);
                    let fd = (bound.to_external(u + h, ext[j]) - bound.to_external(u - h, ext[j]))
                        / (2.0 * h);
                    let ana = bound.deriv_dext_dint(u);
                    assert!(
                        (fd - ana).abs() <= 1e-6 * ana.abs().max(1.0),
                        "deriv mismatch at j={j}: fd={fd}, ana={ana}"
                    );
                }
            }
        }
    }

    #[test]
    fn boundary_initial_guess_has_non_zero_derivative_and_validates_errors() {
        let mut ext = SVector::from([0.0, 10.0, -5.0, 999.0]);
        let bounds = [
            ParamBound::Lower(0.0),
            ParamBound::Upper(10.0),
            ParamBound::Interval(-5.0, 5.0),
            ParamBound::FixedAt(3.5),
        ];
        let b = Bounded::new(bounds, &mut ext);
        assert!(b.is_ok());
        if let Ok(bounded) = b {
            // Startwerte auf dem Rand dürfen nicht dp/du == 0 haben
            assert!(bounds[0].deriv_dext_dint(bounded.internal[0]) > 0.0);
            assert!(bounds[1].deriv_dext_dint(bounded.internal[1]) > 0.0);
            assert!(bounds[2].deriv_dext_dint(bounded.internal[2]) > 0.0);
            assert_eq!(bounds[3].deriv_dext_dint(bounded.internal[3]), 0.0);
            assert_eq!(ext[3], 3.5);
            assert_eq!(bounded.fixed_count(), 1);
        }

        let mut bad_ext = SVector::from([-0.1]);
        assert_eq!(
            Bounded::new([ParamBound::Lower(0.0)], &mut bad_ext).err(),
            Some(BoundError::InitialGuessOutOfBounds { index: 0 })
        );

        let mut ok_ext = SVector::from([1.0]);
        assert_eq!(
            Bounded::new([ParamBound::Interval(5.0, 2.0)], &mut ok_ext).err(),
            Some(BoundError::InvalidBound { index: 0 })
        );
        assert_eq!(
            Bounded::new([ParamBound::FixedAt(f64::NAN)], &mut ok_ext).err(),
            Some(BoundError::InvalidBound { index: 0 })
        );
    }
}

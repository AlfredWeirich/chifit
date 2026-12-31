//! Ableitungsfreie 1D-Kurvenanalyse mittels Brents Methode (`X = f64`):
//! Extrema (`find_min` / `find_max`), Schwellenwert-/Nullstellensuche (`find_level` /
//! `find_all_levels`) und Halbwertsbreite (`find_fwhm`).

use crate::{FitModel, GenericFitProblem, ParamConstraints, Weighting};

/// Ergebnis einer Halbwertsbreiten-Bestimmung ([`GenericFitProblem::find_fwhm`]).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fwhm {
    /// Volle Halbwertsbreite `x_right - x_left` (> 0).
    pub width: f64,
    /// Linke Flankenposition mit `f(x_left) == half_max`.
    pub x_left: f64,
    /// Rechte Flankenposition mit `f(x_right) == half_max`.
    pub x_right: f64,
    /// Schwellenwert auf halber Peakhöhe über der Basislinie: `0.5 * (peak_y + baseline)`.
    pub half_max: f64,
    /// `x`-Position des globalen Peak-Maximums im Suchintervall.
    pub peak_x: f64,
    /// Funktionswert `f(peak_x)` am Peak-Maximum.
    pub peak_y: f64,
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
pub(crate) fn brent_minimize<F>(mut a: f64, mut b: f64, f: F) -> Option<(f64, f64)>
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

/// Bestimmt eine Nullstelle `g(x) == 0` im Vorzeichenwechsel-Intervall `[a, b]` mittels des
/// **Brent-Dekker-Verfahrens** (Richard P. Brent, *Algorithms for Minimization without
/// Derivatives*, 1973, Kapitel 4 `zeroin`).
///
/// Kombiniert Sekantenverfahren, inverse quadratische Interpolation und garantierte Bisektion
/// und erreicht auf stetigen Kurven volle `f64`-Maschinengenauigkeit (`~2*EPSILON*|x*| + 1e-13`).
///
/// Gibt `None` zurück, wenn die Randwerte nicht endlich sind, kein Vorzeichenwechsel vorliegt
/// oder während der Iteration ein nicht-endlicher Funktionswert (`NaN`/`±inf`) auftritt.
pub(crate) fn brent_root<F>(mut a: f64, mut b: f64, g: F) -> Option<f64>
where
    F: Fn(f64) -> f64,
{
    if !a.is_finite() || !b.is_finite() {
        return None;
    }

    let mut fa = g(a);
    let mut fb = g(b);
    if !fa.is_finite() || !fb.is_finite() {
        return None;
    }

    if fa == 0.0 {
        return Some(a);
    }
    if fb == 0.0 {
        return Some(b);
    }
    // Kein Vorzeichenwechsel zwischen a und b
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return None;
    }

    const MAX_ITER: usize = 100;
    const ABS_TOL: f64 = 1e-13;

    let mut c = b;
    let mut fc = fb;
    let mut d = b - a;
    let mut e = d;

    for _ in 0..MAX_ITER {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }

        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * ABS_TOL;
        let xm = 0.5 * (c - b);

        if xm.abs() <= tol1 || fb == 0.0 {
            return Some(b);
        }

        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if (a - c).abs() == 0.0 {
                // Sekanten-Interpolation
                (2.0 * xm * s, 1.0 - s)
            } else {
                // Inverse quadratische Interpolation
                let q_val = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q_val * (q_val - r) - (b - a) * (r - 1.0)),
                    (q_val - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };

            if p > 0.0 {
                q = -q;
            }
            p = p.abs();

            let bound1 = 3.0 * xm * q - (tol1 * q).abs();
            let bound2 = (0.5 * e * q).abs();
            if p.is_finite() && q.is_finite() && q != 0.0 && 2.0 * p < bound1.min(2.0 * bound2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else if xm > 0.0 {
            b += tol1;
        } else {
            b -= tol1;
        }

        fb = g(b);
        if !fb.is_finite() {
            return None;
        }
    }

    Some(b)
}

/// Spezialisierte Hilfsmethoden ausschließlich für klassisches 1D-Fitting (`X = f64`).
impl<M, W, const N: usize, C> GenericFitProblem<M, f64, W, N, C>
where
    M: FitModel<f64, N>,
    W: Weighting,
    C: ParamConstraints<N>,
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

    /// Sucht die **erste** Stelle `x` in `[start, end]`, an der die gefittete 1D-Kurve den
    /// Zielwert `target_y` erreicht (`f(x) == target_y`; für eine Nullstelle `target_y = 0.0`).
    ///
    /// # Algorithmus
    /// Tastet `[start, end]` an `steps >= 2` gleichmäßigen Stützstellen ab, bis der erste
    /// exakte Treffer oder Vorzeichenwechsel von `f(x) - target_y` gefunden wird, und
    /// verfeinert die Schnittstelle anschließend per **Brent-Dekker-Verfahren** bis auf
    /// `f64`-Maschinengenauigkeit (ohne Heap-Allokation).
    ///
    /// # Beispiel
    ///
    /// ```rust
    /// use chifit::nalgebra::DVector;
    /// use chifit::GenericFitProblem;
    ///
    /// // f(x) = x^2 -> Schnitt mit y = 2.0 bei x = sqrt(2)
    /// let problem = GenericFitProblem::from_fn(
    ///     vec![0.0],
    ///     DVector::from_vec(vec![0.0]),
    ///     [1.0],
    ///     |x, p| p[0] * x * x,
    /// ).unwrap();
    ///
    /// let root = problem.find_level(2.0, 0.0, 3.0, 20).unwrap();
    /// assert!((root - std::f64::consts::SQRT_2).abs() < 1e-12);
    /// ```
    pub fn find_level(&self, target_y: f64, start: f64, end: f64, steps: usize) -> Option<f64> {
        if steps < 2 || !target_y.is_finite() || !start.is_finite() || !end.is_finite() || start > end {
            return None;
        }

        let g = |x: f64| self.predict(&x) - target_y;
        if start == end {
            let v = g(start);
            return (v == 0.0).then_some(start);
        }

        let denom = (steps - 1) as f64;
        let grid_x = |i: usize| {
            if i + 1 == steps {
                end
            } else {
                start + (end - start) * (i as f64 / denom)
            }
        };

        let mut prev_x = grid_x(0);
        let mut prev_g = g(prev_x);
        if prev_g == 0.0 {
            return Some(prev_x);
        }

        for i in 1..steps {
            let curr_x = grid_x(i);
            let curr_g = g(curr_x);
            if curr_g == 0.0 {
                return Some(curr_x);
            }
            if prev_g.is_finite()
                && curr_g.is_finite()
                && ((prev_g < 0.0 && curr_g > 0.0) || (prev_g > 0.0 && curr_g < 0.0))
                && let Some(root) = brent_root(prev_x, curr_x, g)
            {
                return Some(root);
            }
            prev_x = curr_x;
            prev_g = curr_g;
        }

        None
    }

    /// Findet **alle** Schnittstellen `f(x) == target_y` im Intervall `[start, end]` in
    /// aufsteigender Reihenfolge (jeweils per **Brent-Dekker-Verfahren** verfeinert).
    ///
    /// Gibt einen leeren Vektor zurück, falls keine Schnittstelle existiert oder die
    /// Intervallparameter ungültig sind (`steps < 2`, `start > end` oder nicht endlich).
    pub fn find_all_levels(&self, target_y: f64, start: f64, end: f64, steps: usize) -> Vec<f64> {
        let mut roots = Vec::new();
        if steps < 2 || !target_y.is_finite() || !start.is_finite() || !end.is_finite() || start > end {
            return roots;
        }

        let g = |x: f64| self.predict(&x) - target_y;
        if start == end {
            if g(start) == 0.0 {
                roots.push(start);
            }
            return roots;
        }

        let denom = (steps - 1) as f64;
        let grid_x = |i: usize| {
            if i + 1 == steps {
                end
            } else {
                start + (end - start) * (i as f64 / denom)
            }
        };

        let dedup_push = |roots: &mut Vec<f64>, x: f64| {
            let tol = 4.0 * f64::EPSILON * x.abs() + 1e-12;
            if roots.last().is_none_or(|&last| (x - last).abs() > tol) {
                roots.push(x);
            }
        };

        let mut prev_x = grid_x(0);
        let mut prev_g = g(prev_x);
        if prev_g == 0.0 {
            dedup_push(&mut roots, prev_x);
        }

        for i in 1..steps {
            let curr_x = grid_x(i);
            let curr_g = g(curr_x);

            if prev_g.is_finite()
                && curr_g.is_finite()
                && prev_g != 0.0
                && curr_g != 0.0
                && ((prev_g < 0.0 && curr_g > 0.0) || (prev_g > 0.0 && curr_g < 0.0))
                && let Some(root) = brent_root(prev_x, curr_x, g)
            {
                dedup_push(&mut roots, root);
            } else if curr_g == 0.0 {
                dedup_push(&mut roots, curr_x);
            }

            prev_x = curr_x;
            prev_g = curr_g;
        }

        roots
    }

    /// Bestimmt die **volle Halbwertsbreite (FWHM)** eines Peaks im Intervall `[start, end]`
    /// relativ zum angegebenen Untergrundniveau `baseline`.
    ///
    /// # Algorithmus
    /// 1. Bestimmt das Peak-Maximum `(peak_x, peak_y)` über [`Self::find_max`].
    /// 2. Berechnet die halbe Höhe `half_max = 0.5 * (peak_y + baseline)` (setzt `peak_y > baseline` voraus).
    /// 3. Sucht vom Peak-Zentrum `peak_x` **nach außen** auf der linken (`[start, peak_x]`) und
    ///    rechten Flanke (`[peak_x, end]`) jeweils den nächstgelegenen Durchgang durch `half_max`
    ///    und verfeinert beide Flanken per **Brent-Dekker-Verfahren**. Dadurch stören entfernte
    ///    Nachbarpeaks oder ansteigende Untergrund-Flanken (z. B. Rayleigh-Streuung) nicht.
    ///
    /// # Beispiel
    ///
    /// ```rust
    /// use chifit::nalgebra::DVector;
    /// use chifit::GenericFitProblem;
    ///
    /// // Gauß-Peak mit sigma = 0.25 und Offset B = 1.0 -> FWHM = 2 * sqrt(2 * ln(2)) * sigma
    /// let sigma = 0.25_f64;
    /// let problem = GenericFitProblem::from_fn(
    ///     vec![0.0],
    ///     DVector::from_vec(vec![0.0]),
    ///     [10.0, 2.0, sigma, 1.0],
    ///     |x, p| p[0] * (-0.5 * ((x - p[1]) / p[2]).powi(2)).exp() + p[3],
    /// ).unwrap();
    ///
    /// let fwhm = problem.find_fwhm(0.0, 4.0, 80, 1.0).unwrap();
    /// let expected = 2.0 * (2.0 * std::f64::consts::LN_2).sqrt() * sigma;
    /// assert!((fwhm.width - expected).abs() < 1e-8);
    /// ```
    pub fn find_fwhm(
        &self,
        start: f64,
        end: f64,
        steps: usize,
        baseline: f64,
    ) -> Option<Fwhm> {
        if steps < 3 || !baseline.is_finite() || !start.is_finite() || !end.is_finite() || start >= end {
            return None;
        }

        let (peak_x, peak_y) = self.find_max(start, end, steps)?;
        if peak_y <= baseline || peak_x <= start || peak_x >= end {
            return None;
        }

        let half_max = 0.5 * (peak_y + baseline);
        if !half_max.is_finite() || half_max >= peak_y || half_max <= baseline {
            return None;
        }

        let g = |x: f64| self.predict(&x) - half_max;
        let flank_steps = (steps / 2).max(2);

        // Linke Flanke: von peak_x nach links Richtung start abtasten
        let x_left = {
            let denom = flank_steps as f64;
            let mut prev_x = peak_x;
            let mut prev_g = g(prev_x); // > 0
            if !prev_g.is_finite() || prev_g <= 0.0 {
                return None;
            }
            let mut found = None;
            for i in 1..=flank_steps {
                let curr_x = if i == flank_steps {
                    start
                } else {
                    peak_x - (peak_x - start) * (i as f64 / denom)
                };
                let curr_g = g(curr_x);
                if curr_g == 0.0 {
                    found = Some(curr_x);
                    break;
                }
                if curr_g.is_finite() && curr_g < 0.0 {
                    found = brent_root(curr_x, prev_x, g);
                    break;
                }
                if !curr_g.is_finite() {
                    break;
                }
                prev_x = curr_x;
                prev_g = curr_g;
                let _ = prev_g;
            }
            found?
        };

        // Rechte Flanke: von peak_x nach rechts Richtung end abtasten
        let x_right = {
            let denom = flank_steps as f64;
            let mut prev_x = peak_x;
            let mut prev_g = g(prev_x); // > 0
            if !prev_g.is_finite() || prev_g <= 0.0 {
                return None;
            }
            let mut found = None;
            for i in 1..=flank_steps {
                let curr_x = if i == flank_steps {
                    end
                } else {
                    peak_x + (end - peak_x) * (i as f64 / denom)
                };
                let curr_g = g(curr_x);
                if curr_g == 0.0 {
                    found = Some(curr_x);
                    break;
                }
                if curr_g.is_finite() && curr_g < 0.0 {
                    found = brent_root(prev_x, curr_x, g);
                    break;
                }
                if !curr_g.is_finite() {
                    break;
                }
                prev_x = curr_x;
                prev_g = curr_g;
                let _ = prev_g;
            }
            found?
        };

        let width = x_right - x_left;
        (width > 0.0 && width.is_finite()).then_some(Fwhm {
            width,
            x_left,
            x_right,
            half_max,
            peak_x,
            peak_y,
        })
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

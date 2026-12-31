//! Example: Multi-Channel-Fitting einer komplexen Impedanz Z(omega) = Re + i*Im
//! eines RC-Glieds (Randles-Schaltkreis) mit eigenem Eingabetyp `X`.
//!
//! Ausführen mit: `cargo run --example impedance_eis`

use cartesius::{GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
use chifit::nalgebra::{DVector, SVector};
use chifit::{FitModel, GenericFitProblem, LevenbergMarquardt, ParamBound};
use std::f64::consts::PI;

/// Eigener Eingabetyp `X`: Kodiert den Messkanal (Real- oder Imaginärteil)
/// zusammen mit der jeweiligen Kreisfrequenz `omega` (in rad/s).
#[derive(Debug, Clone, Copy)]
enum ImpedanceChannel {
    /// Realteil der Impedanz Re(Z(omega)) in Ohm.
    Real(f64),
    /// Imaginärteil der Impedanz Im(Z(omega)) in Ohm.
    Imag(f64),
}

/// 3-Parameter-Modell eines Randles-RC-Glieds: `Z(omega) = R_s + R_p / (1 + i * omega * R_p * C)`.
///
/// Parameter-Layout:
/// - `p[0]` (`R_s`): Serien- bzw. Elektrolytwiderstand (Ohm)
/// - `p[1]` (`R_p`): Polarisations- bzw. Parallelwiderstand (Ohm)
/// - `p[2]` (`C`):   Doppelschichtkapazität (Farad)
struct RandlesCircuitModel;

impl FitModel<ImpedanceChannel, 3> for RandlesCircuitModel {
    /// Wertet entweder den Real- oder den Imaginärteil der komplexen Impedanz aus.
    fn eval(&self, x: &ImpedanceChannel, p: &SVector<f64, 3>) -> f64 {
        let (r_s, r_p, cap) = (p[0], p[1], p[2]);

        match *x {
            ImpedanceChannel::Real(omega) => {
                let u = omega * r_p * cap;
                r_s + r_p / (1.0 + u * u)
            }
            ImpedanceChannel::Imag(omega) => {
                let u = omega * r_p * cap;
                -(omega * r_p * r_p * cap) / (1.0 + u * u)
            }
        }
    }

    /// Analytische Jacobi-Zeile mit strukturell unterschiedlichen Einträgen
    /// für Real- und Imaginärteil.
    ///
    /// Hinweis: Diese Methode könnte auch komplett weggelassen werden — die numerische
    /// Default-Implementierung in `FitModel` liefert dieselben Ergebnisse.
    fn jacobian_row(&self, x: &ImpedanceChannel, p: &SVector<f64, 3>) -> Option<[f64; 3]> {
        let (_r_s, r_p, cap) = (p[0], p[1], p[2]);

        match *x {
            ImpedanceChannel::Real(omega) => {
                let u = omega * r_p * cap;
                let denom_sq = (1.0 + u * u).powi(2);

                let d_rs = 1.0;
                let d_rp = (1.0 - u * u) / denom_sq;
                let d_cap = -(2.0 * omega * omega * r_p.powi(3) * cap) / denom_sq;

                Some([d_rs, d_rp, d_cap])
            }
            ImpedanceChannel::Imag(omega) => {
                let u = omega * r_p * cap;
                let denom_sq = (1.0 + u * u).powi(2);

                // R_s verschiebt das Nyquist-Diagramm rein horizontal -> Ableitung nach R_s ist 0.
                let d_rs = 0.0;
                let d_rp = -(2.0 * omega * r_p * cap) / denom_sq;
                let d_cap = -(omega * r_p * r_p * (1.0 - u * u)) / denom_sq;

                Some([d_rs, d_rp, d_cap])
            }
        }
    }
}

/// Erzeugt standardnormalverteiltes Rauschen N(0, 1) mittels Box-Muller-Transformation.
fn rand_normal() -> f64 {
    let u1 = rand::random::<f64>().max(f64::EPSILON);
    let u2 = rand::random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --------------------------------------------------------
    // 1. Synthetische Impedanzdaten über 4 Frequenzdekaden erzeugen
    // --------------------------------------------------------
    // Wahre Bauteilwerte: R_s = 15 Ohm, R_p = 120 Ohm, C = 2.5 µF
    let true_rs = 15.0;
    let true_rp = 120.0;
    let true_cap = 2.5e-6;
    let true_p = SVector::from([true_rs, true_rp, true_cap]);

    // 50 logarithmisch verteilte Frequenzen von 1 Hz bis 100 kHz
    let num_freqs = 50;
    let omegas: Vec<f64> = (0..num_freqs)
        .map(|i| {
            let exp = (i as f64 / (num_freqs - 1) as f64) * 5.0; // 10^0 .. 10^5 Hz
            2.0 * PI * 10.0_f64.powf(exp)
        })
        .collect();

    // Gemeinsame Vektoren für alle Real- und Imaginärteil-Messungen (2 * N Datenpunkte)
    let mut x_data = Vec::with_capacity(num_freqs * 2);
    let mut y_data = Vec::with_capacity(num_freqs * 2);
    let mut sigma_data = Vec::with_capacity(num_freqs * 2);

    // Speicherung für den späteren Nyquist-Plot (Re(Z), -Im(Z))
    let mut measured_nyquist = Vec::with_capacity(num_freqs);

    for &omega in &omegas {
        let ch_re = ImpedanceChannel::Real(omega);
        let ch_im = ImpedanceChannel::Imag(omega);

        let exact_re = RandlesCircuitModel.eval(&ch_re, &true_p);
        let exact_im = RandlesCircuitModel.eval(&ch_im, &true_p);

        // Realistisches EIS-Rauschen: 1.5 % des Impedanzbetrags |Z(omega)|
        let z_mag = exact_re.hypot(exact_im);
        let sigma = 0.015 * z_mag;

        let noisy_re = exact_re + rand_normal() * sigma;
        let noisy_im = exact_im + rand_normal() * sigma;

        x_data.push(ch_re);
        y_data.push(noisy_re);
        sigma_data.push(sigma);

        x_data.push(ch_im);
        y_data.push(noisy_im);
        sigma_data.push(sigma);

        measured_nyquist.push((noisy_re, -noisy_im));
    }

    // --------------------------------------------------------
    // 2. Gewichteten Multi-Channel-Fit ausführen
    // --------------------------------------------------------
    // Obwohl R_p (~10^2) und C (~10^-6) acht Größenordnungen auseinanderliegen,
    // gleicht Marquardts diagonale Skalierung D = diag(J^T J) dies automatisch aus.
    let initial_guess = [10.0, 100.0, 1.0e-6];

    let problem = GenericFitProblem::new(
        RandlesCircuitModel,
        x_data,
        DVector::from_vec(y_data),
        initial_guess,
    )?
    .with_uncertainties(&DVector::from_vec(sigma_data))?
    .with_bounds([ParamBound::Lower(0.0); 3])?; // R_s, R_p, C >= 0

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-12)
        .with_patience(100)
        .minimize(problem);

    if !report.termination.was_successful() {
        return Err(format!("LM-Optimierung fehlgeschlagen: {:?}", report.termination).into());
    }

    // --------------------------------------------------------
    // 3. Ergebnisse & 1-Sigma-Standardfehler ausgeben
    // --------------------------------------------------------
    let p = result.params();
    let stats = result.fit_statistics()?;

    println!("--- Complex Impedance Fit (Randles RC Circuit) ---");
    println!(
        "Konvergiert nach {} Auswertungen | Reduziertes Chi^2 = {:.4} (dof = {})\n",
        report.number_of_evaluations, stats.reduced_chi_squared, stats.dof
    );
    println!(
        "R_s : {:8.3} ± {:6.3} Ohm  (Erwartet: {:.3} Ohm)",
        p[0], stats.std_errors[0], true_rs
    );
    println!(
        "R_p : {:8.3} ± {:6.3} Ohm  (Erwartet: {:.3} Ohm)",
        p[1], stats.std_errors[1], true_rp
    );
    println!(
        "C   : {:8.4} ± {:6.4} µF   (Erwartet: {:.4} µF)",
        p[2] * 1e6,
        stats.std_errors[2] * 1e6,
        true_cap * 1e6
    );

    // Abgeleitete Relaxationszeit tau = R_p * C und Scheitelfrequenz f_c = 1 / (2*pi*R_p*C)
    // unter Berücksichtigung der Kovarianz C(R_p, C):
    let corr = stats.correlation();
    println!("\nKorrelation R(R_p, C) = {:+.3}", corr[(1, 2)]);
    if let Some((tau_us, tau_err_us)) = result.propagate(&stats, |v| v[1] * v[2] * 1e6) {
        println!(
            "Zeitkonstante τ = R_p·C : {:7.2} ± {:5.2} µs  (Erwartet: {:.2} µs)",
            tau_us,
            tau_err_us,
            true_rp * true_cap * 1e6
        );
    }
    if let Some((fc, fc_err)) = result.propagate(&stats, |v| 1.0 / (2.0 * PI * v[1] * v[2])) {
        println!(
            "Scheitelfrequenz f_c    : {:7.1} ± {:5.1} Hz  (Erwartet: {:.1} Hz)",
            fc,
            fc_err,
            1.0 / (2.0 * PI * true_rp * true_cap)
        );
    }

    // --------------------------------------------------------
    // 4. Nyquist-Diagramm (Re(Z) vs. -Im(Z)) mit cartesius plotten
    // --------------------------------------------------------
    let raw_series = Series::new(
        "Measured Z(ω)",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: None,
        },
    )
    .with_points(measured_nyquist.iter().map(|&(re, neg_im)| {
        PointData::new(re as f32, neg_im as f32)
            .with_radius(3)
            .with_color(130, 130, 130)
    }));

    // Gefitteter Nyquist-Halbkreis dicht gesampelt
    let fit_series = Series::new(
        "RC Fit",
        SeriesStyle::Line {
            width: 3,
            color: Some([220, 60, 20]),
        },
    )
    .with_points((0..300).map(|i| {
        let exp = (i as f64 / 299.0) * 5.0;
        let omega = 2.0 * PI * 10.0_f64.powf(exp);
        let re = result.predict(&ImpedanceChannel::Real(omega));
        let neg_im = -result.predict(&ImpedanceChannel::Imag(omega));
        PointData::new(re as f32, neg_im as f32)
            .with_radius(2)
            .with_color(220, 60, 20)
    }));

    let chart = SingleChart::new("Nyquist Plot: Z(ω) = R_s + R_p / (1 + iωR_pC)")
        .series(vec![raw_series, fit_series])
        .x_label("Re(Z) [Ohm]")
        .y_label("-Im(Z) [Ohm]")
        .try_with_x_range(0.0, 150.0)?;

    let _ = cartesius::run_static(
        "EIS Nyquist Fit",
        MultiChart::new(vec![GridItem::Chart(chart)]).with_x_space(100),
    );
    Ok(())
}
